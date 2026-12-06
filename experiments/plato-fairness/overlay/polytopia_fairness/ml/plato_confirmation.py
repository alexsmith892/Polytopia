"""Encode a verified Plato campaign for independent outcome-only evaluation."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from ..config import Config
from ..fresh import _load_plan, _state
from ..storage import family_id, file_digest, json_digest
from .data import EXPANSION_FEATURE_SCHEMA, UPSTREAM_COMMIT, encode_observable
from .logistic import extract_features
from .model import OUTCOMES
from .plato_cnn import ROUNDS


def _indexed_counts(campaign: Path, plan: dict, plan_sha: str) -> np.ndarray:
    entries = {row["ordered_map_id"]: (i, row) for i, row in enumerate(plan["maps"])}
    repeats = plan["replicates"]
    receipt = json.loads((campaign / "verification.json").read_text(encoding="utf-8"))
    expected_games = len(entries) * repeats
    if (receipt["maps"] != len(entries) or receipt["completed_games"] != expected_games
            or receipt["expected_games"] != expected_games or receipt["incomplete_shards"]):
        raise ValueError("An independent dataset requires a complete verified campaign")

    counts = np.zeros((len(entries), len(OUTCOMES)), dtype=np.int64)
    seen = set()
    with (campaign / "games.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            map_id, replicate = row["ordered_map_id"], row["replicate_id"]
            key = map_id, replicate
            if map_id not in entries or key in seen or not 0 <= replicate < repeats:
                raise ValueError(f"Unexpected or duplicate result for {map_id}, game {replicate}")
            index, entry = entries[map_id]
            if row["plan_sha256"] != plan_sha or any(
                row[field] != expected for field, expected in entry.items()
            ):
                raise ValueError(f"Result does not match the frozen map {map_id}")
            seen.add(key)
            counts[index, OUTCOMES.index(row["outcome"])] += 1

    observed = Counter(dict(zip(OUTCOMES, counts.sum(axis=0), strict=True)))
    verified = Counter(receipt["verified_outcomes"])
    if not np.all(counts.sum(axis=1) == repeats) or observed != verified:
        raise ValueError("The outcome index does not agree with the verification receipt")
    return counts


def prepare_confirmation(campaign: Path, output: Path) -> dict:
    """Write model inputs and outcomes using the compact index without replaying games."""
    if output.exists():
        raise FileExistsError(output)
    plan = _load_plan(campaign)
    config = Config(**plan["config"])
    config.validate()
    if config.upstream_commit != UPSTREAM_COMMIT:
        raise ValueError("The campaign must use the pinned Polytopia rules")
    families = [entry["layout_family_id"] for entry in plan["maps"]]
    if not families or len(families) != len(set(families)):
        raise ValueError("Expected a nonempty campaign with unique layout families")
    plan_sha = json_digest(plan)
    counts = _indexed_counts(campaign, plan, plan_sha)

    boards, players, movers, logistic = [], [], [], []
    feature_names = None
    for entry in plan["maps"]:
        map_id = entry["ordered_map_id"]
        initial = _state(campaign, entry)
        observable = campaign / "maps" / map_id / "observable.npz"
        if file_digest(observable) != entry["observable_sha256"]:
            raise ValueError(f"Observable snapshot hash mismatch: {map_id}")
        with np.load(observable, allow_pickle=False) as state:
            board, player, mover = encode_observable(
                state, config.board_size, feature_schema=EXPANSION_FEATURE_SCHEMA
            )
        with np.load(observable.with_name("layout.npz"), allow_pickle=False) as archive:
            layout = dict(archive)
        capital_tiles = initial["tiles.capital"][0]
        observed_family = family_id(SimpleNamespace(**layout), config.board_size)
        if observed_family != entry["layout_family_id"] or any(
            capital_tiles[tile] != seat for seat, tile in enumerate(layout["capitals"], 1)
        ):
            raise ValueError(f"Layout does not match the frozen map {map_id}")
        features, names = extract_features(layout)
        names.append("first_mover")
        if feature_names is not None and names != feature_names:
            raise ValueError(f"Logistic feature schema changed for map {map_id}")
        feature_names = names
        boards.append(board)
        players.append(player)
        movers.append(mover)
        logistic.append(np.append(features, mover))

    metadata = {
        "schema_version": 1,
        "config": config.as_dict(),
        "sources": [{"campaign": str(campaign.resolve()), "plan_sha256": plan_sha,
                     "outcomes_sha256": file_digest(campaign / "games.jsonl"),
                     "maps": len(families), "games_per_map": plan["replicates"]}],
        "feature_schema": EXPANSION_FEATURE_SCHEMA,
        "rounds": ROUNDS,
        "logistic_feature_names": feature_names,
        "maps": len(families),
        "games": int(counts.sum()),
        "games_with_income": {str(round_): 0 for round_ in ROUNDS},
    }
    income_shape = len(families), len(ROUNDS)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        prepared = Path(temporary) / "prepared.npz"
        np.savez(
            prepared,
            metadata=json.dumps(metadata),
            families=families,
            boards=np.stack(boards),
            players=np.stack(players),
            movers=movers,
            counts=counts,
            gaps=np.full(income_shape, np.nan),
            coverage=np.zeros(income_shape, dtype=np.int64),
            logistic_features=np.stack(logistic),
        )
        prepared.replace(output)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare_confirmation(args.campaign, args.output), indent=2))


if __name__ == "__main__":
    main()
