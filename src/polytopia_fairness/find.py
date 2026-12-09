"""Search generated Bardur Lakes boards and confirm shortlisted starts with Plato."""

import json
import math
import shutil
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .batch import BatchedSimulator
from .config import PLATO, PLATO_SHA256, load_config
from .ml.predict import DEFAULT_MODELS, FairnessPredictor
from .preview import write_preview
from .simulation import Simulator, _seeds
from .storage import json_digest, load_state, write_json
from .verify import verify

SCREEN_BAND = (0.45, 0.55)
FAIR_BAND = (0.40, 0.60)


def wilson_interval(successes: int, trials: int):
    if trials == 0:
        return None
    z = 1.959963984540054
    p = successes / trials
    denominator = 1 + z**2 / trials
    center = (p + z**2 / (2 * trials)) / denominator
    radius = z * math.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def confirmation(counts, max_draw_rate: float) -> dict:
    wins, losses, draws = (counts.get(k, 0) for k in ("seat_1_win", "seat_2_win", "draw"))
    decisive, total = wins + losses, wins + losses + draws
    balance = wilson_interval(wins, decisive)
    draw_interval = wilson_interval(draws, total)
    status = "candidate"
    if total:
        status = "needs_more_games"
        if draw_interval[0] > max_draw_rate or (
            balance and (balance[1] < FAIR_BAND[0] or balance[0] > FAIR_BAND[1])
        ):
            status = "outside_fairness_rule"
        elif (
            balance
            and FAIR_BAND[0] <= balance[0] <= balance[1] <= FAIR_BAND[1]
            and draw_interval[1] <= max_draw_rate
        ):
            status = "confirmed"
    return {
        "status": status,
        "games": total,
        "outcomes": {"seat_1_win": wins, "seat_2_win": losses, "draw": draws},
        "decisive_player_1_interval_95": balance,
        "draw_rate_interval_95": draw_interval,
    }


def _rank(candidate):
    q = candidate["decisive_player_1_win"]
    return (
        abs(q - 0.5) if q is not None else math.inf,
        candidate["predictions"]["blend"]["draw"],
        candidate["generator_seed"],
    )


def _simulate(simulator, output, candidates, games, batch_size, seed, journal):
    outcomes = {}
    for i, candidate in enumerate(candidates, start=1):
        map_id = candidate["ordered_map_id"]
        print(
            f"Playing {games} games on board {i}/{len(candidates)} "
            f"(seed {candidate['generator_seed']})",
            flush=True,
        )
        initial = load_state(output / "maps" / map_id / "initial-state.npz")
        counts = Counter()
        for offset in range(0, games, batch_size):
            jobs, traces, pairs = [], [], []
            for replicate in range(offset, min(offset + batch_size, games)):
                pair = _seeds(seed, candidate["generator_seed"], replicate)
                job = {
                    "config_id": simulator.config_id,
                    "ordered_map_id": map_id,
                    "layout_family_id": candidate["layout_family_id"],
                    "replicate_id": replicate,
                    "policy_seeds": list(pair),
                    "reproducibility_replay": False,
                    "initial_state_sha256": candidate["initial_state_sha256"],
                }
                job["run_id"] = json_digest(job)
                traces.append(output / "traces" / f"{job['run_id']}.jsonl")
                jobs.append(job)
                pairs.append(pair)
            results = simulator.play_many([initial] * len(pairs), pairs, traces)
            for job, trace, result in zip(jobs, traces, results, strict=True):
                counts[result["outcome"]] += 1
                row = dict(job, **{k: v for k, v in result.items() if k != "policy_seeds"})
                row.update(
                    status="completed", attempt=1, trace_path=trace.relative_to(output).as_posix()
                )
                journal.write(json.dumps(row, allow_nan=False) + "\n")
            journal.flush()
        outcomes[map_id] = counts
    return outcomes


def find_maps(
    output: Path,
    *,
    models: Path = DEFAULT_MODELS,
    maps: int = 32,
    shortlist: int = 2,
    games: int = 0,
    seed: int = 20261209,
    start_map_seed: int = 100_000_000,
    batch_size: int = 4,
    max_draw_rate: float = 0.25,
) -> dict:
    if not 1 <= shortlist <= maps or games < 0 or batch_size < 1 or seed < 0:
        raise ValueError("Use a positive map budget and shortlist, nonnegative games and seed")
    if not 0 <= start_map_seed <= 2**31 - maps:
        raise ValueError("The map seed range must fit nonnegative signed 32-bit integers")
    if not 0 < max_draw_rate < 1:
        raise ValueError("The draw-rate limit must be between 0 and 1")
    predictor = FairnessPredictor(models)
    config = replace(load_config(), checkpoint=PLATO, checkpoint_sha256=PLATO_SHA256)
    config.validate()
    simulator = BatchedSimulator(config, min(batch_size, games)) if games else Simulator(config)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "maps").mkdir()
    manifest = {
        "schema": "polytopia-fairness-run-v1",
        "status": "screening",
        "config": config.as_dict(),
        "config_id": simulator.config_id,
        "provenance": simulator.provenance,
        "base_policy_seed": seed,
        "first_map_seed": start_map_seed,
        "replicates_per_map": games,
        "model_id": predictor.model_id,
    }
    manifest_path = output / "manifest.json"
    write_json(manifest_path, manifest)
    try:
        selected, screened, families = [], [], set()
        with TemporaryDirectory(dir=output, prefix=".boards-") as temporary:
            staging = Path(temporary)
            for map_seed in range(start_map_seed, start_map_seed + maps):
                info = simulator.generate(map_seed, staging)
                board = staging / info["ordered_map_id"]
                if info["layout_family_id"] in families:
                    continue
                families.add(info["layout_family_id"])
                score = predictor.score(board)
                q, pdraw = score["decisive_player_1_win"], score["predictions"]["blend"]["draw"]
                row = {**info, **score}
                row.pop("state_path")
                screened.append(row)
                if (
                    q is not None
                    and SCREEN_BAND[0] <= q <= SCREEN_BAND[1]
                    and pdraw <= max_draw_rate
                ):
                    selected.append(row)
            selected = sorted(selected, key=_rank)[:shortlist]
            for row in selected:
                board = output / "maps" / row["ordered_map_id"]
                shutil.move(staging / row["ordered_map_id"], board)
                metadata_path = board / "metadata.json"
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                row["board"] = board.relative_to(output).as_posix()
                metadata["state_path"] = (Path(row["board"]) / "initial-state.npz").as_posix()
                write_json(metadata_path, metadata)
                write_preview(board / "layout.npz", board / "board.svg")
                row["simulation"] = confirmation({}, max_draw_rate)
        report = {
            "schema": "polytopia-map-search-v1",
            "maps_generated": maps,
            "distinct_layouts_scored": len(screened),
            "shortlist_band": list(SCREEN_BAND),
            "confirmation_band": list(FAIR_BAND),
            "max_draw_rate": max_draw_rate,
            "games_budget_per_board": games,
            "candidates": selected,
        }
        write_json(output / "search.json", report)
        write_json(output / "scores.json", sorted(screened, key=_rank))
        manifest.update(
            requested_maps=len(selected), map_seeds=[row["generator_seed"] for row in selected]
        )
        if games and selected:
            print(f"Shortlisted {len(selected)} board(s) from {len(screened)} scored", flush=True)
            (output / "traces").mkdir()
            manifest["status"] = "simulating"
            write_json(manifest_path, manifest)
            with (output / "games.jsonl").open("x", encoding="utf-8", newline="\n") as journal:
                outcomes = _simulate(simulator, output, selected, games, batch_size, seed, journal)
            total = sum(outcomes.values(), Counter())
            manifest.update(
                status="completed",
                summary={"completed_games": total.total(), "outcomes": dict(total)},
            )
            write_json(manifest_path, manifest)
            verify(
                output,
                expected_games=len(selected) * games,
                validated_provenance=simulator.provenance,
            )
            for row in selected:
                row["simulation"] = confirmation(outcomes[row["ordered_map_id"]], max_draw_rate)
            report["replay_verified_games"] = len(selected) * games
        else:
            manifest["status"] = "screened"
        for row in selected:
            write_json(output / row["board"] / "receipt.json", row)
        write_json(manifest_path, manifest)
        write_json(output / "search.json", report)
        return report
    except (Exception, KeyboardInterrupt) as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(manifest_path, manifest)
        raise
