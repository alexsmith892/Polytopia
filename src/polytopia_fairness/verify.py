"""Verify a completed dataset by replaying every recorded action without policy inference."""

import argparse
import json
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .config import Config
from .replay import inside
from .simulation import adjudicate, provenance
from .storage import (
    array_digest,
    family_id,
    file_digest,
    json_digest,
    load_state,
    observable_arrays,
    write_json,
)


def verify(run: Path, expected_games: int | None = None, *, validated_provenance=None):
    from polytopia_bot.gpu import ENGINE_REVISION
    from polytopia_bot.rl.actions import offsets, shapes
    from polytopia_bot.ruleset import rules_json
    from polytopia_engine_rs import GameBatch

    started = time.monotonic()
    run = run.resolve()
    manifest_path, journal_path = run / "manifest.json", run / "games.jsonl"
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] != "completed":
        raise ValueError("Dataset is not complete")
    config = Config(**manifest["config"])
    config.validate()
    current = provenance(config) if validated_provenance is None else validated_provenance
    for field in ("upstream_commit", "rules_digest", "engine_revision", "checkpoint_sha256"):
        if current[field] != manifest["provenance"][field]:
            raise ValueError(f"Recorded {field} differs from the verification environment")
    config_id = json_digest(config.as_dict())
    if config_id != manifest["config_id"]:
        raise ValueError("Manifest configuration ID mismatch")
    rows = [json.loads(line) for line in journal_path.read_text().splitlines()]
    completed = [
        row for row in rows if row["status"] == "completed" and not row["reproducibility_replay"]
    ]
    count = manifest["requested_maps"] * manifest["replicates_per_map"]
    if len(completed) != count or (expected_games is not None and count != expected_games):
        raise ValueError(
            f"Expected {expected_games or count} completed games, got {len(completed)}"
        )
    if len({row["run_id"] for row in completed}) != count:
        raise ValueError("Duplicate completed game IDs")
    counts = Counter(row["ordered_map_id"] for row in completed)
    if len(counts) != manifest["requested_maps"] or set(counts.values()) != {
        manifest["replicates_per_map"]
    }:
        raise ValueError("Map/replicate counts do not match the collection plan")
    engine = GameBatch(
        config.board_size,
        1,
        rules_json(),
        ENGINE_REVISION,
        config.round_cap,
        config.no_resign,
        config.max_actions,
        config.players,
        config.no_peace,
    )
    bounds, dimensions = offsets(config.board_size), shapes(config.board_size)
    maps, seen_pairs, map_seeds, artifacts = {}, set(), set(), {}
    total_actions = 0
    for game_number, row in enumerate(completed, 1):
        ordered_id = row["ordered_map_id"]
        map_dir = inside(run / "maps", ordered_id)
        if ordered_id not in maps:
            metadata = json.loads((map_dir / "metadata.json").read_text())
            initial = load_state(map_dir / "initial-state.npz")
            observable = load_state(map_dir / "observable.npz")
            layout = load_state(map_dir / "layout.npz")
            if metadata["ordered_map_id"] != ordered_id or metadata["config_id"] != config_id:
                raise ValueError("Map metadata identity mismatch")
            if array_digest(observable_arrays(initial)) != ordered_id:
                raise ValueError("Initial observable map identity mismatch")
            if array_digest(observable) != ordered_id:
                raise ValueError("Observable feature file identity mismatch")
            for field in ("terrain", "structure", "resource"):
                np.testing.assert_array_equal(layout[field], initial[f"tiles.{field}"][0])
            np.testing.assert_array_equal(
                layout["capitals"],
                [np.flatnonzero(initial["tiles.capital"][0] == seat)[0] for seat in (1, 2)],
            )
            if (
                family_id(SimpleNamespace(**layout), config.board_size)
                != metadata["layout_family_id"]
            ):
                raise ValueError("Layout family mismatch")
            if file_digest(map_dir / "initial-state.npz") != metadata["initial_state_sha256"]:
                raise ValueError("Initial state checksum mismatch")
            if file_digest(map_dir / "observable.npz") != metadata["observable_sha256"]:
                raise ValueError("Observable checksum mismatch")
            if not initial["fog"][0] or initial["turn"][0] != 0:
                raise ValueError("Saved starting state is not a fresh fog game")
            if int(initial["reference_max_turns"][0]) != config.round_cap:
                raise ValueError("Starting-state cap mismatch")
            map_seeds.add(metadata["generator_seed"])
            maps[ordered_id] = metadata, initial
            for path in map_dir.iterdir():
                if path.is_file():
                    artifacts[str(path.relative_to(run))] = file_digest(path)
        metadata, initial = maps[ordered_id]
        if row["initial_state_sha256"] != metadata["initial_state_sha256"]:
            raise ValueError("Game refers to a different initial state")
        if row["layout_family_id"] != metadata["layout_family_id"] or row["config_id"] != config_id:
            raise ValueError("Game family/configuration mismatch")
        pair = ordered_id, row["replicate_id"]
        if pair in seen_pairs or not 0 <= pair[1] < manifest["replicates_per_map"]:
            raise ValueError("Duplicate/invalid replicate")
        seen_pairs.add(pair)
        from .cli import _seeds

        expected_seeds = _seeds(manifest["base_policy_seed"], metadata["generator_seed"], pair[1])
        if list(expected_seeds) != row["policy_seeds"]:
            raise ValueError("Policy seed provenance mismatch")
        job = {
            key: row[key]
            for key in (
                "config_id",
                "ordered_map_id",
                "layout_family_id",
                "replicate_id",
                "policy_seeds",
                "reproducibility_replay",
                "initial_state_sha256",
            )
        }
        if json_digest(job) != row["run_id"]:
            raise ValueError("Game ID mismatch")
        trace_path = inside(run, row["trace_path"])
        if file_digest(trace_path) != row["trace_sha256"]:
            raise ValueError("Trace checksum mismatch")
        artifacts[row["trace_path"]] = row["trace_sha256"]
        engine.import_(initial)
        count_actions = 0
        with trace_path.open() as trace:
            for line in trace:
                entry = json.loads(line)
                scalar = engine.scalars()
                if scalar["terminated"][0] or scalar["truncated"][0]:
                    raise ValueError("Actions recorded after terminal state")
                if (entry["action"], entry["seat"], entry["round"]) != (
                    count_actions,
                    int(scalar["current_player"][0]),
                    int(scalar["turn"][0]),
                ):
                    raise ValueError("Trace action/seat/round mismatch")
                choice = entry["choice"]
                if len(choice) != 3 or any(type(value) is not int for value in choice):
                    raise ValueError("Invalid encoded action")
                family, source, target = choice
                if not 0 <= family < len(dimensions):
                    raise ValueError("Invalid action family")
                height, width = dimensions[family]
                if not (0 <= source < height and 0 <= target < width):
                    raise ValueError("Invalid action coordinates")
                index = int(bounds[family] + source * width + target)
                if not engine.legal_masks()[0, index]:
                    raise ValueError("Recorded action is illegal")
                if engine.step(*[np.array([value], np.int32) for value in choice])[0]:
                    raise ValueError("Engine rejected recorded action")
                count_actions += 1
        final = engine.export()
        if count_actions != row["actions"] or array_digest(final) != row["final_state_digest"]:
            raise ValueError("Action count or reconstructed final-state digest mismatch")
        result = adjudicate(final, config.round_cap)
        for field, value in result.items():
            if row[field] != value:
                raise ValueError(f"Reconstructed {field} mismatch")
        if int(final["turn"][0]) != row["rounds_completed"]:
            raise ValueError("Final round mismatch")
        for field in ("terminated", "truncated"):
            if bool(final[field][0]) != row[field]:
                raise ValueError(f"Final {field} mismatch")
        first_seat = int(initial["current_player"][0])
        if row["first_moving_seat"] != first_seat or metadata["first_moving_seat"] != first_seat:
            raise ValueError("First moving seat mismatch")
        winner = result["winning_seat"]
        capital = (
            int(np.flatnonzero(initial["tiles.capital"][0] == winner)[0])
            if winner is not None
            else None
        )
        if capital != row["winning_capital_tile"]:
            raise ValueError("Physical winning capital mismatch")
        np.testing.assert_array_equal(final["players.score"][0], row["raw_scores"])
        np.testing.assert_array_equal(engine.terminal_rewards()[0], row["raw_rewards"])
        total_actions += count_actions
        if game_number % 10 == 0 or game_number == len(completed):
            print(
                f"Verified {game_number}/{len(completed)} games ({total_actions} actions)",
                flush=True,
            )
    expected_seeds = manifest.get(
        "map_seeds", range(manifest["first_map_seed"], manifest["first_map_seed"] + len(maps))
    )
    if len(expected_seeds) != len(maps) or map_seeds != set(expected_seeds):
        raise ValueError("Generator seeds do not match the planned map range")
    if manifest["summary"]["completed_games"] != len(completed):
        raise ValueError("Manifest summary count mismatch")
    if manifest["summary"]["outcomes"] != dict(Counter(row["outcome"] for row in completed)):
        raise ValueError("Manifest outcome summary mismatch")
    report = {
        "schema": "polytopia-dataset-verification-v1",
        "status": "verified",
        "verified_at_utc": datetime.now(UTC).isoformat(),
        "games": len(completed),
        "maps": len(maps),
        "layout_families": len({metadata["layout_family_id"] for metadata, _ in maps.values()}),
        "actions_replayed": total_actions,
        "outcomes": dict(Counter(row["outcome"] for row in completed)),
        "failed_attempts": sum(row["status"] == "failed" for row in rows),
        "manifest_sha256": file_digest(manifest_path),
        "journal_sha256": file_digest(journal_path),
        "artifact_sha256": artifacts,
        "verifier_sha256": file_digest(Path(__file__)),
        "seconds": time.monotonic() - started,
    }
    write_json(run / "verification.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--expected-games", type=int)
    args = parser.parse_args()
    report = verify(args.run, args.expected_games)
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "artifact_sha256"}, indent=2
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
