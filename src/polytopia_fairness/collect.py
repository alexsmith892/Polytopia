"""Collect cohorts of games with batched inference and the standard artifact format."""

import argparse
import json
import os
import statistics
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from .batch import BatchedSimulator
from .cli import _seeds
from .config import ROOT, load_config
from .storage import file_digest, json_digest, load_state, write_json


def collect(
    config,
    output,
    maps,
    replicates,
    base_seed,
    start_seed,
    batch_size,
    *,
    prepare_only=False,
    validated_provenance=None,
    guard=None,
):
    if min(maps, replicates, batch_size) < 1 or base_seed < 0:
        raise ValueError("Counts must be positive and policy seed nonnegative")
    if not 0 <= start_seed < 2**31 - maps:
        raise ValueError("Map seed range must fit a nonnegative signed 32-bit integer")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "maps").mkdir()
    (output / "traces").mkdir()
    manifest_path = output / "manifest.json"
    manifest = {
        "schema": "polytopia-fairness-run-v1",
        "status": "initializing",
        "started_at_utc": datetime.now(UTC).isoformat(),
        "config": config.as_dict(),
        "config_id": json_digest(config.as_dict()),
        "requested_maps": maps,
        "replicates_per_map": replicates,
        "base_policy_seed": base_seed,
        "first_map_seed": start_seed,
        "smoke": False,
        "execution": {
            "writer_pid": os.getpid(),
            "method": "fixed_cohort_batched_policy_rust_engine",
            "batch_size": batch_size,
            "game_seconds_definition": "elapsed cohort seconds until this lane finishes",
            "source_sha256": {
                name: file_digest(ROOT / "src/polytopia_fairness" / name)
                for name in ("batch.py", "collect.py", "simulation.py")
            },
        },
    }
    write_json(manifest_path, manifest)
    started = time.monotonic()
    completed, jobs, map_ids, cohorts = [], [], set(), []
    failures = 0
    try:
        print(f"Loading frozen policy; inference batch size {batch_size}...", flush=True)
        simulator = (
            BatchedSimulator(config, batch_size)
            if validated_provenance is None
            else BatchedSimulator(config, batch_size, validated_provenance=validated_provenance)
        )
        manifest.update(
            provenance=simulator.provenance, devices=simulator.devices, status="running"
        )
        # Record the accelerator packages separately without changing the endpoint config ID.
        import importlib.metadata

        manifest["execution"]["accelerator_packages"] = {
            distribution.metadata["Name"]: distribution.version
            for distribution in importlib.metadata.distributions()
            if distribution.metadata["Name"].startswith(("jax-", "nvidia-"))
        }
        print(f"Devices: {simulator.devices}", flush=True)
        write_json(manifest_path, manifest)
        for index in range(maps):
            if guard is not None:
                guard()
            map_seed = start_seed + index
            metadata = simulator.generate(map_seed, output / "maps")
            if metadata["ordered_map_id"] in map_ids:
                raise ValueError("Duplicate generated board; choose another map seed range")
            map_ids.add(metadata["ordered_map_id"])
            metadata["state_path"] = str(Path(metadata["state_path"]).relative_to(output))
            write_json(output / "maps" / metadata["ordered_map_id"] / "metadata.json", metadata)
            for replicate in range(replicates):
                job = {
                    "config_id": simulator.config_id,
                    "ordered_map_id": metadata["ordered_map_id"],
                    "layout_family_id": metadata["layout_family_id"],
                    "replicate_id": replicate,
                    "policy_seeds": list(_seeds(base_seed, map_seed, replicate)),
                    "reproducibility_replay": False,
                    "initial_state_sha256": metadata["initial_state_sha256"],
                }
                job["run_id"] = json_digest(job)
                jobs.append((job, output / metadata["state_path"]))
        if prepare_only:
            (output / "games.jsonl").touch(exist_ok=False)
            manifest.update(status="prepared", completed_games=0)
            write_json(manifest_path, manifest)
            print(f"Prepared {maps} maps and {len(jobs)} jobs; no games played", flush=True)
            return manifest
        with (output / "games.jsonl").open("x", encoding="utf-8") as journal:
            for offset in range(0, len(jobs), batch_size):
                cohort = jobs[offset : offset + batch_size]
                manifest["active_jobs"] = [job for job, _ in cohort]
                write_json(manifest_path, manifest)
                states = [load_state(path) for _, path in cohort]
                seeds = [tuple(job["policy_seeds"]) for job, _ in cohort]
                print(
                    f"Cohort {offset // batch_size + 1}: games {offset + 1}–{offset + len(cohort)}"
                    f"/{len(jobs)}",
                    flush=True,
                )
                for attempt in range(1, 3):
                    paths = [
                        output / "traces" / f"{job['run_id']}-attempt-{attempt}.jsonl"
                        for job, _ in cohort
                    ]
                    batch_started = time.monotonic()
                    try:
                        results = simulator.play_many(states, seeds, paths)
                    except Exception as error:
                        # An incomplete cohort is retained as missing, never turned into labels.
                        failures += len(cohort)
                        for (job, _), path in zip(cohort, paths, strict=True):
                            row = dict(
                                job,
                                attempt=attempt,
                                status="failed",
                                outcome=None,
                                winning_seat=None,
                                error=f"{type(error).__name__}: {error}",
                                trace_path=str(path.relative_to(output)),
                            )
                            journal.write(json.dumps(row, allow_nan=False) + "\n")
                        journal.flush()
                        print(f"  Cohort attempt {attempt} failed: {error}", flush=True)
                        if attempt == 2:
                            raise
                        continue
                    cohort_seconds = time.monotonic() - batch_started
                    for (job, _), path, result in zip(cohort, paths, results, strict=True):
                        row = dict(
                            job,
                            **result,
                            attempt=attempt,
                            status="completed",
                            trace_path=str(path.relative_to(output)),
                        )
                        journal.write(json.dumps(row, allow_nan=False) + "\n")
                        completed.append(row)
                    journal.flush()
                    cohorts.append(
                        {
                            "games": len(cohort),
                            "seconds": cohort_seconds,
                            "actions": sum(result["actions"] for result in results),
                        }
                    )
                    manifest["completed_games"] = len(completed)
                    manifest["cohorts"] = cohorts
                    write_json(manifest_path, manifest)
                    print(
                        f"  Saved {len(completed)}/{len(jobs)}; cohort {cohort_seconds:.2f}s",
                        flush=True,
                    )
                    break
        summary = {
            "completed_games": len(completed),
            "distinct_maps": len(map_ids),
            "failed_attempts": failures,
            "outcomes": dict(Counter(row["outcome"] for row in completed)),
            "terminal_reasons": dict(Counter(row["terminal_reason"] for row in completed)),
            "cap_rate": sum(row["truncated"] for row in completed) / len(completed),
            "median_game_seconds": statistics.median(row["seconds"] for row in completed),
            "cohort_seconds": sum(cohort["seconds"] for cohort in cohorts),
            "total_seconds": time.monotonic() - started,
        }
        summary["games_per_hour_including_setup"] = len(completed) * 3600 / summary["total_seconds"]
        manifest.update(status="completed", summary=summary)
        manifest.pop("active_jobs", None)
        write_json(manifest_path, manifest)
        print(json.dumps(summary, indent=2), flush=True)
        return manifest
    except BaseException as error:
        manifest.update(
            status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            error=f"{type(error).__name__}: {error}",
        )
        write_json(manifest_path, manifest)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--maps", type=int, default=75)
    parser.add_argument("--replicates", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--start-map-seed", type=int, default=30000)
    parser.add_argument(
        "--prepare-only", action="store_true", help="Save initial maps for supervised generation"
    )
    args = parser.parse_args()
    collect(
        load_config(),
        args.out,
        args.maps,
        args.replicates,
        args.seed,
        args.start_map_seed,
        args.batch_size,
        prepare_only=args.prepare_only,
    )


if __name__ == "__main__":
    main()
