"""Commands for simulation, replay, fairness model training, and paired comparison."""

import argparse
import json
import sqlite3
import statistics
import time
from collections import Counter
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .config import ROOT, load_config
from .simulation import Simulator, provenance
from .storage import json_digest, load_state, write_json


def _seeds(base: int, map_seed: int, replicate: int) -> tuple[int, int]:
    values = np.random.SeedSequence([base, map_seed, replicate]).generate_state(2)
    return int(values[0]), int(values[1])


def run(
    config,
    output: Path,
    maps: int,
    replicates: int,
    base_seed: int,
    start_seed: int,
    *,
    smoke: bool = False,
) -> dict:
    output = output.resolve()
    # Existing runs are immutable: pick a new output folder for each invocation.
    output.mkdir(parents=True, exist_ok=False)
    (output / "maps").mkdir()
    (output / "traces").mkdir()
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
        "smoke": smoke,
    }
    manifest_path = output / "manifest.json"
    write_json(manifest_path, manifest)
    started = time.monotonic()
    completed, map_ids = [], set()
    failures = 0
    try:
        print("Loading frozen hero policy and CPU engine...", flush=True)
        simulator = Simulator(config)
        manifest.update(
            provenance=simulator.provenance, devices=simulator.devices, status="running"
        )
        write_json(manifest_path, manifest)
        with (output / "games.jsonl").open("x", encoding="utf-8") as journal:
            for index in range(maps):
                map_seed = start_seed + index
                metadata = simulator.generate(map_seed, output / "maps")
                if metadata["ordered_map_id"] in map_ids:
                    raise ValueError("Duplicate generated board; choose another map seed range")
                map_ids.add(metadata["ordered_map_id"])
                initial = load_state(Path(metadata["state_path"]))
                # Store portable paths; the engine restart artifact is separate from model features.
                metadata["state_path"] = str(Path(metadata["state_path"]).relative_to(output))
                write_json(output / "maps" / metadata["ordered_map_id"] / "metadata.json", metadata)
                first_result = None
                for replicate in range(replicates + int(smoke)):
                    replay = smoke and replicate == replicates
                    seeds = _seeds(base_seed, map_seed, 0 if replay else replicate)
                    job = {
                        "config_id": simulator.config_id,
                        "ordered_map_id": metadata["ordered_map_id"],
                        "layout_family_id": metadata["layout_family_id"],
                        "replicate_id": 0 if replay else replicate,
                        "policy_seeds": list(seeds),
                        "reproducibility_replay": replay,
                        "initial_state_sha256": metadata["initial_state_sha256"],
                    }
                    job["run_id"] = json_digest(job)
                    manifest["active_job"] = job
                    write_json(manifest_path, manifest)
                    print(
                        f"Map {index + 1}/{maps}, game {replicate + 1}"
                        + (" (same-seed replay)" if replay else ""),
                        flush=True,
                    )
                    for attempt in range(1, 3):
                        row = dict(job, attempt=attempt)
                        trace = output / "traces" / f"{job['run_id']}-attempt-{attempt}.jsonl"
                        try:
                            row.update(simulator.play(initial, seeds, trace))
                            row["status"] = "completed"
                        except Exception as error:
                            row.update(
                                status="failed",
                                error=f"{type(error).__name__}: {error}",
                                winning_seat=None,
                                outcome=None,
                            )
                            failures += 1
                        row["trace_path"] = str(trace.relative_to(output))
                        journal.write(json.dumps(row, allow_nan=False) + "\n")
                        journal.flush()
                        if row["status"] == "completed":
                            if replay:
                                if (row["trace_sha256"], row["final_state_digest"]) != (
                                    first_result["trace_sha256"],
                                    first_result["final_state_digest"],
                                ):
                                    raise RuntimeError("Same-seed replay diverged")
                                manifest["same_seed_replay_verified"] = True
                            else:
                                completed.append(row)
                                first_result = first_result or row
                            print(
                                f"  {row['outcome']}: {row['terminal_reason']}, "
                                f"{row['rounds_completed']} rounds, {row['seconds']:.2f}s",
                                flush=True,
                            )
                            break
                        print(f"  Attempt {attempt} failed: {row['error']}", flush=True)
                    else:
                        raise RuntimeError(f"Job {job['run_id']} failed twice; see games.jsonl")
        if smoke:
            manifest["fresh_policy_streams_differ"] = (
                len({r["trace_sha256"] for r in completed}) > 1
            )
            if not manifest["fresh_policy_streams_differ"]:
                raise RuntimeError(
                    "Fresh policy streams produced identical traces; inspect sampling"
                )
        summary = {
            "completed_games": len(completed),
            "distinct_maps": len(map_ids),
            "failed_attempts": failures,
            "outcomes": dict(Counter(row["outcome"] for row in completed)),
            "terminal_reasons": dict(Counter(row["terminal_reason"] for row in completed)),
            "cap_rate": sum(row["truncated"] for row in completed) / len(completed),
            "median_game_seconds": statistics.median(row["seconds"] for row in completed),
            "total_seconds": time.monotonic() - started,
        }
        summary["primary_games_per_second_including_setup_and_replay"] = (
            len(completed) / summary["total_seconds"]
        )
        manifest.update(status="completed", summary=summary)
        manifest.pop("active_job", None)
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
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pilot.toml")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Verify pinned code, checkpoint, and engine import")
    replay = commands.add_parser("replay", help="Verify and watch a saved game in Replay Studio")
    replay.add_argument(
        "run", type=Path, help="Run directory containing manifest.json and games.jsonl"
    )
    replay.add_argument(
        "--game", type=int, default=1, help="1-based completed non-replay game number"
    )
    replay.add_argument("--storage", type=Path, default=ROOT / "runs/studio")
    replay.add_argument("--port", type=int, default=8765)
    replay.add_argument("--export-only", action="store_true", help="Write replay without a server")
    replay.add_argument(
        "--no-browser", action="store_true", help="Print URL without opening browser"
    )
    training = commands.add_parser("train", help="Fit the fairness CNN to the handoff database")
    training.add_argument("--db", type=Path, help="SQLite dataset (default: data/fairness.sqlite3)")
    training.add_argument("--config-id", help="Frozen configuration ID if the database has several")
    training.add_argument(
        "--out", type=Path, default=Path("results"), help="New directory (default: results/)"
    )
    training.add_argument("--epochs", type=int, default=20)
    training.add_argument("--folds", type=int, default=5, help="Layout-family validation folds")
    training.add_argument("--patience", type=int, help="Stop after this many unimproved epochs")
    training.add_argument("--conv-channels", type=int, nargs=4, metavar="WIDTH")
    training.add_argument("--expansion-features", action="store_true", help="Use v3 map features")
    training.add_argument(
        "--capital-pooling", action="store_true", help="Pool globally and at capitals"
    )
    training.add_argument(
        "--average-orientations", action="store_true", help="Average over eight orientations"
    )
    training.add_argument(
        "--factorized-outcomes", action="store_true", help="Separate draws from decisive wins"
    )
    training.add_argument("--batch-size", type=int, default=16)
    training.add_argument("--learning-rate", type=float, default=1e-3)
    training.add_argument("--seed", type=int, default=20261129)
    training.add_argument("--model-seed", type=int, help="Random seed independent of the split")
    training.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    training.add_argument(
        "--augment", action="store_true", help="Train on all eight rotations and reflections"
    )
    paired = commands.add_parser("paired-plan", help="Inspect the Hero matches in a SQLite export")
    paired.add_argument("--db", type=Path, required=True)
    collect = commands.add_parser("paired-collect", help="Play and save matched Plato self-play")
    collect.add_argument("--db", type=Path, required=True)
    collect.add_argument("--run", type=Path, required=True)
    collect.add_argument("--batch-size", type=int, default=32)
    collect.add_argument("--platform", choices=("cpu", "cuda"), default="cpu")
    collect.add_argument("--shards", type=int, default=1)
    collect.add_argument("--shard", type=int, default=0)
    collect.add_argument("--limit", type=int, help="Maximum new games for this invocation")
    collect.add_argument("--timeout", type=float, default=900, help="Seconds per cohort")
    compare = commands.add_parser("paired-compare", help="Fit and cross-evaluate both predictors")
    compare.add_argument("--db", type=Path, required=True)
    compare.add_argument("--run", type=Path, required=True)
    compare.add_argument("--out", type=Path, required=True)
    compare.add_argument("--epochs", type=int, default=12)
    compare.add_argument("--folds", type=int, default=5)
    compare.add_argument("--seed", type=int, default=20261129)
    compare.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    fresh_plan = commands.add_parser("plato-prepare", help="Freeze fresh Plato self-play maps")
    fresh_plan.add_argument("--run", type=Path, required=True)
    fresh_plan.add_argument("--maps", type=int, default=1000)
    fresh_plan.add_argument("--replicates", type=int, default=30)
    fresh_plan.add_argument("--shards", type=int, default=128)
    fresh_plan.add_argument("--start-map-seed", type=int, default=1000000)
    fresh_plan.add_argument("--seed", type=int, default=20261204)
    fresh_plan.add_argument("--round-cap", type=int)
    fresh_collect = commands.add_parser(
        "plato-collect", help="Collect a shard of fresh Plato games"
    )
    fresh_collect.add_argument("--run", type=Path, required=True)
    fresh_collect.add_argument("--shard", type=int, default=0)
    fresh_collect.add_argument("--platform", choices=("cpu", "cuda"), default="cpu")
    fresh_collect.add_argument("--batch-size", type=int, default=32)
    fresh_collect.add_argument("--max-maps", type=int)
    fresh_status = commands.add_parser("plato-status", help="Check progress or verify fresh games")
    fresh_status.add_argument("--run", type=Path, required=True)
    fresh_status.add_argument("--verify", action="store_true")
    fresh_status.add_argument("--index", type=Path, help="Write JSONL outcomes for a completed run")
    for name, maps, replicates in (("smoke", 1, 2), ("pilot", 20, 4)):
        command = commands.add_parser(name)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--maps", type=int, default=maps)
        command.add_argument("--replicates", type=int, default=replicates)
        command.add_argument("--seed", type=int, default=20261129)
        command.add_argument("--start-map-seed", type=int, default=10000)
        command.add_argument("--round-cap", type=int, help="Override cap for short diagnostics")
    args = parser.parse_args()
    try:
        if args.command.startswith("plato-"):
            from . import fresh

            if args.command == "plato-prepare":
                config = load_config(args.config)
                if args.round_cap is not None:
                    config = replace(config, round_cap=args.round_cap)
                report = fresh.prepare(
                    config, args.run, args.maps, args.replicates, args.seed, args.start_map_seed,
                    args.shards,
                )
            elif args.command == "plato-collect":
                report = fresh.collect(
                    args.run, args.shard, platform=args.platform, batch_size=args.batch_size,
                    max_maps=args.max_maps,
                )
            else:
                report = fresh.status(args.run, verify=args.verify, index=args.index)
            print(json.dumps(report, indent=2))
            return
        if args.command.startswith("paired-"):
            from .paired import collect, load_plan, open_dataset

            with closing(open_dataset(args.db)) as database:
                database.execute("BEGIN")
                if args.command == "paired-plan":
                    report, _, _, _ = load_plan(database)
                elif args.command == "paired-collect":
                    report = collect(
                        database,
                        args.run,
                        batch_size=args.batch_size,
                        platform=args.platform,
                        shards=args.shards,
                        shard=args.shard,
                        limit=args.limit,
                        timeout=args.timeout,
                    )
                else:
                    from .ml.compare import compare

                    report = compare(
                        database,
                        args.db,
                        args.run,
                        args.out,
                        epochs=args.epochs,
                        folds=args.folds,
                        seed=args.seed,
                        device=args.device,
                    )
            print(json.dumps(report, indent=2))
            return
        if args.command == "train":
            try:
                from .ml.data import (
                    BUNDLED_CHECKOUT_DB,
                    DEFAULT_DB,
                    EXPANSION_FEATURE_SCHEMA,
                    FEATURE_SCHEMA,
                )
                from .ml.train import train
            except ModuleNotFoundError as error:
                if error.name not in {"torch", "matplotlib"}:
                    raise
                raise ValueError(
                    "Install PyTorch and Matplotlib or run with "
                    "`uv run --locked --with torch --with matplotlib`"
                ) from error

            database = args.db or DEFAULT_DB
            if args.db is None and not database.is_file() and BUNDLED_CHECKOUT_DB.is_file():
                database = BUNDLED_CHECKOUT_DB
            feature_schema = EXPANSION_FEATURE_SCHEMA if args.expansion_features else FEATURE_SCHEMA
            try:
                report = train(
                    database,
                    args.out,
                    config_id=args.config_id,
                    epochs=args.epochs,
                    folds=args.folds,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                    seed=args.seed,
                    device=args.device,
                    augment=args.augment,
                    patience=args.patience,
                    conv_channels=tuple(args.conv_channels) if args.conv_channels else None,
                    feature_schema=feature_schema,
                    capital_pooling=args.capital_pooling,
                    average_orientations=args.average_orientations,
                    factorized_outcomes=args.factorized_outcomes,
                    model_seed=args.model_seed,
                )
            except (FileNotFoundError, sqlite3.Error) as error:
                raise ValueError(str(error)) from error
            print(
                json.dumps(
                    {
                        "folds": report["training"]["folds"],
                        "selected_epoch": report["selected_epoch"],
                        "test": report["test"],
                    },
                    indent=2,
                )
            )
            print(
                f"Saved model.pt, metrics.json, log-loss.csv, log-loss.png, "
                f"and model-report.html in {args.out}"
            )
            return
        if args.command == "replay":
            from .replay import export_replay, launch_viewer

            if not 1 <= args.port <= 65535:
                raise ValueError("port must be 1..65535")
            receipt = export_replay(args.run, args.game, args.storage)
            if not args.export_only:
                launch_viewer(receipt, args.storage, args.port, browser=not args.no_browser)
            return
        config = load_config(args.config)
        if args.command == "doctor":
            import os

            os.environ.setdefault("JAX_PLATFORMS", "cpu")
            import jax
            import polytopia_engine_rs  # noqa: F401

            print(
                json.dumps(
                    dict(provenance(config), devices=[str(d) for d in jax.devices()]), indent=2
                )
            )
            return
        if args.maps < 1 or args.replicates < 1 or args.seed < 0:
            raise ValueError("maps/replicates must be positive and seed nonnegative")
        if not 0 <= args.start_map_seed < 2**31 - args.maps:
            raise ValueError("Map seed range must fit a nonnegative signed 32-bit integer")
        if args.command == "smoke" and (args.maps != 1 or args.replicates < 2):
            raise ValueError("smoke needs exactly one map and at least two fresh replicates")
        if args.round_cap is not None:
            config = replace(config, round_cap=args.round_cap)
            config.validate()
        run(
            config,
            args.out,
            args.maps,
            args.replicates,
            args.seed,
            args.start_map_seed,
            smoke=args.command == "smoke",
        )
    except (ValueError, FileExistsError, sqlite3.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
