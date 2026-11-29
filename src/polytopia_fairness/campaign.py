"""Time- and space-bounded collection into independent, replay-compatible shards."""

import argparse
import json
import math
import os
import shutil
import sqlite3
import subprocess
import time
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .collect import collect
from .config import ROOT, load_config
from .recover import resume
from .simulation import provenance
from .storage import file_digest, json_digest, write_json
from .verify import verify


class CollectionStopped(RuntimeError):
    """The requested collection budget was exhausted; saved evidence remains valid."""


class Budget:
    def __init__(self, path, seconds, min_free_bytes):
        if not math.isfinite(seconds) or seconds <= 0 or min_free_bytes < 0:
            raise ValueError("Duration must be finite and positive; disk reserve nonnegative")
        self.path = path
        self.started = time.monotonic()
        self.deadline = self.started + seconds
        self.min_free_bytes = min_free_bytes

    def check(self):
        if time.monotonic() >= self.deadline:
            raise CollectionStopped("time_limit")
        if shutil.disk_usage(self.path).free < self.min_free_bytes:
            raise CollectionStopped("disk_reserve")


def open_catalog(path):
    database = sqlite3.connect(path)
    database.executescript("""
        PRAGMA foreign_keys = ON;
        CREATE TABLE shards (
            shard TEXT PRIMARY KEY, first_map_seed INTEGER UNIQUE NOT NULL,
            maps INTEGER NOT NULL, games INTEGER NOT NULL,
            status TEXT NOT NULL, verification_sha256 TEXT
        );
        CREATE TABLE maps (
            ordered_map_id TEXT PRIMARY KEY, layout_family_id TEXT NOT NULL,
            generator_seed INTEGER UNIQUE NOT NULL, shard TEXT NOT NULL REFERENCES shards(shard),
            metadata_path TEXT NOT NULL
        );
        CREATE TABLE games (
            run_id TEXT PRIMARY KEY, ordered_map_id TEXT NOT NULL REFERENCES maps(ordered_map_id),
            layout_family_id TEXT NOT NULL, replicate_id INTEGER NOT NULL,
            outcome TEXT NOT NULL, shard TEXT NOT NULL REFERENCES shards(shard),
            trace_path TEXT NOT NULL, record_json TEXT NOT NULL,
            UNIQUE(ordered_map_id, replicate_id)
        );
        CREATE INDEX games_family ON games(layout_family_id);
        CREATE INDEX games_outcome ON games(outcome);
        CREATE VIEW verified_games AS
            SELECT games.* FROM games JOIN shards USING(shard) WHERE shards.status = 'verified';
    """)
    return database


def index_verified(database, campaign, run, report):
    """One transaction publishes a fully audited shard; partial attempts never become labels."""
    shard = run.relative_to(campaign).as_posix()
    rows = [json.loads(line) for line in (run / "games.jsonl").read_text().splitlines()]
    completed = [row for row in rows if row["status"] == "completed"]
    if len(completed) != report["games"]:
        raise ValueError("Audit/index count mismatch")
    if file_digest(run / "games.jsonl") != report["journal_sha256"]:
        raise ValueError("Journal changed after verification")
    if file_digest(run / "manifest.json") != report["manifest_sha256"]:
        raise ValueError("Manifest changed after verification")
    with database:
        for path in sorted((run / "maps").glob("*/metadata.json")):
            metadata = json.loads(path.read_text())
            database.execute(
                "INSERT INTO maps VALUES (?, ?, ?, ?, ?)",
                (
                    metadata["ordered_map_id"],
                    metadata["layout_family_id"],
                    metadata["generator_seed"],
                    shard,
                    path.relative_to(campaign).as_posix(),
                ),
            )
        for row in completed:
            database.execute(
                "INSERT INTO games VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    row["run_id"],
                    row["ordered_map_id"],
                    row["layout_family_id"],
                    row["replicate_id"],
                    row["outcome"],
                    shard,
                    (Path(shard) / row["trace_path"]).as_posix(),
                    json.dumps(row, allow_nan=False),
                ),
            )
        database.execute(
            "UPDATE shards SET status = 'verified', verification_sha256 = ? WHERE shard = ?",
            (file_digest(run / "verification.json"), shard),
        )


def campaign(
    output,
    seconds=3600,
    min_free_gib=10,
    start_seed=40000,
    maps_per_shard=8,
    replicates=4,
    batch_size=32,
    base_seed=20261129,
):
    if min(maps_per_shard, replicates, batch_size) < 1:
        raise ValueError("Counts must be positive")
    if maps_per_shard * replicates > batch_size:
        raise ValueError("Each shard must fit one worker cohort")
    if not math.isfinite(min_free_gib) or min_free_gib < 0:
        raise ValueError("Disk reserve must be finite and nonnegative")
    output = output.resolve()
    # Data is deliberately local. Refuse a destination that Git would pick up.
    subprocess.run(
        ["git", "check-ignore", "-q", str(output / "manifest.json")], cwd=ROOT, check=True
    )
    budget = Budget(output.parent, seconds, int(min_free_gib * 2**30))
    output.mkdir(parents=True, exist_ok=False)
    budget.path = output
    started = datetime.now(UTC)
    config = load_config()
    manifest = {
        "schema": "polytopia-fairness-campaign-v1",
        "status": "initializing",
        "started_at_utc": started.isoformat(),
        "generation_deadline_utc": (started + timedelta(seconds=seconds)).isoformat(),
        "duration_seconds": seconds,
        "min_free_bytes": budget.min_free_bytes,
        "initial_free_bytes": shutil.disk_usage(output).free,
        "config": config.as_dict(),
        "config_id": json_digest(config.as_dict()),
        "writer_pid": os.getpid(),
        "first_map_seed": start_seed,
        "next_map_seed": start_seed,
        "maps_per_shard": maps_per_shard,
        "replicates_per_map": replicates,
        "batch_size": batch_size,
        "base_policy_seed": base_seed,
        "worker_environment": {
            name: os.environ.get(name)
            for name in ("JAX_COMPILATION_CACHE_DIR", "XLA_PYTHON_CLIENT_PREALLOCATE")
        },
        "completed_games": 0,
        "verified_games": 0,
        "source_sha256": {
            path.name: file_digest(path)
            for path in sorted((ROOT / "src/polytopia_fairness").glob("*.py"))
        },
    }
    manifest_path = output / "manifest.json"
    write_json(manifest_path, manifest)
    database = open_catalog(output / "catalog.sqlite")
    completed_runs = []
    active = None
    try:
        print(
            f"Validating sources; collection deadline {manifest['generation_deadline_utc']}",
            flush=True,
        )
        current = provenance(config)
        manifest.update(provenance=current, status="collecting")
        write_json(manifest_path, manifest)
        while True:
            budget.check()
            number = len(completed_runs) + 1
            active = output / "shards" / f"{number:06d}"
            shard = active.relative_to(output).as_posix()
            seed = manifest["next_map_seed"]
            # Allocate before generation: interrupted ranges stay reserved.
            manifest["next_map_seed"] += maps_per_shard
            manifest["active_shard"] = shard
            write_json(manifest_path, manifest)
            with database:
                database.execute(
                    "INSERT INTO shards VALUES (?, ?, ?, ?, ?, NULL)",
                    (shard, seed, maps_per_shard, maps_per_shard * replicates, "preparing"),
                )
            collect(
                config,
                active,
                maps_per_shard,
                replicates,
                base_seed,
                seed,
                batch_size,
                prepare_only=True,
                validated_provenance=current,
                guard=budget.check,
            )
            print(
                f"Campaign shard {number}; {manifest['completed_games']} saved; "
                f"{budget.deadline - time.monotonic():.0f}s remaining",
                flush=True,
            )
            resume(active, batch_size=batch_size, validated_provenance=current, guard=budget.check)
            completed_runs.append(active)
            manifest["completed_games"] += maps_per_shard * replicates
            manifest["free_bytes"] = shutil.disk_usage(output).free
            with database:
                database.execute(
                    "UPDATE shards SET status = 'completed_unverified' WHERE shard = ?", (shard,)
                )
            active = None
            manifest.pop("active_shard", None)
            write_json(manifest_path, manifest)
    except CollectionStopped as error:
        manifest["stop_reason"] = str(error)
    except KeyboardInterrupt:
        manifest["stop_reason"] = "user_interrupt"
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(manifest_path, manifest)
        database.close()
        raise
    manifest.update(
        status="verifying",
        generation_stopped_at_utc=datetime.now(UTC).isoformat(),
        generation_seconds=time.monotonic() - budget.started,
    )
    if active is not None:
        relative = active.relative_to(output).as_posix()
        with database:
            database.execute(
                "UPDATE shards SET status = 'interrupted' WHERE shard = ?", (relative,)
            )
        if (active / "manifest.json").exists():
            partial = json.loads((active / "manifest.json").read_text())
            partial.update(status="interrupted", error=manifest["stop_reason"])
            write_json(active / "manifest.json", partial)
    write_json(manifest_path, manifest)
    try:
        # Inference has stopped. Replay every saved action before publishing training labels.
        for run in completed_runs:
            print(f"Auditing {run.relative_to(output)}", flush=True)
            report = verify(run, validated_provenance=current)
            index_verified(database, output, run, report)
            manifest["verified_games"] += report["games"]
            write_json(manifest_path, manifest)
        with (output / "completed-games.jsonl").open("x", encoding="utf-8") as index:
            for shard, payload in database.execute(
                "SELECT shard, record_json FROM verified_games ORDER BY shard, run_id"
            ):
                index.write(json.dumps(dict(json.loads(payload), shard=shard)) + "\n")
        manifest.update(
            status="completed",
            finished_at_utc=datetime.now(UTC).isoformat(),
            final_free_bytes=shutil.disk_usage(output).free,
            outcomes=dict(
                Counter(row[0] for row in database.execute("SELECT outcome FROM verified_games"))
            ),
            distinct_maps=database.execute("SELECT COUNT(*) FROM maps").fetchone()[0],
            distinct_layout_families=database.execute(
                "SELECT COUNT(DISTINCT layout_family_id) FROM maps"
            ).fetchone()[0],
            index_sha256=file_digest(output / "completed-games.jsonl"),
        )
        write_json(manifest_path, manifest)
        print(json.dumps(manifest, indent=2), flush=True)
        return manifest
    except BaseException as error:
        manifest.update(status="verification_failed", error=f"{type(error).__name__}: {error}")
        write_json(manifest_path, manifest)
        raise
    finally:
        database.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=3600)
    parser.add_argument("--min-free-gib", type=float, default=10)
    parser.add_argument(
        "--start-map-seed",
        type=int,
        required=True,
        help="Fresh seed range; consult previous campaign manifests",
    )
    args = parser.parse_args()
    campaign(args.out, args.seconds, args.min_free_gib, args.start_map_seed)


if __name__ == "__main__":
    main()
