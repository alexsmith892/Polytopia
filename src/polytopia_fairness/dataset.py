"""Append verified runs to one portable SQLite dataset, including maps and traces."""

import argparse
import gzip
import hashlib
import io
import json
import sqlite3
import subprocess
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from .config import ROOT
from .storage import json_digest

DEFAULT_DB = ROOT / "data/datasets/fairness.sqlite3"
SCHEMA_VERSION = 1
MAP_FILES = ("metadata.json", "layout.npz", "observable.npz", "initial-state.npz")
JOB_FIELDS = (
    "config_id",
    "ordered_map_id",
    "layout_family_id",
    "replicate_id",
    "policy_seeds",
    "reproducibility_replay",
    "initial_state_sha256",
)
IDENTITY_FIELDS = JOB_FIELDS + (
    "outcome",
    "winning_seat",
    "terminal_reason",
    "first_moving_seat",
    "actions",
    "rounds_completed",
    "terminated",
    "truncated",
    "raw_scores",
    "raw_rewards",
    "trace_sha256",
    "final_state_digest",
    "winning_capital_tile",
    "event_randomness",
)

SCHEMA = """
CREATE TABLE dataset_info (schema_version INTEGER NOT NULL);
INSERT INTO dataset_info VALUES (1);
CREATE TABLE configs (config_id TEXT PRIMARY KEY, config_json TEXT NOT NULL);
CREATE TABLE artifacts (
    sha256 TEXT PRIMARY KEY, codec TEXT NOT NULL CHECK(codec = 'gzip'),
    raw_bytes INTEGER NOT NULL, data BLOB NOT NULL
);
CREATE TABLE sources (
    source_id TEXT PRIMARY KEY, config_id TEXT NOT NULL REFERENCES configs(config_id),
    origin TEXT NOT NULL, imported_at_utc TEXT NOT NULL,
    manifest_sha256 TEXT NOT NULL REFERENCES artifacts(sha256),
    journal_sha256 TEXT NOT NULL REFERENCES artifacts(sha256),
    verification_sha256 TEXT NOT NULL REFERENCES artifacts(sha256),
    games INTEGER NOT NULL
);
CREATE TABLE source_artifacts (
    source_id TEXT NOT NULL REFERENCES sources(source_id), path TEXT NOT NULL,
    sha256 TEXT NOT NULL REFERENCES artifacts(sha256), PRIMARY KEY(source_id, path)
);
CREATE TABLE maps (
    config_id TEXT NOT NULL REFERENCES configs(config_id), ordered_map_id TEXT NOT NULL,
    layout_family_id TEXT NOT NULL,
    layout_sha256 TEXT NOT NULL REFERENCES artifacts(sha256),
    observable_sha256 TEXT NOT NULL REFERENCES artifacts(sha256),
    PRIMARY KEY(config_id, ordered_map_id)
);
CREATE TABLE games (
    run_id TEXT PRIMARY KEY, config_id TEXT NOT NULL, ordered_map_id TEXT NOT NULL,
    layout_family_id TEXT NOT NULL, replicate_id INTEGER NOT NULL,
    policy_seed_1 INTEGER NOT NULL, policy_seed_2 INTEGER NOT NULL,
    outcome TEXT NOT NULL CHECK(outcome IN ('seat_1_win', 'seat_2_win', 'draw')),
    winning_seat INTEGER, first_moving_seat INTEGER NOT NULL,
    rounds_completed INTEGER NOT NULL, actions INTEGER NOT NULL,
    initial_state_sha256 TEXT NOT NULL REFERENCES artifacts(sha256),
    trace_sha256 TEXT NOT NULL REFERENCES artifacts(sha256),
    final_state_digest TEXT NOT NULL, identity_sha256 TEXT NOT NULL, record_json TEXT NOT NULL,
    FOREIGN KEY(config_id, ordered_map_id) REFERENCES maps(config_id, ordered_map_id),
    UNIQUE(config_id, ordered_map_id, initial_state_sha256, policy_seed_1, policy_seed_2)
);
CREATE TABLE game_sources (
    run_id TEXT NOT NULL REFERENCES games(run_id),
    source_id TEXT NOT NULL REFERENCES sources(source_id), PRIMARY KEY(run_id, source_id)
);
CREATE INDEX games_family ON games(layout_family_id);
CREATE INDEX games_config_outcome ON games(config_id, outcome);
CREATE INDEX source_artifacts_hash ON source_artifacts(sha256);
CREATE VIEW map_labels AS
    SELECT config_id, ordered_map_id, layout_family_id, COUNT(*) AS games,
        SUM(outcome = 'seat_1_win') AS seat_1_wins,
        SUM(outcome = 'seat_2_win') AS seat_2_wins,
        SUM(outcome = 'draw') AS draws
    FROM games GROUP BY config_id, ordered_map_id, layout_family_id;
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def relative_path(value):
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or not path.parts or ":" in path.parts[0]:
        raise ValueError(f"Unsafe artifact path: {value}")
    return path.as_posix()


def artifact_path(root, relative):
    result = (root / relative_path(relative)).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError("Artifact symlink points outside its source")
    return result


def connect(path, *, create=False):
    path = Path(path).resolve()
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(
        path.as_uri() + ("?mode=rwc" if create else "?mode=ro"), uri=True, timeout=30
    )
    try:
        database.execute("PRAGMA foreign_keys = ON")
        tables = database.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        if not tables and create:
            database.executescript("BEGIN IMMEDIATE;\n" + SCHEMA + "\nCOMMIT;")
        if database.execute("SELECT schema_version FROM dataset_info").fetchall() != [
            (SCHEMA_VERSION,)
        ]:
            raise ValueError("Unsupported dataset schema")
        return database
    except BaseException:
        database.close()
        raise


def put_artifact(database, data, expected=None):
    sha = digest(data)
    if expected is not None and sha != expected:
        raise ValueError("Artifact checksum differs from replay audit")
    if not database.execute("SELECT 1 FROM artifacts WHERE sha256 = ?", (sha,)).fetchone():
        database.execute(
            "INSERT INTO artifacts VALUES (?, 'gzip', ?, ?)",
            (sha, len(data), gzip.compress(data, compresslevel=6, mtime=0)),
        )
    return sha


def read_artifact(database, sha):
    row = database.execute(
        "SELECT codec, raw_bytes, data FROM artifacts WHERE sha256 = ?", (sha,)
    ).fetchone()
    if row is None or row[0] != "gzip":
        raise ValueError("Missing artifact or unsupported codec")
    data = gzip.decompress(row[2])
    if len(data) != row[1] or digest(data) != sha:
        raise ValueError("Stored artifact checksum mismatch")
    return data


def game_values(row):
    return (
        row["run_id"],
        row["config_id"],
        row["ordered_map_id"],
        row["layout_family_id"],
        row["replicate_id"],
        *row["policy_seeds"],
        row["outcome"],
        row["winning_seat"],
        row["first_moving_seat"],
        row["rounds_completed"],
        row["actions"],
        row["initial_state_sha256"],
        row["trace_sha256"],
        row["final_state_digest"],
        json_digest({key: row[key] for key in IDENTITY_FIELDS}),
        json.dumps(row),
    )


def discover(source):
    source = Path(source).resolve()
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "completed":
        raise ValueError(f"Source is not completed: {source}")
    if manifest["schema"] == "polytopia-fairness-run-v1":
        return [source]
    if manifest["schema"] != "polytopia-fairness-campaign-v1":
        raise ValueError("Unsupported source format")
    runs, count = [], 0
    for run in sorted((source / "shards").iterdir()):
        status = json.loads((run / "manifest.json").read_text(encoding="utf-8"))["status"]
        if status == "completed":
            report = json.loads((run / "verification.json").read_text(encoding="utf-8"))
            count += report["games"]
            runs.append(run)
    if count != manifest["verified_games"]:
        raise ValueError("Campaign verified count differs from its completed shards")
    return runs


def import_run(database, run):
    documents = {
        name: (run / name).read_bytes()
        for name in ("manifest.json", "games.jsonl", "verification.json")
    }
    manifest = json.loads(documents["manifest.json"])
    report = json.loads(documents["verification.json"])
    if manifest["status"] != "completed" or report["status"] != "verified":
        raise ValueError("Import requires a completed run and successful replay audit")
    if report["schema"] != "polytopia-dataset-verification-v1":
        raise ValueError("Unsupported replay audit")
    for filename, field in (
        ("manifest.json", "manifest_sha256"),
        ("games.jsonl", "journal_sha256"),
    ):
        if digest(documents[filename]) != report[field]:
            raise ValueError(f"{filename} changed since replay verification")
    config_id = json_digest(manifest["config"])
    if config_id != manifest["config_id"]:
        raise ValueError("Configuration ID mismatch")
    rows = [json.loads(line) for line in documents["games.jsonl"].splitlines()]
    games = [
        row for row in rows if row["status"] == "completed" and not row["reproducibility_replay"]
    ]
    if (
        len(games) != report["games"]
        or len(games) != manifest["requested_maps"] * manifest["replicates_per_map"]
    ):
        raise ValueError("Verified game count mismatch")
    if len({row["run_id"] for row in games}) != len(games):
        raise ValueError("Duplicate game IDs within source")
    source_id = json_digest(
        {"manifest": report["manifest_sha256"], "journal": report["journal_sha256"]}
    )
    database.execute(
        "INSERT OR IGNORE INTO configs VALUES (?, ?)",
        (config_id, json.dumps(manifest["config"], sort_keys=True)),
    )
    # Hash the exact bytes being stored. This also rechecks repeat imports for source corruption.
    inventory = {relative_path(name): sha for name, sha in report["artifact_sha256"].items()}
    for name, data in documents.items():
        inventory[name] = put_artifact(database, data)
    for name, sha in inventory.items():
        if name not in documents:
            put_artifact(database, artifact_path(run, name).read_bytes(), sha)
    database.execute(
        "INSERT OR IGNORE INTO sources VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            source_id,
            config_id,
            str(run),
            datetime.now(UTC).isoformat(),
            inventory["manifest.json"],
            inventory["games.jsonl"],
            inventory["verification.json"],
            len(games),
        ),
    )
    for name, sha in inventory.items():
        previous = database.execute(
            "SELECT sha256 FROM source_artifacts WHERE source_id=? AND path=?", (source_id, name)
        ).fetchone()
        if previous is not None and previous[0] != sha:
            # A new verification timestamp may produce a new receipt for identical data.
            if name == "verification.json":
                continue
            raise ValueError("Existing source artifact conflict")
        database.execute(
            "INSERT OR IGNORE INTO source_artifacts VALUES (?, ?, ?)", (source_id, name, sha)
        )
    added = 0
    for row in games:
        if (
            row["config_id"] != config_id
            or json_digest({key: row[key] for key in JOB_FIELDS}) != row["run_id"]
        ):
            raise ValueError("Game identity/configuration mismatch")
        map_id = row["ordered_map_id"]
        paths = {name: relative_path(f"maps/{map_id}/{name}") for name in MAP_FILES}
        trace = relative_path(row["trace_path"])
        if not set(paths.values()) | {trace} <= inventory.keys():
            raise ValueError("Replay audit does not cover every required game artifact")
        if (
            inventory[trace] != row["trace_sha256"]
            or inventory[paths["initial-state.npz"]] != row["initial_state_sha256"]
        ):
            raise ValueError("Game artifact reference mismatch")
        metadata = json.loads(read_artifact(database, inventory[paths["metadata.json"]]))
        if (metadata["ordered_map_id"], metadata["layout_family_id"], metadata["config_id"]) != (
            map_id,
            row["layout_family_id"],
            config_id,
        ):
            raise ValueError("Map metadata identity mismatch")
        previous = database.execute(
            "SELECT layout_family_id FROM maps WHERE config_id=? AND ordered_map_id=?",
            (config_id, map_id),
        ).fetchone()
        if previous is not None and previous[0] != row["layout_family_id"]:
            raise ValueError("Map family conflict")
        database.execute(
            "INSERT OR IGNORE INTO maps VALUES (?, ?, ?, ?, ?)",
            (
                config_id,
                map_id,
                row["layout_family_id"],
                inventory[paths["layout.npz"]],
                inventory[paths["observable.npz"]],
            ),
        )
        identity = json_digest({key: row[key] for key in IDENTITY_FIELDS})
        existing = database.execute(
            "SELECT identity_sha256 FROM games WHERE run_id=?", (row["run_id"],)
        ).fetchone()
        if existing is not None and existing[0] != identity:
            raise ValueError(f"Conflicting result for existing game {row['run_id']}")
        if existing is None:
            database.execute(
                "INSERT INTO games VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                game_values(row),
            )
            added += 1
        database.execute(
            "INSERT OR IGNORE INTO game_sources VALUES (?, ?)", (row["run_id"], source_id)
        )
    print(f"Imported {run.name}: {added} new, {len(games) - added} already present", flush=True)
    return added


def append(path, sources):
    runs = [run for source in sources for run in discover(source)]
    with closing(connect(path, create=True)) as database:
        try:
            database.execute("BEGIN IMMEDIATE")
            added = sum(import_run(database, run) for run in runs)
            database.commit()
        except BaseException:
            database.rollback()
            raise
        return dict(stats(database), added_games=added)


def stats(database):
    return {
        "schema_version": SCHEMA_VERSION,
        "games": database.execute("SELECT COUNT(*) FROM games").fetchone()[0],
        "maps": database.execute("SELECT COUNT(*) FROM maps").fetchone()[0],
        "layout_families": database.execute(
            "SELECT COUNT(DISTINCT layout_family_id) FROM maps"
        ).fetchone()[0],
        "sources": database.execute("SELECT COUNT(*) FROM sources").fetchone()[0],
        "configurations": database.execute("SELECT COUNT(*) FROM configs").fetchone()[0],
        "outcomes": dict(database.execute("SELECT outcome, COUNT(*) FROM games GROUP BY outcome")),
    }


def check(path):
    with closing(connect(path)) as database:
        if database.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("SQLite integrity check failed")
        if database.execute("PRAGMA foreign_key_check").fetchall():
            raise ValueError("Dataset has broken references")
        count = 0
        for (sha,) in database.execute("SELECT sha256 FROM artifacts"):
            read_artifact(database, sha)
            count += 1
        allowed_maps, linked_games = set(), set()
        for config_id, config_json in database.execute("SELECT * FROM configs"):
            if json_digest(json.loads(config_json)) != config_id:
                raise ValueError("Stored configuration identity mismatch")
        for source in database.execute("SELECT * FROM sources"):
            source_id, config_id, _, _, manifest_sha, journal_sha, report_sha, games = source
            manifest = json.loads(read_artifact(database, manifest_sha))
            report = json.loads(read_artifact(database, report_sha))
            if (report["manifest_sha256"], report["journal_sha256"]) != (manifest_sha, journal_sha):
                raise ValueError("Stored source does not match its replay audit")
            if config_id != json_digest(manifest["config"]):
                raise ValueError("Stored source configuration mismatch")
            inventory = dict(
                database.execute(
                    "SELECT path, sha256 FROM source_artifacts WHERE source_id=?", (source_id,)
                )
            )
            expected = {relative_path(name): sha for name, sha in report["artifact_sha256"].items()}
            expected.update(
                {
                    "manifest.json": manifest_sha,
                    "games.jsonl": journal_sha,
                    "verification.json": report_sha,
                }
            )
            if inventory != expected:
                raise ValueError("Stored source artifact inventory mismatch")
            rows = [json.loads(line) for line in read_artifact(database, journal_sha).splitlines()]
            completed = [
                row
                for row in rows
                if row["status"] == "completed" and not row["reproducibility_replay"]
            ]
            expected_ids = {row["run_id"] for row in completed}
            actual_ids = {
                row[0]
                for row in database.execute(
                    "SELECT run_id FROM game_sources WHERE source_id=?", (source_id,)
                )
            }
            if len(completed) != games or report["games"] != games or actual_ids != expected_ids:
                raise ValueError("Stored source game membership mismatch")
            for row in completed:
                stored = database.execute(
                    "SELECT * FROM games WHERE run_id=?", (row["run_id"],)
                ).fetchone()
                if stored is None or stored[:-1] != game_values(row)[:-1]:
                    raise ValueError("Stored game index differs from its audited record")
                if game_values(json.loads(stored[-1]))[:-1] != stored[:-1]:
                    raise ValueError("Stored game JSON differs from its index")
                prefix = f"maps/{row['ordered_map_id']}/"
                allowed_maps.add(
                    (
                        config_id,
                        row["ordered_map_id"],
                        row["layout_family_id"],
                        inventory[prefix + "layout.npz"],
                        inventory[prefix + "observable.npz"],
                    )
                )
            linked_games.update(actual_ids)
        if len(linked_games) != database.execute("SELECT COUNT(*) FROM games").fetchone()[0]:
            raise ValueError("Game has no audited source")
        for row in database.execute("SELECT * FROM maps"):
            if row not in allowed_maps:
                raise ValueError("Map index differs from its audited source")
        return dict(stats(database), verified_artifacts=count, status="verified")


def load_layout(database, config_id, ordered_map_id):
    """Load predictor inputs without exposing restart RNG or game outcomes."""
    import numpy as np

    row = database.execute(
        "SELECT layout_sha256 FROM maps WHERE config_id=? AND ordered_map_id=?",
        (config_id, ordered_map_id),
    ).fetchone()
    if row is None:
        raise KeyError(ordered_map_id)
    with np.load(io.BytesIO(read_artifact(database, row[0])), allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def export_run(path, source_id, output):
    """Restore an audited run for the existing verifier and GUI, without the original folders."""
    output = Path(output).resolve()
    with closing(connect(path)) as database:
        files = database.execute(
            "SELECT path, sha256 FROM source_artifacts WHERE source_id=? ORDER BY path",
            (source_id,),
        ).fetchall()
        if not files:
            raise ValueError("Unknown source_id; query the sources table")
        output.mkdir(parents=True, exist_ok=False)
        for name, sha in files:
            target = artifact_path(output, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(read_artifact(database, sha))
    return {"source_id": source_id, "output": str(output), "files": len(files)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    commands = parser.add_subparsers(dest="command", required=True)
    importer = commands.add_parser("append", help="Import completed verified runs or campaigns")
    importer.add_argument("sources", type=Path, nargs="+")
    commands.add_parser("stats", help="Show current counts")
    commands.add_parser("sources", help="List source IDs for provenance or replay export")
    commands.add_parser(
        "check", help="Check database references and every stored artifact checksum"
    )
    exporter = commands.add_parser("export-run", help="Restore a source run for replay")
    exporter.add_argument("source_id")
    exporter.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.db.resolve().is_relative_to(ROOT) and args.command == "append":
        ignored = subprocess.run(["git", "check-ignore", "-q", str(args.db.resolve())], cwd=ROOT)
        if ignored.returncode:
            parser.error(
                "Choose a Git-ignored database path, such as data/datasets/fairness.sqlite3"
            )
    if args.command == "append":
        result = append(args.db, args.sources)
    elif args.command == "check":
        result = check(args.db)
    elif args.command == "export-run":
        result = export_run(args.db, args.source_id, args.out)
    elif args.command == "sources":
        with closing(connect(args.db)) as database:
            result = [
                dict(source_id=source_id, origin=origin, games=games)
                for source_id, origin, games in database.execute(
                    "SELECT source_id, origin, games FROM sources "
                    "ORDER BY imported_at_utc, source_id"
                )
            ]
    else:
        with closing(connect(args.db)) as database:
            result = stats(database)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
