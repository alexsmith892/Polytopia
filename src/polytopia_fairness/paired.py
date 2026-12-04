"""Collect Plato mirrors of the verified Hero games in a fairness SQLite export."""

import gzip
import hashlib
import io
import json
import math
import os
import sqlite3
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .config import Config, load_config
from .storage import array_digest, json_digest, observable_arrays

PLATO = "vendor/polytopia-bot/weights/plato/final.npz"
PLATO_SHA256 = "aced9e4ea74527631b63236a0e0697bff37896549d7349083698d672c15e9420"
OUTCOMES = ("seat_1_win", "seat_2_win", "draw")


@dataclass(frozen=True)
class Match:
    hero_run_id: str
    map_id: str
    family: str
    initial_sha256: str
    observable_sha256: str
    seed_1: int
    seed_2: int
    hero_outcome: str

    @property
    def filename(self) -> str:
        return json_digest(self.hero_run_id) + ".json.gz"


def open_dataset(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def load_plan(db) -> tuple[dict, Config, Config, list[Match]]:
    if db.execute("SELECT schema_version FROM dataset_info").fetchall() != [(1,)]:
        raise ValueError("Expected a schema-1 fairness SQLite export")
    baseline = load_config()
    configs = []
    for ident, raw in db.execute("SELECT config_id, config_json FROM configs"):
        config = Config(**json.loads(raw))
        if (
            config.checkpoint_sha256 == baseline.checkpoint_sha256
            and config.upstream_commit == baseline.upstream_commit
        ):
            config.validate()
            if json_digest(config.as_dict()) != ident:
                raise ValueError("Hero configuration checksum mismatch")
            configs.append((ident, config))
    if len(configs) != 1:
        raise ValueError("Expected exactly one frozen Hero configuration")
    hero_id, hero = configs[0]
    plato = replace(hero, checkpoint=PLATO, checkpoint_sha256=PLATO_SHA256)
    matches = [
        Match(*row)
        for row in db.execute(
            """SELECT games.run_id, games.ordered_map_id, games.layout_family_id,
                      games.initial_state_sha256, maps.observable_sha256,
                      games.policy_seed_1, games.policy_seed_2, games.outcome
               FROM games JOIN maps USING (config_id, ordered_map_id, layout_family_id)
               WHERE games.config_id = ? ORDER BY games.ordered_map_id, games.run_id""",
            (hero_id,),
        )
    ]
    if not matches:
        raise ValueError("Hero configuration contains no completed games")
    expected = db.execute("SELECT COUNT(*) FROM games WHERE config_id = ?", (hero_id,)).fetchone()
    if len(matches) != expected[0]:
        raise ValueError("One or more Hero games are missing matching map metadata")
    map_identity = {}
    for match in matches:
        info = (match.family, match.initial_sha256, match.observable_sha256)
        if map_identity.setdefault(match.map_id, info) != info:
            raise ValueError(f"Inconsistent starting artifacts for map {match.map_id}")
        if match.hero_outcome not in OUTCOMES or not all(
            0 <= seed < 2**32 for seed in (match.seed_1, match.seed_2)
        ):
            raise ValueError(f"Invalid Hero record {match.hero_run_id}")
    plan = {
        "schema_version": 1,
        "hero_config_id": hero_id,
        "plato_config_id": json_digest(plato.as_dict()),
        "plato_config": plato.as_dict(),
        "matches": len(matches),
        "maps": len(map_identity),
        "match_sha256": json_digest([asdict(match) for match in matches]),
    }
    return plan, hero, plato, matches


def read_artifact(db, digest: str) -> bytes:
    row = db.execute(
        "SELECT codec, raw_bytes, data FROM artifacts WHERE sha256 = ?", (digest,)
    ).fetchone()
    if row is None or row[0] != "gzip":
        raise ValueError(f"Missing gzip artifact {digest}")
    payload = gzip.decompress(row[2])
    if len(payload) != row[1] or hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"Artifact checksum mismatch: {digest}")
    return payload


def initial_state(db, match: Match) -> dict:
    with np.load(
        io.BytesIO(read_artifact(db, match.initial_sha256)), allow_pickle=False
    ) as archive:
        state = {key: np.ascontiguousarray(archive[key]) for key in archive.files}
    if array_digest(observable_arrays(state)) != match.map_id:
        raise ValueError(f"Wrong initial state for map {match.map_id}")
    return state


def _publish(path: Path, value: dict, *, compressed: bool = False) -> bool:
    """Publish atomically without replacing a result from a concurrent retry."""
    payload = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    temporary = NamedTemporaryFile(dir=path.parent, prefix=".partial-", delete=False)
    temp_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(gzip.compress(payload, mtime=0) if compressed else payload + b"\n")
        if os.name == "nt":
            # Windows rename fails if the destination exists.
            temp_path.rename(path)
        else:
            os.link(temp_path, path)
    except FileExistsError:
        return False
    finally:
        temp_path.unlink(missing_ok=True)
    return True


def result_path(run: Path, match: Match) -> Path:
    return run / "games" / match.filename


def read_result(path: Path, match: Match, plan: dict) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        record = json.load(stream)
    if (
        record["match"] != asdict(match)
        or record["plan_sha256"] != json_digest(plan)
        or record["result"]["outcome"] not in OUTCOMES
        or record["result"]["actions"] != len(record["trace"])
        or record["result"]["trace_sha256"] != json_digest(record["trace"])
    ):
        raise ValueError(f"Invalid or mismatched Plato result {path}")
    return record


def check_run(
    run: Path, plan: dict, platform: str | None = None, shards: int | None = None
) -> dict:
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest["plan"] != plan
        or (platform is not None and manifest["platform"] != platform)
        or (shards is not None and manifest["shards"] != shards)
    ):
        raise ValueError(
            "Run directory belongs to a different source, policy, backend or shard count"
        )
    return manifest


def collect(
    db,
    run: Path,
    *,
    batch_size: int,
    platform: str,
    shards: int,
    shard: int,
    limit: int | None = None,
    timeout: float = 900,
) -> dict:
    from .batch import BatchSimulator

    if min(shards, batch_size) < 1 or not 0 <= shard < shards:
        raise ValueError("Use positive shard and batch counts and a 0-based shard index")
    if limit is not None and limit < 1:
        raise ValueError("Game limit must be positive")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Cohort timeout must be finite and positive")
    plan, _, config, matches = load_plan(db)
    (run / "games").mkdir(parents=True, exist_ok=True)
    _publish(run / "manifest.json", {"plan": plan, "platform": platform, "shards": shards})
    check_run(run, plan, platform, shards)
    pending = []
    for match in matches[shard::shards]:
        path = result_path(run, match)
        if path.is_file():
            read_result(path, match, plan)
        else:
            pending.append(match)
    pending = pending[:limit]
    if not pending:
        return {"shard": shard, "completed": 0, "seconds": 0.0}

    started = time.monotonic()
    simulator = BatchSimulator(config, games=min(batch_size, len(pending)), platform=platform)
    completed = 0
    plan_sha256 = json_digest(plan)
    for offset in range(0, len(pending), batch_size):
        cohort = pending[offset : offset + batch_size]
        initials = [initial_state(db, match) for match in cohort]
        seeds = [(match.seed_1, match.seed_2) for match in cohort]
        for lane, result, trace in simulator.play_cohort(initials, seeds, timeout):
            match = cohort[lane]
            if completed == 0:
                simulator.verify_trace(initials[lane], result, trace)
            record = {
                "match": asdict(match),
                "plan_sha256": plan_sha256,
                "result": result,
                "trace": trace,
                "execution": {"batch_size": simulator.games, "devices": simulator.devices},
                "provenance": simulator.provenance,
            }
            path = result_path(run, match)
            if not _publish(path, record, compressed=True):
                read_result(path, match, plan)
            completed += 1
        print(f"Shard {shard}: {completed}/{len(pending)} games this invocation", flush=True)
    seconds = time.monotonic() - started
    return {
        "shard": shard,
        "completed": completed,
        "seconds": seconds,
        "games_per_minute": 60 * completed / seconds,
    }
