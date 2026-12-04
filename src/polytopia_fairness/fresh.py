"""Generate an independent Plato self-play dataset from seeded Lakes maps."""

import gzip
import json
import os
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .config import Config
from .paired import OUTCOMES, PLATO, PLATO_SHA256, _publish
from .simulation import Simulator
from .storage import (
    array_digest,
    file_digest,
    json_digest,
    load_state,
    observable_arrays,
    write_json,
)


def prepare(
    config: Config, run: Path, maps: int, replicates: int, seed: int, start_seed: int, shards: int
) -> dict:
    if min(maps, replicates, shards) < 1 or seed < 0 or not 0 <= start_seed < 2**31:
        raise ValueError("Use positive map, replicate and shard counts and valid nonnegative seeds")
    config = replace(config, checkpoint=PLATO, checkpoint_sha256=PLATO_SHA256)
    config.validate()
    run = run.resolve()
    (run / "maps").mkdir(parents=True, exist_ok=False)
    (run / "games").mkdir()
    simulator = Simulator(config)
    entries = []
    families = set()
    map_seed = start_seed
    while len(entries) < maps:
        if map_seed >= 2**31:
            raise ValueError("Map seeds exhausted")
        with TemporaryDirectory(dir=run / "maps", prefix=".candidate-") as work:
            metadata = simulator.generate(map_seed, Path(work))
            family = metadata["layout_family_id"]
            map_seed += 1
            if family in families:
                continue
            families.add(family)
            map_id = metadata["ordered_map_id"]
            destination = run / "maps" / map_id
            metadata["state_path"] = str(destination / "initial-state.npz")
            write_json(Path(work) / map_id / "metadata.json", metadata)
            (Path(work) / map_id).rename(destination)
            entries.append(
                {
                    key: metadata[key]
                    for key in (
                        "ordered_map_id",
                        "layout_family_id",
                        "generator_seed",
                        "initial_state_sha256",
                        "observable_sha256",
                    )
                }
            )
    plan = {
        "schema_version": 1,
        "config": asdict(config),
        "config_id": simulator.config_id,
        "seed": seed,
        "shards": shards,
        "replicates": replicates,
        "maps": entries,
        "provenance": simulator.provenance,
    }
    write_json(run / "plan.json", plan)
    return {
        "maps": len(entries),
        "games": len(entries) * replicates,
        "shards": shards,
        "plan_sha256": json_digest(plan),
    }


def _load_plan(run: Path) -> dict:
    plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
    if (
        plan["schema_version"] != 1
        or plan["config"]["checkpoint"] != PLATO
        or plan["config"]["checkpoint_sha256"] != PLATO_SHA256
        or plan["config_id"] != json_digest(plan["config"])
    ):
        raise ValueError("Invalid or mismatched Plato generation plan")
    return plan


def _result_path(run: Path, map_id: str, replicate: int) -> Path:
    return run / "games" / map_id / f"{replicate:04d}.json.gz"


def _read_result(path: Path, plan_sha: str, map_id: str, replicate: int) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        row = json.load(stream)
    if (
        (row["plan_sha256"], row["ordered_map_id"], row["replicate_id"])
        != (plan_sha, map_id, replicate)
        or row["outcome"] not in OUTCOMES
        or row["actions"] != len(row["trace"])
        or row["trace_sha256"] != json_digest(row["trace"])
    ):
        raise ValueError(f"Invalid game record {path}")
    return row


def _state(run: Path, entry: dict) -> dict:
    map_id = entry["ordered_map_id"]
    directory = run / "maps" / map_id
    state_path = directory / "initial-state.npz"
    if file_digest(state_path) != entry["initial_state_sha256"]:
        raise ValueError(f"Starting snapshot hash mismatch: {map_id}")
    state = load_state(state_path)
    if array_digest(observable_arrays(state)) != map_id:
        raise ValueError(f"Starting map identity mismatch: {map_id}")
    return state


def collect(
    run: Path, shard: int, *, platform: str, batch_size: int, max_maps: int | None = None
) -> dict:
    from .batch import BatchSimulator

    plan = _load_plan(run)
    config = Config(**plan["config"])
    config.validate()
    if not 0 <= shard < plan["shards"] or batch_size < 1 or (max_maps is not None and max_maps < 1):
        raise ValueError("Invalid shard index, batch size or map limit")
    plan_sha = json_digest(plan)
    entries = plan["maps"][shard :: plan["shards"]]
    start = time.monotonic()
    simulator = None
    completed = processed = 0
    for entry in entries:
        map_id = entry["ordered_map_id"]
        pending = []
        for replicate in range(plan["replicates"]):
            path = _result_path(run, map_id, replicate)
            if path.is_file():
                _read_result(path, plan_sha, map_id, replicate)
            else:
                pending.append(replicate)
        if not pending:
            continue
        if max_maps is not None and processed >= max_maps:
            break
        initial = _state(run, entry)
        if simulator is None:
            simulator = BatchSimulator(
                config, games=min(batch_size, plan["replicates"]), platform=platform
            )
        (run / "games" / map_id).mkdir(exist_ok=True)
        for offset in range(0, len(pending), batch_size):
            cohort = pending[offset : offset + batch_size]
            seeds = [
                tuple(
                    int(value)
                    for value in np.random.SeedSequence(
                        [plan["seed"], entry["generator_seed"], replicate]
                    ).generate_state(2)
                )
                for replicate in cohort
            ]
            for lane, result, trace in simulator.play_cohort([initial] * len(cohort), seeds, 1800):
                if completed == 0:
                    simulator.verify_trace(initial, result, trace)
                replicate = cohort[lane]
                row = {
                    **entry,
                    **result,
                    "plan_sha256": plan_sha,
                    "replicate_id": replicate,
                    "policy_seeds": list(seeds[lane]),
                    "trace": trace,
                    "execution": {"backend": platform, "devices": simulator.devices},
                    "provenance": simulator.provenance,
                }
                path = _result_path(run, map_id, replicate)
                if not _publish(path, row, compressed=True):
                    _read_result(path, plan_sha, map_id, replicate)
                completed += 1
        processed += 1
        print(f"Shard {shard}: finished map {map_id[:12]} ({completed} new games)", flush=True)
    return {"shard": shard, "new_games": completed, "seconds": time.monotonic() - start}


def status(run: Path, *, verify: bool = False, index: Path | None = None) -> dict:
    plan = _load_plan(run)
    plan_sha = json_digest(plan)
    counts = Counter()
    finished = 0
    missing = set()
    rows = []
    for number, entry in enumerate(plan["maps"]):
        map_id = entry["ordered_map_id"]
        if verify or index:
            _state(run, entry)
            if file_digest(run / "maps" / map_id / "observable.npz") != entry["observable_sha256"]:
                raise ValueError(f"Observable snapshot hash mismatch: {map_id}")
        for replicate in range(plan["replicates"]):
            path = _result_path(run, map_id, replicate)
            if not path.is_file():
                missing.add(number % plan["shards"])
                continue
            finished += 1
            if verify or index:
                row = _read_result(path, plan_sha, map_id, replicate)
                counts[row["outcome"]] += 1
                if index:
                    rows.append(
                        {
                            key: value
                            for key, value in row.items()
                            if key not in {"trace", "provenance"}
                        }
                    )
    if index:
        if missing:
            raise ValueError("The dataset is incomplete; wait until all shards finish to index it")
        temporary = index.with_suffix(".tmp")
        with temporary.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        os.replace(temporary, index)
    return {
        "maps": len(plan["maps"]),
        "completed_games": finished,
        "expected_games": len(plan["maps"]) * plan["replicates"],
        "incomplete_shards": sorted(missing),
        "verified_outcomes": dict(counts),
    }
