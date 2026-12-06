"""Synchronized, same-observation policy benchmarks; not a games/hour estimate."""

import argparse
import json
import os
import signal
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from polytopia_fairness.batch import BatchedSimulator
from polytopia_fairness.config import load_config
from polytopia_fairness.storage import file_digest, load_state, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--source", type=Path, default=Path("runs/pilot-001"))
    parser.add_argument("--pause-pid", type=int, help="Temporarily pause an existing local pilot")
    parser.add_argument(
        "--wait-pid", type=int, help="Wait for this local process to exit before timing"
    )
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    rows = [json.loads(line) for line in (args.source / "games.jsonl").read_text().splitlines()]
    row = next(row for row in rows if row["status"] == "completed" and row["actions"] > 1000)
    initial = load_state(args.source / "maps" / row["ordered_map_id"] / "initial-state.npz")
    trace = [
        json.loads(line) for line in (args.source / row["trace_path"]).read_text().splitlines()
    ]
    simulator = BatchedSimulator(load_config(), max(args.sizes))
    simulator.engine.import_(initial)
    snapshots = []
    # Freeze three actual positions: opening, middle, and late in the same game.
    for step, entry in enumerate(trace):
        if step in (0, len(trace) // 2, len(trace) - 2):
            snapshots.append(simulator.engine.export())
        status = simulator.engine.step(*[np.array([field], np.int32) for field in entry["choice"]])
        if status[0]:
            raise RuntimeError("Saved source trace failed to replay")

    report = {
        "schema": "polytopia-device-benchmark-v1",
        "started_at_utc": datetime.now(UTC).isoformat(),
        "devices": [str(device) for device in jax.devices()],
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "provenance": simulator.provenance,
        "source_trace_sha256": row["trace_sha256"],
        "benchmark_source_sha256": file_digest(Path(__file__)),
        "note": "Fixed recorded positions, host inputs/actions, synchronized each call; excludes "
        "JIT compilation. These are policy-call rates, not completed-game rates.",
        "results": [],
    }
    paused = False
    if args.wait_pid:
        print(f"Waiting for process {args.wait_pid} before isolated timing...", flush=True)
        while True:
            try:
                os.kill(args.wait_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(1)
    if args.pause_pid:
        try:
            os.kill(args.pause_pid, signal.SIGSTOP)
            paused = True
        except ProcessLookupError:
            pass  # The previous pilot already completed.
    try:
        measured_at = time.monotonic()
        benchmark(args, simulator, snapshots, report)
        report["timing_seconds_including_compilation"] = time.monotonic() - measured_at
        report["completed_at_utc"] = datetime.now(UTC).isoformat()
        write_json(args.out, report)
    finally:
        if paused:
            try:
                os.kill(args.pause_pid, signal.SIGCONT)
            except ProcessLookupError:
                pass


def benchmark(args, simulator, snapshots, report):
    from polytopia_bot.gpu import ENGINE_REVISION
    from polytopia_bot.ruleset import rules_json
    from polytopia_engine_rs import GameBatch

    for size in args.sizes:
        batch = GameBatch(14, size, rules_json(), ENGINE_REVISION, 100, True, 100000, 2, False)
        for position, state in enumerate(snapshots):
            batch.import_({name: np.repeat(value, size, axis=0) for name, value in state.items()})
            views, masks, scalars = batch.observe(), batch.legal_masks(), batch.scalars()
            keys = jnp.stack([jnp.stack([jax.random.key(123), jax.random.key(456)])] * size)

            def inference(views=views, masks=masks, keys=keys, scalars=scalars):
                choice, next_keys = simulator.choose(
                    simulator.params, views, masks, keys, scalars["current_player"]
                )
                # Force completion and return the actions to host, as the Rust engine requires.
                return tuple(np.asarray(field) for field in choice), next_keys

            started = time.monotonic()
            choice, _ = inference()
            compile_seconds = time.monotonic() - started
            for _ in range(10):
                inference()
            samples = []
            for _ in range(5):
                started = time.monotonic()
                for _ in range(args.iterations):
                    inference()
                samples.append((time.monotonic() - started) / args.iterations)
            result = {
                "batch_size": size,
                "position": position,
                "initial_call_seconds": compile_seconds,
                "median_call_seconds": statistics.median(samples),
                "sample_call_seconds": samples,
                "actions_per_second": size / statistics.median(samples),
                "sample_choices": [field.tolist() for field in choice],
            }
            report["results"].append(result)
            print(json.dumps(result), flush=True)
            write_json(args.out, report)


if __name__ == "__main__":
    main()
