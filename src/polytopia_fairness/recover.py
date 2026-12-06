"""Resume a batched collection with bounded, disposable inference worker processes."""

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from .cli import _seeds
from .config import ROOT, Config
from .replay import inside
from .simulation import provenance
from .storage import file_digest, json_digest, load_state, write_json


def source_hashes():
    return {
        name: file_digest(ROOT / "src/polytopia_fairness" / name)
        for name in ("simulation.py", "batch.py", "recover.py")
    }


def worker(task_path):
    from .batch import BatchedSimulator

    task = json.loads(task_path.read_text())
    if source_hashes() != task["source_sha256"]:
        raise ValueError("Worker source changed after supervisor validation")
    config = Config(**task["config"])
    config.validate()
    if file_digest(config.checkpoint_path) != config.checkpoint_sha256:
        raise ValueError("Worker checkpoint changed after supervisor validation")
    print(f"Loading {task['backend']} worker for {len(task['jobs'])} games...", flush=True)
    simulator = BatchedSimulator(
        config, task["batch_size"], validated_provenance=task["provenance"]
    )
    print(f"Worker devices: {simulator.devices}", flush=True)
    run = Path(task["run"])
    states = [load_state(inside(run, job["state_path"])) for job in task["jobs"]]
    seeds = [tuple(job["policy_seeds"]) for job in task["jobs"]]
    paths = [inside(run, path) for path in task["traces"]]
    if task["backend"] == "cpu":
        # Serial CPU fallback avoids spending inference on already finished lanes.
        results = []
        for index, (state, pair, path) in enumerate(zip(states, seeds, paths, strict=True), 1):
            print(f"CPU fallback game {index}/{len(states)}", flush=True)
            results.append(simulator.play(state, pair, path))
    else:
        results = simulator.play_many(states, seeds, paths)
    write_json(
        task_path.with_suffix(".result.json"),
        {
            "results": results,
            "devices": simulator.devices,
            "source_sha256": source_hashes(),
        },
    )


def supervised_worker(task_path, backend, timeout_seconds, stale_seconds, *, guard=None):
    """An external deadline also covers waits inside JAX/CUDA that Python cannot interrupt."""
    environment = dict(os.environ, JAX_PLATFORMS=backend, XLA_PYTHON_CLIENT_PREALLOCATE="false")
    log_path = task_path.with_suffix(".log")
    started = time.monotonic()
    with log_path.open("x") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "polytopia_fairness.recover", "--worker", str(task_path)],
            cwd=ROOT,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            while process.poll() is None:
                if guard is not None:
                    guard()
                if time.monotonic() - started > timeout_seconds:
                    raise TimeoutError("Inference worker exceeded its external wall-clock limit")
                if time.time() - log_path.stat().st_mtime > stale_seconds:
                    raise TimeoutError("Inference worker stopped reporting progress")
                time.sleep(1)
            if process.returncode:
                raise RuntimeError(f"Inference worker exited {process.returncode}; see {log_path}")
            return json.loads(task_path.with_suffix(".result.json").read_text())
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def resume(
    run: Path,
    backend="cuda",
    batch_size=32,
    timeout_seconds=300,
    stale_seconds=120,
    stopped_pid=None,
    *,
    validated_provenance=None,
    guard=None,
):
    run = run.resolve()
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] == "completed":
        raise ValueError("This run is already complete")
    if manifest["status"] == "running":
        recorded_pid = manifest.get("execution", {}).get("writer_pid")
        if recorded_pid is not None and stopped_pid is not None and recorded_pid != stopped_pid:
            raise ValueError("--stopped-pid does not match the recorded current writer")
        stopped_pid = recorded_pid if recorded_pid is not None else stopped_pid
        if stopped_pid is None:
            raise ValueError("A running manifest requires --stopped-pid for the previous writer")
        try:
            os.kill(stopped_pid, 0)
        except ProcessLookupError:
            pass
        else:
            raise ValueError("The previous writer process is still alive; stop it before resuming")
    config = Config(**manifest["config"])
    config.validate()
    current = provenance(config) if validated_provenance is None else validated_provenance
    for field in ("upstream_commit", "rules_digest", "engine_revision", "checkpoint_sha256"):
        if current[field] != manifest["provenance"][field]:
            raise ValueError(f"Cannot resume with a different {field}")
    if batch_size < 1 or timeout_seconds < 1 or stale_seconds < 1:
        raise ValueError("Batch size and timeouts must be positive")
    session_id = uuid.uuid4().hex
    session_dir = run / "recovery" / session_id
    session_dir.mkdir(parents=True)
    session = {
        "session_id": session_id,
        "writer_pid": os.getpid(),
        "started_at_utc": datetime.now(UTC).isoformat(),
        "previous_status": manifest["status"],
        "provenance": current,
        "source_sha256": source_hashes(),
        "preferred_backend": backend,
        "batch_size": batch_size,
        "worker_timeout_seconds": timeout_seconds,
        "worker_stale_seconds": stale_seconds,
        "retry_policy": "two fresh preferred-backend attempts, then one serial CPU fallback",
    }
    write_json(session_dir / "session.json", session)
    manifest["execution"].setdefault("recovery_sessions", []).append(session)
    manifest["execution"]["writer_pid"] = os.getpid()
    journal_path = run / "games.jsonl"
    rows = [json.loads(line) for line in journal_path.read_text().splitlines()]
    completed = [row for row in rows if row["status"] == "completed"]
    finished_ids = {row["run_id"] for row in completed}
    if len(finished_ids) != len(completed):
        raise ValueError("Duplicate completed game IDs")
    jobs = []
    map_seeds = set()
    for directory in (run / "maps").iterdir():
        metadata = json.loads((directory / "metadata.json").read_text())
        map_seed = metadata["generator_seed"]
        map_seeds.add(map_seed)
        if metadata["config_id"] != manifest["config_id"]:
            raise ValueError("Saved map configuration mismatch")
        if file_digest(directory / "initial-state.npz") != metadata["initial_state_sha256"]:
            raise ValueError("Saved map checksum mismatch")
        for replicate in range(manifest["replicates_per_map"]):
            job = {
                "config_id": manifest["config_id"],
                "ordered_map_id": metadata["ordered_map_id"],
                "layout_family_id": metadata["layout_family_id"],
                "replicate_id": replicate,
                "policy_seeds": list(_seeds(manifest["base_policy_seed"], map_seed, replicate)),
                "reproducibility_replay": False,
                "initial_state_sha256": metadata["initial_state_sha256"],
            }
            job["run_id"] = json_digest(job)
            jobs.append((map_seed, replicate, job, metadata["state_path"]))
    expected_seeds = set(
        range(manifest["first_map_seed"], manifest["first_map_seed"] + manifest["requested_maps"])
    )
    if map_seeds != expected_seeds:
        raise ValueError("Resume requires the complete planned initial map set")
    allowed_ids = {job["run_id"] for _, _, job, _ in jobs}
    if not finished_ids <= allowed_ids:
        raise ValueError("Completed journal contains an unplanned job")
    for row in completed:
        if file_digest(inside(run, row["trace_path"])) != row["trace_sha256"]:
            raise ValueError("Completed trace checksum mismatch")
    pending = [(job, path) for _, _, job, path in sorted(jobs) if job["run_id"] not in finished_ids]
    manifest.update(status="running", completed_games=len(completed))
    manifest.pop("error", None)
    write_json(manifest_path, manifest)
    try:
        with journal_path.open("a", encoding="utf-8") as journal:

            def record(row):
                journal.write(json.dumps(row, allow_nan=False) + "\n")
                journal.flush()
                rows.append(row)

            # Retain uncommitted partial files from an externally stopped worker.
            known_traces = {row["trace_path"] for row in rows}
            for job, _ in pending:
                for trace in (run / "traces").glob(f"{job['run_id']}-attempt-*.jsonl"):
                    relative = str(trace.relative_to(run))
                    if relative not in known_traces:
                        attempt = int(trace.stem.rsplit("-", 1)[1])
                        record(
                            dict(
                                job,
                                status="failed",
                                outcome=None,
                                winning_seat=None,
                                attempt=attempt,
                                trace_path=relative,
                                error="Interrupted before cohort commit; partial trace retained",
                            )
                        )
                        known_traces.add(relative)
            for offset in range(0, len(pending), batch_size):
                cohort = pending[offset : offset + batch_size]
                manifest["active_jobs"] = [job for job, _ in cohort]
                write_json(manifest_path, manifest)
                for retry in range(3):
                    if guard is not None:
                        guard()
                    selected_backend = backend if retry < 2 else "cpu"
                    attempts = [
                        1
                        + max(
                            (row["attempt"] for row in rows if row["run_id"] == job["run_id"]),
                            default=0,
                        )
                        for job, _ in cohort
                    ]
                    paths = [
                        f"traces/{job['run_id']}-attempt-{attempt}.jsonl"
                        for (job, _), attempt in zip(cohort, attempts, strict=True)
                    ]
                    task_path = (
                        session_dir / f"cohort-{offset // batch_size + 1}-try-{retry + 1}.json"
                    )
                    task = {
                        "run": str(run),
                        "config": config.as_dict(),
                        "provenance": current,
                        "source_sha256": session["source_sha256"],
                        "backend": selected_backend,
                        "batch_size": batch_size,
                        "jobs": [dict(job, state_path=path) for job, path in cohort],
                        "traces": paths,
                    }
                    write_json(task_path, task)
                    print(
                        f"Recovery: {len(completed)}/{len(jobs)} saved; "
                        f"starting {len(cohort)} games on {selected_backend}",
                        flush=True,
                    )
                    started = time.monotonic()
                    try:
                        result = supervised_worker(
                            task_path,
                            selected_backend,
                            max(timeout_seconds, 3600)
                            if selected_backend == "cpu"
                            else timeout_seconds,
                            stale_seconds,
                            **({"guard": guard} if guard is not None else {}),
                        )
                        if len(result["results"]) != len(cohort):
                            raise ValueError("Worker result count mismatch")
                    except Exception as error:
                        for (job, _), attempt, path in zip(cohort, attempts, paths, strict=True):
                            record(
                                dict(
                                    job,
                                    attempt=attempt,
                                    trace_path=path,
                                    status="failed",
                                    winning_seat=None,
                                    outcome=None,
                                    execution_session=session_id,
                                    inference_backend=selected_backend,
                                    error=f"{type(error).__name__}: {error}",
                                )
                            )
                        print(f"Worker failed: {error}", flush=True)
                        if retry == 2:
                            raise
                        continue
                    for (job, _), attempt, path, outcome in zip(
                        cohort, attempts, paths, result["results"], strict=True
                    ):
                        row = dict(
                            job,
                            **outcome,
                            attempt=attempt,
                            trace_path=path,
                            status="completed",
                            execution_session=session_id,
                            inference_backend=selected_backend,
                        )
                        record(row)
                        completed.append(row)
                    manifest.setdefault("cohorts", []).append(
                        {
                            "games": len(cohort),
                            "seconds": time.monotonic() - started,
                            "actions": sum(row["actions"] for row in result["results"]),
                            "execution_session": session_id,
                            "backend": selected_backend,
                        }
                    )
                    manifest["completed_games"] = len(completed)
                    manifest["devices"] = sorted(set(manifest["devices"] + result["devices"]))
                    write_json(manifest_path, manifest)
                    print(f"Saved {len(completed)}/{len(jobs)} games", flush=True)
                    break
        summary = {
            "completed_games": len(completed),
            "distinct_maps": len(map_seeds),
            "failed_attempts": sum(row["status"] == "failed" for row in rows),
            "outcomes": dict(Counter(row["outcome"] for row in completed)),
            "terminal_reasons": dict(Counter(row["terminal_reason"] for row in completed)),
            "cap_rate": sum(row["truncated"] for row in completed) / len(completed),
            "cohort_seconds": sum(cohort["seconds"] for cohort in manifest["cohorts"]),
            "total_seconds": (
                datetime.now(UTC) - datetime.fromisoformat(manifest["started_at_utc"])
            ).total_seconds(),
        }
        summary["games_per_hour_including_setup_and_recovery"] = (
            len(completed) * 3600 / summary["total_seconds"]
        )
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
    parser.add_argument("run", type=Path, nargs="?")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--timeout-seconds", type=float, default=300)
    parser.add_argument("--stale-seconds", type=float, default=120)
    parser.add_argument(
        "--stopped-pid", type=int, help="PID of a confirmed stopped previous writer"
    )
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    elif args.run:
        resume(
            args.run,
            args.backend,
            args.batch_size,
            args.timeout_seconds,
            args.stale_seconds,
            args.stopped_pid,
        )
    else:
        parser.error("Specify a run directory")


if __name__ == "__main__":
    main()
