from dataclasses import replace
from pathlib import Path

import pytest

from polytopia_fairness.batch import BatchedSimulator
from polytopia_fairness.collect import collect
from polytopia_fairness.config import load_config
from polytopia_fairness.storage import load_state
from polytopia_fairness.verify import verify


@pytest.fixture(scope="module")
def simulator():
    return BatchedSimulator(replace(load_config(), round_cap=2), 4)


@pytest.mark.integration
def test_batch_matches_serial_rng_and_freezes_finished_lanes(tmp_path, simulator):
    states = []
    for seed in (10000, 10001, 10002):
        metadata = simulator.generate(seed, tmp_path / "maps")
        states.append(load_state(Path(metadata["state_path"])))
    seeds = [(123, 456), (789, 1011), (1213, 1415)]
    paths = [tmp_path / f"batch-{i}.jsonl" for i in range(3)]
    results = simulator.play_many(states, seeds, paths)
    for i, result in enumerate(results):
        serial = simulator.play(states[i], seeds[i], tmp_path / f"serial-{i}.jsonl")
        assert result["trace_sha256"] == serial["trace_sha256"]
        assert result["final_state_digest"] == serial["final_state_digest"]
        assert result["outcome"] == "draw"
        assert result["rounds_completed"] == 2
        assert result["actions"] == serial["actions"]
    # All lanes end at round 2 but have different action counts. Earlier finishers
    # must preserve their final states as the remaining lanes continue stepping.
    assert len({result["actions"] for result in results}) > 1
    assert len(list(tmp_path.glob("batch-*.jsonl"))) == 3  # padded lane is not saved
    replay = simulator.play_many(states, seeds, [tmp_path / f"again-{i}.jsonl" for i in range(3)])
    assert [r["trace_sha256"] for r in results] == [r["trace_sha256"] for r in replay]
    assert [r["final_state_digest"] for r in results] == [r["final_state_digest"] for r in replay]


@pytest.mark.integration
def test_collection_audit_replays_all_games_and_rejects_tampering(tmp_path, simulator, monkeypatch):
    import json

    from polytopia_fairness import collect as collection
    from polytopia_fairness import verify as verification

    # Reuse the real engine/policy and its already checked provenance to avoid
    # scanning the entire vendored checkout again inside the same test process.
    monkeypatch.setattr(collection, "BatchedSimulator", lambda config, size: simulator)
    monkeypatch.setattr(verification, "provenance", lambda config: simulator.provenance)
    output = tmp_path / "dataset"
    manifest = collect(simulator.config, output, 2, 3, 123, 10003, 4)
    assert manifest["status"] == "completed"
    report = verify(output, expected_games=6)
    assert report["games"] == 6 and report["maps"] == 2
    assert report["outcomes"] == {"draw": 6}
    assert report["failed_attempts"] == 0
    rows = [json.loads(line) for line in (output / "games.jsonl").read_text().splitlines()]
    assert report["actions_replayed"] == sum(row["actions"] for row in rows)
    with pytest.raises(ValueError, match="Expected 300"):
        verify(output, expected_games=300)
    path = output / rows[0]["trace_path"]
    path.write_text(path.read_text() + "{}\n")
    with pytest.raises(ValueError, match="Trace checksum"):
        verify(output, expected_games=6)


@pytest.mark.integration
def test_resume_preserves_completed_games_and_retries_uncommitted_traces(
    tmp_path, simulator, monkeypatch
):
    import json

    from polytopia_fairness import collect as collection
    from polytopia_fairness import recover
    from polytopia_fairness import verify as verification
    from polytopia_fairness.storage import write_json

    monkeypatch.setattr(collection, "BatchedSimulator", lambda config, size: simulator)
    monkeypatch.setattr(recover, "provenance", lambda config: simulator.provenance)
    monkeypatch.setattr(verification, "provenance", lambda config: simulator.provenance)
    output = tmp_path / "recoverable"
    manifest = collect(simulator.config, output, 2, 3, 123, 10005, 4)
    lines = (output / "games.jsonl").read_text().splitlines(keepends=True)
    # Simulate a stopped process: first cohort committed; last two traces not committed.
    (output / "games.jsonl").write_text("".join(lines[:4]))
    manifest["status"] = "interrupted"
    write_json(output / "manifest.json", manifest)
    result = recover.resume(output, backend="cpu", batch_size=4, timeout_seconds=120)
    assert result["status"] == "completed"
    assert result["summary"]["completed_games"] == 6
    assert result["summary"]["failed_attempts"] == 2
    after = (output / "games.jsonl").read_text().splitlines(keepends=True)
    assert after[:4] == lines[:4]
    rows = [json.loads(line) for line in after]
    assert [row["attempt"] for row in rows[-2:]] == [2, 2]
    assert all(row["outcome"] is None for row in rows[4:6])
    assert verify(output, expected_games=6)["games"] == 6
