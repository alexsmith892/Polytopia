from dataclasses import replace
from pathlib import Path

import pytest

from polytopia_fairness.batch import BatchedSimulator
from polytopia_fairness.config import load_config
from polytopia_fairness.storage import load_state


@pytest.mark.integration
def test_batch_matches_serial_rng_and_freezes_finished_lanes(tmp_path):
    simulator = BatchedSimulator(replace(load_config(), round_cap=2), 4)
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
