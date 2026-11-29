from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from polytopia_fairness.config import load_config
from polytopia_fairness.simulation import Simulator
from polytopia_fairness.storage import array_digest, load_state, observable_arrays


@pytest.mark.integration
def test_real_engine_roundtrip_fog_sampling_replay_and_cap(tmp_path):
    simulator = Simulator(replace(load_config(), round_cap=2))
    metadata = simulator.generate(10000, tmp_path / "maps")
    initial = load_state(Path(metadata["state_path"]))
    assert array_digest(observable_arrays(initial)) == metadata["ordered_map_id"]
    assert metadata["first_moving_seat"] == 1
    assert initial["fog"][0]
    # Both players have hidden tiles; omniscient snapshots never go to the actor.
    assert not initial["tiles.explored"][0, 0].all()
    assert not initial["tiles.explored"][0, 1].all()
    first = simulator.play(initial, (123, 456), tmp_path / "first.jsonl")
    replay = simulator.play(initial, (123, 456), tmp_path / "replay.jsonl")
    fresh = simulator.play(initial, (789, 1011), tmp_path / "fresh.jsonl")
    assert first["trace_sha256"] == replay["trace_sha256"]
    assert first["final_state_digest"] == replay["final_state_digest"]
    assert first["trace_sha256"] != fresh["trace_sha256"]
    assert first["rounds_completed"] == 2
    assert first["terminal_reason"] == "round_cap"
    assert first["outcome"] == "draw"
    assert first["winning_seat"] is None
    np.testing.assert_array_equal(first["raw_rewards"], [0, 0])
