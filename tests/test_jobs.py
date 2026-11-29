import json
from pathlib import Path

import numpy as np
import pytest

from polytopia_fairness import cli
from polytopia_fairness import collect as collection
from polytopia_fairness.config import load_config


class FailingSimulator:
    def __init__(self, config):
        self.provenance = {}
        self.devices = ["test"]
        self.config_id = "test-config"

    def generate(self, seed, directory):
        destination = directory / "test-map"
        destination.mkdir()
        path = destination / "initial-state.npz"
        np.savez(path, placeholder=np.array([0]))
        return {
            "state_path": str(path),
            "ordered_map_id": "test-map",
            "layout_family_id": "test-family",
            "initial_state_sha256": "test-state",
        }

    def play(self, initial, seeds, trace):
        Path(trace).write_text("partial trace\n")
        raise TimeoutError("test wall-clock timeout")


def test_failed_jobs_retry_once_without_inventing_a_game_result(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "Simulator", FailingSimulator)
    output = tmp_path / "failed-run"
    with pytest.raises(RuntimeError, match="failed twice"):
        cli.run(load_config(), output, 1, 1, 123, 10000)
    rows = [json.loads(line) for line in (output / "games.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    assert rows[0]["run_id"] == rows[1]["run_id"]
    assert rows[0]["policy_seeds"] == rows[1]["policy_seeds"]
    assert [row["attempt"] for row in rows] == [1, 2]
    assert all(row["status"] == "failed" and row["outcome"] is None for row in rows)
    assert all((output / row["trace_path"]).exists() for row in rows)
    assert json.loads((output / "manifest.json").read_text())["status"] == "failed"
    # The evidence must survive an accidental rerun to the same destination.
    with pytest.raises(FileExistsError):
        cli.run(load_config(), output, 1, 1, 123, 10000)
    assert len((output / "games.jsonl").read_text().splitlines()) == 2


class FailingBatchSimulator(FailingSimulator):
    def __init__(self, config, batch_size):
        super().__init__(config)

    def play_many(self, states, seeds, paths):
        for path in paths:
            path.write_text("partial trace\n")
        raise TimeoutError("test cohort timeout")


def test_failed_cohort_is_missing_and_retries_with_identical_seeds(tmp_path, monkeypatch):
    monkeypatch.setattr(collection, "BatchedSimulator", FailingBatchSimulator)
    output = tmp_path / "failed-cohort"
    with pytest.raises(TimeoutError, match="cohort timeout"):
        collection.collect(load_config(), output, 1, 3, 123, 10000, 4)
    rows = [json.loads(line) for line in (output / "games.jsonl").read_text().splitlines()]
    assert len(rows) == 6
    assert all(row["status"] == "failed" and row["outcome"] is None for row in rows)
    for first, retry in zip(rows[:3], rows[3:], strict=True):
        assert first["run_id"] == retry["run_id"]
        assert first["policy_seeds"] == retry["policy_seeds"]
        assert first["attempt"] == 1 and retry["attempt"] == 2
        assert first["trace_path"] != retry["trace_path"]
    assert json.loads((output / "manifest.json").read_text())["status"] == "failed"


def test_prepare_only_saves_maps_without_playing(tmp_path, monkeypatch):
    monkeypatch.setattr(collection, "BatchedSimulator", FailingBatchSimulator)
    output = tmp_path / "prepared"
    result = collection.collect(load_config(), output, 1, 3, 123, 10000, 4, prepare_only=True)
    assert result["status"] == "prepared" and result["completed_games"] == 0
    assert (output / "games.jsonl").read_text() == ""
    assert (output / "maps/test-map/initial-state.npz").exists()
    assert not list((output / "traces").iterdir())
