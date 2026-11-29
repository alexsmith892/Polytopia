import json
from pathlib import Path

import numpy as np
import pytest

from polytopia_fairness import cli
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
