"""Regression checks for the shipped scorer and fixed-budget fairness decision."""

import json
from pathlib import Path

import numpy as np
import pytest

from polytopia_fairness.find import confirmation, find_maps
from polytopia_fairness.ml.predict import FairnessPredictor


def test_bundled_models_score_the_example_without_the_engine():
    board = Path(__file__).resolve().parents[1] / "examples/bardur-lakes"
    result = FairnessPredictor().score(board)
    assert list(result["predictions"]) == ["cnn", "logistic", "blend"]
    for model in result["predictions"].values():
        np.testing.assert_allclose(sum(model.values()), 1.0, atol=1e-6)
    np.testing.assert_allclose(
        list(result["predictions"]["blend"].values()),
        [0.4625451, 0.4456392, 0.0918157],
        atol=2e-6,
    )


def test_confirmation_distinguishes_uncertainty_and_stalemates():
    assert confirmation({}, 0.25)["status"] == "candidate"
    assert confirmation({"seat_1_win": 15, "seat_2_win": 15}, 0.25)["status"] == "needs_more_games"
    assert confirmation({"seat_1_win": 50, "seat_2_win": 50}, 0.25)["status"] == "confirmed"
    assert confirmation({"seat_1_win": 30}, 0.25)["status"] == "outside_fairness_rule"
    draws = confirmation({"draw": 30}, 0.25)
    assert draws["status"] == "outside_fairness_rule"
    assert draws["decisive_player_1_interval_95"] is None


@pytest.mark.integration
def test_generated_board_has_a_replay_verified_receipt(tmp_path):
    pytest.importorskip("polytopia_engine_rs")
    pytest.importorskip("polytopia_bot")
    out = tmp_path / "search"
    result = find_maps(out, maps=3, shortlist=1, games=2, start_map_seed=2000258, batch_size=2)
    (row,) = result["candidates"]
    assert row["simulation"]["games"] == result["replay_verified_games"] == 2
    assert row["simulation"]["status"] in {"needs_more_games", "outside_fairness_rule"}
    assert (out / row["board"] / "initial-state.npz").is_file()
    assert (out / row["board"] / "board.svg").is_file()
    verification = json.loads((out / "verification.json").read_text(encoding="utf-8"))
    assert verification["games"] == 2
    assert verification["actions_replayed"] > 0
