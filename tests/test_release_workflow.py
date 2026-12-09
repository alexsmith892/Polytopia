"""Regression checks for the shipped scorer and fixed-budget fairness decision."""

from pathlib import Path

import numpy as np

from polytopia_fairness.find import confirmation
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
