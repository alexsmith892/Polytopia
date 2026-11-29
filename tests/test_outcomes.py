import numpy as np
import pytest

from polytopia_fairness.simulation import adjudicate


def terminal(*, terminated=False, truncated=False, turn=0, killed=(0, 0), resigned=(0, 0)):
    return {
        "terminated": np.array([terminated]),
        "truncated": np.array([truncated]),
        "turn": np.array([turn]),
        "players.killed_turn": np.array([killed]),
        "players.resigned_turn": np.array([resigned]),
    }


def test_round_cap_is_a_draw_regardless_of_score():
    state = terminal(truncated=True, turn=100)
    state["players.score"] = np.array([[9000, 100]])
    assert adjudicate(state, 100) == {
        "winning_seat": None,
        "outcome": "draw",
        "terminal_reason": "round_cap",
    }


@pytest.mark.parametrize(("killed", "winner"), [((0, 15), 1), ((15, 0), 2)])
def test_native_winner_uses_physical_seat(killed, winner):
    result = adjudicate(terminal(terminated=True, killed=killed), 100)
    assert result["winning_seat"] == winner
    assert result["terminal_reason"] == "elimination"


def test_resignation_is_explicit():
    result = adjudicate(terminal(terminated=True, resigned=(10, 0)), 100)
    assert result["winning_seat"] == 2
    assert result["terminal_reason"] == "resignation"


@pytest.mark.parametrize(
    "state",
    [
        terminal(),
        terminal(truncated=True, turn=99),
        terminal(terminated=True),
        terminal(terminated=True, truncated=True, turn=100),
    ],
)
def test_unfinished_or_unknown_endpoint_never_becomes_a_loss(state):
    with pytest.raises(ValueError):
        adjudicate(state, 100)
