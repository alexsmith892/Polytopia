"""Check replay targets and the CNN's behavior under seat relabeling."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from polytopia_fairness.ml.data import (  # noqa: E402
    EXPANSION_FEATURE_SCHEMA,
    FEATURE_NAMES,
    MapExample,
    seat_swap_transform,
)
from polytopia_fairness.ml.model import PolytopiaFairnessCNN  # noqa: E402
from polytopia_fairness.ml.plato_cnn import replay_income  # noqa: E402
from polytopia_fairness.ml.plato_village import first_capture_classes  # noqa: E402
from polytopia_fairness.ml.train import _batches, _village_log_loss  # noqa: E402


class _RoundEngine:
    def import_(self, initial):
        self.round, self.seat = initial

    def scalars(self):
        return {"turn": [self.round], "current_player": [self.seat]}

    def step(self, *_):
        self.round += self.seat == 2
        self.seat = 3 - self.seat
        return [0]

    def income(self, seat):
        return [self.round * seat]


def test_income_snapshot_after_both_players_move_and_early_end():
    trace = [[seat, round_, 0, 0, 0] for round_ in range(8) for seat in (1, 2)]
    engine = _RoundEngine()
    np.testing.assert_array_equal(replay_income(engine, (0, 1), trace), [-5, -7])
    np.testing.assert_array_equal(replay_income(engine, (0, 1), trace[:10]), [-5, np.nan])
    with pytest.raises(ValueError, match="seat or round diverged"):
        replay_income(engine, (0, 2), trace)


def test_village_target_uses_first_capture_and_round_boundaries():
    trace = [
        [2, 5, 7, 6, 0], [1, 6, 8, 2, 0], [2, 7, 8, 2, 0], [2, 7, 8, 4, 0],
        [1, 10, 8, 9, 0], [1, 14, 8, 6, 0], [2, 15, 8, 8, 0],
    ]
    assert first_capture_classes(trace, dict.fromkeys((2, 4, 6, 8))) == [0, 3, 2, 4]


@pytest.mark.parametrize("classes,order", [(3, [1, 0, 2]), (5, [1, 0, 3, 2, 4])])
def test_village_head_equivariance_and_masked_gradient(classes, order):
    model = PolytopiaFairnessCNN(
        2, 1, conv_channels=(4,), kernel_sizes=(3,), dilations=(1,),
        seat_swap=((1, 0), (1, 1)), village_classes=classes, average_orientations=True,
    ).eval()
    board = torch.randn(1, 2, 5, 5)
    players = torch.randn(1, 2, 1)
    ratings = torch.zeros(1, 2)
    mover = torch.ones(1, 1)
    outcome, villages = model(board, players, ratings, mover, return_villages=True)
    other_outcome, other_villages = model(
        board.flip((1,)).rot90(1, (-2, -1)), players.flip((1,)), ratings, -mover,
        return_villages=True,
    )
    torch.testing.assert_close(outcome[:, [1, 0, 2]], other_outcome)
    torch.testing.assert_close(villages[:, order].rot90(1, (-2, -1)), other_villages)
    counts = torch.zeros_like(villages, dtype=torch.int32)
    counts[:, 0, 0, 1] = 3
    loss, labeled = _village_log_loss(villages, counts)
    assert labeled.item() == 1
    torch.testing.assert_close(loss, -villages.log_softmax(1)[0, 0, 0, 1])
    loss.backward()
    assert model.map_encoder[0].weight.grad.abs().sum() > 0
    example = MapExample("layout", board[0].numpy(), players[0].numpy(), 1., (1, 2, 3),
                         village_counts=counts[0].numpy())
    *_, capture_views = next(iter(_batches([example], 8, augment=True, include_villages=True)))
    torch.testing.assert_close(capture_views[2], counts[0].rot90(1, (-2, -1)))


@pytest.mark.parametrize("pooling", ["grid", "capital", "travel-time"])
def test_outcome_and_income_heads_preserve_seat_symmetry(pooling):
    channels, players = FEATURE_NAMES[EXPANSION_FEATURE_SCHEMA]
    order, signs = seat_swap_transform(EXPANSION_FEATURE_SCHEMA)
    assert order[channels.index("tiles.capital=1")] == channels.index("tiles.capital=2")
    assert signs[channels.index("expansion_advantage")] == -1
    options = {}
    if pooling == "capital":
        options["capital_channels"] = tuple(channels.index(name) for name in (
            "tiles.capital=1", "tiles.capital=2",
        ))
    elif pooling == "travel-time":
        options["travel_channels"] = tuple(channels.index(name) for name in (
            "capital_1_turns", "capital_2_turns", "tiles.structure=1", "contested_village",
        ))
    model = PolytopiaFairnessCNN(
        len(channels), len(players), conv_channels=(4,), kernel_sizes=(3,), dilations=(1,),
        income_head=True, seat_swap=(order, signs), factorized_outcomes=True,
        average_orientations=True, **options,
    ).eval()
    board = torch.randn(2, len(channels), 5, 5)
    features = torch.randn(2, 2, len(players))
    ratings = torch.tensor([[800.0, 1000.0], [1200.0, 750.0]])
    mover = torch.tensor([[1.0], [-1.0]])
    logits, gaps = model(board, features, ratings, mover, return_income=True)
    swapped = board[:, order] * torch.tensor(signs).view(1, -1, 1, 1)
    other_logits, other_gaps = model(
        swapped, features.flip((1,)), ratings.flip((1,)), -mover, return_income=True
    )
    torch.testing.assert_close(logits[:, [1, 0, 2]], other_logits)
    torch.testing.assert_close(-gaps, other_gaps)
    gaps.square().mean().backward()
    assert model.map_encoder[0].weight.grad.abs().sum() > 0


def test_travel_pooling_groups_tiles_and_keeps_village_counts():
    model = PolytopiaFairnessCNN(4, travel_channels=(0, 1, 2, 3))
    board = torch.zeros(2, 4, 9)
    board[:, :2] = -1
    board[0, 0, :5] = torch.tensor([0, 2, 3, 5, 6]) / 2
    board[0, 1, [3, 8]] = torch.tensor([1, 4]) / 2
    board[0, 2, [1, 2, 3, 8]] = 1
    board[0, 3, [2, 3]] = 1
    tiles = torch.arange(9, dtype=torch.float32).expand(2, 1, 9)
    summary = model._travel_summary(board.reshape(2, 4, 3, 3), tiles)
    expected = torch.tensor([
        [4, 0.5, 3, 2.5, 8, 2.5, 0.1, 0.1, 0.2, 0.1, 0.2],
        [4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ])
    torch.testing.assert_close(summary, expected)
