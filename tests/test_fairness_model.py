"""Model tests independent of the simulator and its checkpoint."""

import math

import pytest

torch = pytest.importorskip("torch")

from polytopia_fairness.ml import (  # noqa: E402
    OUTCOMES,
    PLAYER_FEATURES,
    TECHNOLOGIES,
    PolytopiaFairnessCNN,
    signed_imbalance,
)


@pytest.fixture
def inputs():
    torch.manual_seed(7)
    return torch.rand(2, 8, 14, 14), torch.rand(2, 2, 15), torch.tensor([[1], [-1]])


def test_schema():
    assert len(TECHNOLOGIES) == 11
    assert len(PLAYER_FEATURES) == 15
    assert OUTCOMES == ("seat_1_win", "seat_2_win", "draw")


def test_default_and_elo(inputs):
    board, players, mover = inputs
    model = PolytopiaFairnessCNN(8).eval()
    assert model.receptive_field == 15
    equal = torch.zeros(2, 2)
    elo = torch.tensor([[1800, 1400], [1400, 1800]])
    base = model(board, players, equal, mover)
    logits = model(board, players, elo, mover)
    assert logits.shape == (2, 3)
    expected = torch.tensor([math.log(10), -math.log(10)])
    torch.testing.assert_close(logits[:, 0] - logits[:, 1] - base[:, 0] + base[:, 1], expected)
    torch.testing.assert_close(logits[:, 2], base[:, 2])
    torch.testing.assert_close(model(board, players, elo + 500, mover), logits)
    fair = model.predict_fairness(board, players, mover)
    torch.testing.assert_close(fair, base.softmax(1))
    torch.testing.assert_close(fair.sum(1), torch.ones(2))
    assert not fair.requires_grad
    assert torch.all(signed_imbalance(fair).abs() <= 1)


@pytest.mark.parametrize(
    ("kernels", "dilations", "rf"),
    [((3, 3, 3, 3), (1, 1, 1, 1), 9), ((5, 5, 5, 5), (1, 1, 1, 1), 17)],
)
def test_alternative_kernels_and_map_sizes(kernels, dilations, rf):
    model = PolytopiaFairnessCNN(8, kernel_sizes=kernels, dilations=dilations).eval()
    assert model.receptive_field == rf
    for height, width in ((11, 11), (16, 18)):
        board = torch.randn(1, 8, height, width)
        players = torch.zeros(1, 2, 15)
        mover = torch.ones(1, 1)
        assert model.predict_fairness(board, players, mover).shape == (1, 3)


def test_training_step(inputs):
    board, players, mover = inputs
    model = PolytopiaFairnessCNN(8, conv_channels=(8, 16), kernel_sizes=(3, 5), dilations=(1, 1))
    optimizer = torch.optim.AdamW(model.parameters())
    optimizer.zero_grad()
    logits = model(board, players, torch.zeros(2, 2), mover)
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 2]))
    loss.backward()
    assert torch.isfinite(loss)
    for encoder in (model.map_encoder, model.player_encoder, model.prediction_head):
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all() for p in encoder.parameters()
        )
    before = model.prediction_head[-1].weight.detach().clone()
    optimizer.step()
    assert not torch.equal(before, model.prediction_head[-1].weight)


def test_orientation_average_is_invariant_with_unequal_elo(inputs):
    board, players, mover = inputs
    elo = torch.tensor([[1800, 1400], [1400, 1800]])
    model = PolytopiaFairnessCNN(8, average_orientations=True).eval()
    standard = PolytopiaFairnessCNN(8).eval()
    standard.load_state_dict(model.state_dict())
    with torch.no_grad():
        views = [board.rot90(turns, (-2, -1)) for turns in range(4)]
        views.extend(view.flip((-1,)) for view in views[:4])
        expected = torch.stack(
            [standard(view, players, elo, mover).softmax(1) for view in views]
        ).mean(0)
        torch.testing.assert_close(model(board, players, elo, mover).softmax(1), expected)
        torch.testing.assert_close(model(views[5], players, elo, mover).softmax(1), expected)
        torch.testing.assert_close(
            model.predict_fairness(board, players, mover),
            model.predict_fairness(views[5], players, mover),
        )


def test_factorized_head_keeps_draw_probability_independent_of_elo(inputs):
    board, players, mover = inputs
    model = PolytopiaFairnessCNN(8, factorized_outcomes=True).eval()
    with torch.no_grad():
        base = model(board, players, torch.zeros(2, 2), mover)
        rated = model(board, players, torch.tensor([[1800, 1400], [1400, 1800]]), mover)
        torch.testing.assert_close(rated.exp().sum(1), torch.ones(2))
        torch.testing.assert_close(rated[:, 2], base[:, 2])
        advantage_change = rated[:, 0] - rated[:, 1] - (base[:, 0] - base[:, 1])
        torch.testing.assert_close(advantage_change, torch.tensor([math.log(10), -math.log(10)]))
        torch.testing.assert_close(model.predict_fairness(board, players, mover), base.exp())


def test_bad_inputs(inputs):
    board, players, mover = inputs
    with pytest.raises(ValueError, match="odd"):
        PolytopiaFairnessCNN(8, kernel_sizes=(4, 3, 3, 3))
    with pytest.raises(ValueError, match="matching"):
        PolytopiaFairnessCNN(8, kernel_sizes=(3,))
    model = PolytopiaFairnessCNN(8)
    with pytest.raises(ValueError, match="player_features"):
        model(board, players[:, :, :-1], torch.zeros(2, 2), mover)
    with pytest.raises(ValueError, match="elo"):
        model(board, players, torch.zeros(2, 1), mover)
    with pytest.raises(RuntimeError, match="eval"):
        model.predict_fairness(board, players, mover)
