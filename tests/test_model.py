import numpy as np

from polytopia_fairness.model import CLASSES, extract_features, fit_multinomial


def example_layout():
    size = 14
    terrain = np.full(size * size, 3, dtype=np.int32)
    structure = np.zeros(size * size, dtype=np.int32)
    resource = np.zeros(size * size, dtype=np.int32)
    capitals = np.array([2 * size + 2, 11 * size + 11], dtype=np.int32)
    structure[capitals] = 1
    structure[[3 * size + 3, 9 * size + 10]] = 1
    structure[[4 * size + 2, 8 * size + 11]] = 2
    resource[[3 * size + 2, 3 * size + 4]] = 1
    resource[10 * size + 10] = 6
    terrain[7 * size : 8 * size] = 1
    return {"terrain": terrain, "structure": structure, "resource": resource, "capitals": capitals}


def test_features_are_equivariant_to_swapping_ordered_seats():
    layout = example_layout()
    first, names = extract_features(layout)
    layout["capitals"] = layout["capitals"][::-1].copy()
    swapped, swapped_names = extract_features(layout)
    assert names == swapped_names
    for name, value, other in zip(names, first, swapped, strict=True):
        if "seat1_minus_seat2" in name or name.endswith("_x_opponent_proximity"):
            assert other == -value
        else:
            assert other == value


def test_regularized_multinomial_fit_returns_probabilities():
    features = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    counts = np.array([[0, 4, 0], [1, 3, 0], [3, 1, 0], [4, 0, 0]])
    fit = fit_multinomial(features, counts, 0.01)
    standardized = (features - fit["mean"]) / fit["scale"]
    logits = standardized @ fit["weights"] + fit["intercept"]
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    assert probabilities.shape == (4, len(CLASSES))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert probabilities[-1, 0] > probabilities[0, 0]
