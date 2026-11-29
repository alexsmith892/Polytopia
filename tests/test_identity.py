from types import SimpleNamespace

import numpy as np

from polytopia_fairness.storage import array_digest, family_id, observable_arrays


def test_observable_identity_excludes_rng_and_internal_versions():
    state = {
        "tiles.terrain": np.array([[1, 2, 3]], dtype=np.int32),
        "current_player": np.array([1]),
        "seed": np.array([100]),
        "initial_seed": np.array([50]),
        "state_version": np.array([0]),
    }
    original = array_digest(observable_arrays(state))
    state["seed"][0] = 999
    state["initial_seed"][0] = 998
    state["state_version"][0] = 7
    assert array_digest(observable_arrays(state)) == original
    state["tiles.terrain"][0, 0] = 4
    assert array_digest(observable_arrays(state)) != original


def test_orientation_and_seating_share_a_family():
    size = 14
    terrain = np.arange(size * size, dtype=np.int32).reshape(size, size) % 6
    structure = np.zeros_like(terrain)
    structure[1, 3] = 1
    resource = np.zeros_like(terrain)
    resource[2, 7] = 2
    capitals = np.zeros_like(terrain)
    capitals[3, 4] = capitals[10, 9] = 1

    def layout(planes, seats):
        return SimpleNamespace(
            terrain=planes[0].ravel(),
            structure=planes[1].ravel(),
            resource=planes[2].ravel(),
            capitals=seats,
        )

    planes = np.stack([terrain, structure, resource, capitals])
    expected = family_id(layout(planes, np.flatnonzero(capitals)))
    for rotation in range(4):
        rotated = np.rot90(planes, rotation, axes=(1, 2))
        for candidate in (rotated, np.flip(rotated, axis=2)):
            seats = np.flatnonzero(candidate[3])
            assert family_id(layout(candidate, seats)) == expected
            assert family_id(layout(candidate, seats[::-1])) == expected


def test_array_identity_is_independent_of_byte_order_and_dict_order():
    first = {"b": np.array([1, 2], dtype=">i4"), "a": np.array([True])}
    second = {"a": np.array([True]), "b": np.array([1, 2], dtype="<i4")}
    assert array_digest(first) == array_digest(second)
