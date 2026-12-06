"""Exercise the engineered spatial and player inputs with synthetic starts."""

import numpy as np
import pytest

pytest.importorskip("torch")

from polytopia_fairness.ml.data import (  # noqa: E402
    FEATURE_NAMES,
    MULTINOMIAL_FEATURE_SCHEMA,
    OPENING_FEATURE_SCHEMA,
    encode_observable,
    seat_swap_channels,
)
from polytopia_fairness.ml.features import (  # noqa: E402
    EXPANSION_SCALAR_NAMES,
    EXPANSION_SPATIAL_NAMES,
    OPENING_SCALAR_NAMES,
    PLAYER_NAMES,
    SCALAR_NAMES,
    SPATIAL_NAMES,
    _bfs,
    _min_upgrade_cost,
    engineer_features,
    movement_graph,
)
from polytopia_fairness.model import extract_features  # noqa: E402


def sample(size=5):
    n = size * size
    caps = [0, n-1]
    s = {k: np.zeros((1, n), dtype=np.int32) for k in (
        'tiles.terrain', 'tiles.structure', 'tiles.resource', 'tiles.owner',
        'tiles.city', 'tiles.capital', 'tiles.road', 'cities.owner', 'cities.level',
        'cities.population', 'cities.progress', 'cities.production', 'units.owner', 'units.kind',
    )}
    s['tiles.terrain'][:] = 3
    s['tiles.city'][:] = -1
    for p, c in enumerate(caps, 1):
        for key in ('tiles.capital', 'tiles.owner', 'cities.owner', 'units.owner'):
            s[key][0, c] = p
        for key in ('tiles.structure', 'cities.level', 'cities.production'):
            s[key][0, c] = 1
        s['units.kind'][0, c] = 2
        s['tiles.city'][0, c] = c
    s['tiles.structure'][0, [2, n-3]] = 1
    s['tiles.structure'][0, n//2] = 2
    s['players.tech'] = np.zeros((1, 2, 128), bool)
    s['players.tech'][0, :, 0] = True
    s['players.tech'][0, :, 15] = True
    s['players.stars'] = np.array([[5, 5]])
    s['turn'] = np.array([0])
    s['current_player'] = np.array([1])
    return s


def test_diagonal_and_rider():
    a = np.full((5, 5), 3)
    g, _ = movement_graph(a, 1)
    assert _bfs(g, [0])[24] == 4
    g, _ = movement_graph(a, 2)
    assert _bfs(g, [0])[24] == 2


def test_forest_stops_and_mountain_blocks():
    a = np.array([[3, 5, 3, 3]])
    g, _ = movement_graph(a, 2)
    assert _bfs(g, [0])[2] == 2
    assert _bfs(g, [1])[3] == 1
    a[0, 1] = 4
    g, _ = movement_graph(a, 2)
    assert np.isinf(_bfs(g, [0])[3])
    g, _ = movement_graph(a, 2, climbing=True)
    assert _bfs(g, [0])[3] == 2


def test_road_bonus_and_water_barrier():
    a = np.array([[3, 5, 3, 3, 3]])
    g, _ = movement_graph(a, 2, roads=np.ones_like(a, bool))
    assert _bfs(g, [0])[4] == 1
    a[0, 2] = 1
    g, _ = movement_graph(a, 2)
    assert np.isinf(_bfs(g, [0])[4])


def test_upgrade_dynamic_programming():
    assert _min_upgrade_cost([[(2, 1)], [(2, 1), (7, 1)]], 2) == 4
    assert _min_upgrade_cost([[(2, 1), (7, 1)]], 2) == -1
    assert _min_upgrade_cost([[(5, 2)]], 2) == 5
    assert _min_upgrade_cost([], 0) == 0


def test_npz_schema_and_economy(tmp_path):
    s = sample()
    s['tiles.resource'][0, [1, 5]] = 1
    s['tiles.terrain'][0, [1, 5]] = 5
    s['tiles.owner'][0, [1, 5]] = 1
    s['tiles.city'][0, [1, 5]] = 0
    path = tmp_path / 'observable.npz'
    np.savez_compressed(path, **s)
    f = engineer_features(path)
    assert f.spatial.shape == (len(SPATIAL_NAMES), 5, 5)
    assert f.player_features.shape == (2, len(PLAYER_NAMES))
    assert f.spatial.dtype == f.player_features.dtype == np.float32
    assert np.isfinite(f.spatial).all() and np.isfinite(f.player_features).all()
    assert f.scalars_raw[0, SCALAR_NAMES.index('immediately_usable_resources')] == 2
    assert f.scalars_raw[0, SCALAR_NAMES.index('first_capital_upgrade_cost')] == 4
    assert f.scalars_raw[1, SCALAR_NAMES.index('first_capital_upgrade_cost')] == -1
    assert f.player_features[0, 2] == 1  # Hunting, native ID 15
    assert f.player_features[0, 14] == pytest.approx(.2)
    assert f.first_mover.tolist() == [1]
    s['players.stars'][0, 0] = 1
    f = engineer_features(s)
    assert f.scalars_raw[0, 6] == 0 and f.scalars_raw[0, 7] == 4


def test_no_targets_and_unreachable_masks():
    s = sample()
    s['tiles.structure'][0, 1:-1] = 0
    s['tiles.terrain'][0, 10:15] = 1
    f = engineer_features(s)
    i = SPATIAL_NAMES.index('nearest_village_steps')
    assert (f.spatial[i] == -1).all()
    i = SPATIAL_NAMES.index('seat_1_nearest_ruin_turns')
    assert (f.spatial[i] == -1).all()
    assert f.scalars_raw[0, 0] == f.scalars_raw[0, 1] == -1
    assert f.scalars_raw[0, 2:5].tolist() == [0, 0, 0]
    i = SPATIAL_NAMES.index('seat_1_reachable')
    assert f.spatial[i, 4, 4] == 0
    assert f.spatial[i, 0, 0] == 1
    i = SPATIAL_NAMES.index('capital_1_turns')
    assert f.spatial[i, 4, 4] == -1


def test_v5_multinomial_features_match_baseline_and_swap_with_seats():
    state = sample()
    state['tiles.terrain'][0, 10:15] = 1
    state['tiles.resource'][0, [1, 3, 20]] = [1, 5, 6]
    state['tiles.explored'] = np.zeros((1, 2, 25), dtype=bool)
    v4_board, v4_players, _ = encode_observable(state, 5, feature_schema=OPENING_FEATURE_SCHEMA)
    board, players, mover = encode_observable(state, 5, feature_schema=MULTINOMIAL_FEATURE_SCHEMA)
    np.testing.assert_array_equal(board, v4_board)
    np.testing.assert_array_equal(players[:, :37], v4_players)
    assert players.shape == (2, 68)
    assert np.isfinite(players).all()

    layout = {
        name: state[f'tiles.{name}'][0] for name in ('terrain', 'structure', 'resource')
    }
    baseline, names = extract_features({**layout, 'capitals': [0, 24]})
    raw = engineer_features(state, include_multinomial=True).scalars_raw[:, -31:]
    np.testing.assert_allclose(raw[0, :-2] - raw[1, :-2], baseline[:-3:2], atol=1e-4)
    np.testing.assert_allclose(raw[:, :-2].sum(axis=0), baseline[1:-3:2], atol=1e-4)
    assert raw[:, -2] == pytest.approx([baseline[-2]] * 2)
    assert raw[0, -1] - raw[1, -1] == pytest.approx(baseline[-1])
    assert raw[:, names.index('path_territory_tiles_total') // 2].sum() == 25
    np.testing.assert_allclose(players[:, 37:-2], np.log1p(raw[:, :-2]))
    np.testing.assert_array_equal(players[:, -2], raw[:, -2])
    np.testing.assert_allclose(players[:, -1], np.log1p(raw[:, -1]))

    swapped = state.copy()
    for field in ('tiles.capital', 'tiles.owner', 'cities.owner', 'units.owner'):
        values = state[field]
        swapped[field] = np.where(values, 3 - values, 0)
    for field in ('players.stars', 'players.tech', 'tiles.explored'):
        swapped[field] = state[field][:, ::-1]
    swapped['current_player'] = np.array([2])
    swapped_board, swapped_players, swapped_mover = encode_observable(
        swapped, 5, feature_schema=MULTINOMIAL_FEATURE_SCHEMA,
    )
    channels, _ = FEATURE_NAMES[MULTINOMIAL_FEATURE_SCHEMA]
    order, signed = seat_swap_channels(channels)
    expected_board = board[list(order)]
    expected_board[list(signed)] *= -1
    np.testing.assert_array_equal(swapped_board, expected_board)
    np.testing.assert_array_equal(swapped_players, players[::-1])
    assert swapped_mover == -mover


def test_speed_override_and_no_leakage():
    s = sample()
    s['units.kind'][0, 0] = 3
    fast = engineer_features(s)
    slow = engineer_features(s, movement_points=(1, 1))
    i = SPATIAL_NAMES.index('capital_1_turns')
    assert fast.spatial_raw[i, 4, 4] < slow.spatial_raw[i, 4, 4]
    s['seed'] = np.array([12345])
    s['winner'] = np.array([2])
    np.testing.assert_array_equal(fast.spatial, engineer_features(s).spatial)
    s['turn'][:] = 1
    with pytest.raises(ValueError, match='turn-zero'):
        engineer_features(s)


def test_rejects_additional_starting_units():
    s = sample()
    s['units.owner'][0, 1] = 1
    s['units.kind'][0, 1] = 2
    with pytest.raises(ValueError, match='one starting unit per seat'):
        engineer_features(s)


def test_village_population_potential_uses_starting_tech_and_neutral_resources():
    state = sample()
    state['tiles.resource'][0, [1, 3, 7]] = 1
    state['tiles.owner'][0, 7] = 2
    state['players.tech'][0, 1, 15] = False
    state['tiles.structure'][0, 12] = 1  # Both capitals can reach the center in two turns.
    base = engineer_features(state)
    expanded = engineer_features(state, include_expansion=True)
    np.testing.assert_array_equal(expanded.spatial[: len(SPATIAL_NAMES)], base.spatial)
    np.testing.assert_array_equal(
        expanded.player_features[:, : len(PLAYER_NAMES)], base.player_features
    )
    assert expanded.spatial.shape[0] == len(SPATIAL_NAMES) + len(EXPANSION_SPATIAL_NAMES)
    assert expanded.spatial_raw[-3:, 0, 2].tolist() == [2, 0, 0]
    assert expanded.spatial_raw[-1, 2, 2] == 1
    assert len(EXPANSION_SCALAR_NAMES) == expanded.player_features.shape[1] - len(PLAYER_NAMES)
    np.testing.assert_array_equal(expanded.scalars_raw[:, -4:], [[1, 1, 2, 2], [1, 1, -1, 0]])


def test_opening_routes_include_villages_ruins_and_upgrade_wait():
    state = sample()
    state['tiles.structure'][0, 3] = 2
    state['tiles.owner'][0, [1, 5]] = 1
    state['tiles.city'][0, [1, 5]] = 0
    state['tiles.resource'][0, [1, 5]] = 1
    state['players.stars'][0, 0] = 1
    features = engineer_features(state, include_opening=True)
    seat_1 = dict(zip(OPENING_SCALAR_NAMES, features.scalars_raw[0, -9:], strict=True))
    assert seat_1 == {
        'first_village_capture_turn': 3,
        'first_ruin_explore_turn': 3,
        'two_village_capture_turn': 8,
        'village_and_ruin_completion_turn': 5,
        'two_ruin_explore_turn': 6,
        'two_objective_turn_before_opponent': 5,
        'first_capital_upgrade_wait_turns': 2,
        'opposing_capital_turns': 4,
        'opposing_capital_bottleneck_tiles': 0,
    }
    assert features.spatial_raw[-2, 2, 2] == 3  # Seat 1's ruin exploration turn.
    assert features.spatial_raw[-2, 0, 1] == -1  # Non-objective tile.
    state['current_player'][:] = 2
    second = engineer_features(state, include_opening=True)
    assert second.scalars_raw[0, -4] == -1  # Seat 1 loses the completion tie at the ruin.


def test_capital_access_distinguishes_mandatory_tiles_and_disconnection():
    state = sample()
    state['tiles.terrain'][:] = 1
    state['tiles.terrain'][0, [0, 6, 12, 18, 24]] = 3
    features = engineer_features(state, include_opening=True)
    np.testing.assert_array_equal(features.scalars_raw[:, -2:], [[4, 3], [4, 3]])
    state['tiles.terrain'][0, 12] = 1
    features = engineer_features(state, include_opening=True)
    np.testing.assert_array_equal(features.scalars_raw[:, -2:], [[-1, -1], [-1, -1]])


@pytest.mark.parametrize(("include_expansion", "include_opening"), [
    (False, False), (True, False), (True, True),
])
def test_seat_swap_and_rotation(include_expansion, include_opening):
    s = sample()
    s['units.kind'][0, 0] = 3
    options = dict(include_expansion=include_expansion, include_opening=include_opening)
    f = engineer_features(s, **options)
    # Rotate 180 degrees; remap each ruling-city index as well.
    r = {k: v.copy() for k, v in s.items()}
    for k in r:
        if k.startswith(('tiles.', 'cities.', 'units.')):
            r[k] = r[k][:, ::-1].copy()
    r['tiles.city'] = np.where(r['tiles.city'] >= 0, 24-r['tiles.city'], -1)
    rotated = engineer_features(r, **options)
    np.testing.assert_array_equal(rotated.spatial, f.spatial[:, ::-1, ::-1])
    np.testing.assert_array_equal(rotated.player_features, f.player_features)
    for k in ('tiles.owner', 'tiles.capital', 'cities.owner', 'units.owner'):
        r[k] = np.where(r[k] > 0, 3-r[k], 0)
    for k in ('players.tech', 'players.stars'):
        r[k] = r[k][:, ::-1]
    r['current_player'][:] = 2
    swapped = engineer_features(r, **options)
    np.testing.assert_array_equal(swapped.player_features, rotated.player_features[::-1])
    np.testing.assert_array_equal(swapped.spatial[4], rotated.spatial[5])
    np.testing.assert_array_equal(swapped.spatial[15], -rotated.spatial[15])
    if include_expansion:
        start = len(SPATIAL_NAMES)
        np.testing.assert_array_equal(swapped.spatial[start], rotated.spatial[start + 1])
        np.testing.assert_array_equal(swapped.spatial[start + 2], rotated.spatial[start + 2])
    if include_opening:
        np.testing.assert_array_equal(swapped.spatial[-2:], rotated.spatial[-2:][::-1])
        explored = np.zeros((1, 2, 25), dtype=bool)
        explored[0, 0, :5] = True
        s['units.kind'][0, 0] = r['units.kind'][0, -1] = 2  # Use the raw encoder's Bardur ABI.
        s['tiles.explored'] = explored
        r['tiles.explored'] = explored[:, ::-1, ::-1]
        board, _, _ = encode_observable(s, 5, feature_schema=OPENING_FEATURE_SCHEMA)
        relabeled, _, _ = encode_observable(r, 5, feature_schema=OPENING_FEATURE_SCHEMA)
        channels, _ = FEATURE_NAMES[OPENING_FEATURE_SCHEMA]
        permutation, signed = seat_swap_channels(channels)
        expected = board[list(permutation), ::-1, ::-1].copy()
        expected[list(signed)] *= -1
        np.testing.assert_array_equal(relabeled, expected)
    assert swapped.first_mover.tolist() == [-1]
