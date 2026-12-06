"""Pre-action, organizer-visible features for standard two-seat Polytopia maps.

Static movement estimates, not legal-action or optimal-play simulation. Native
IDs and starting economy formulas follow the project's pinned upstream engine.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from heapq import heappop, heappush
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..model import SEAT_FEATURE_NAMES, opening_layout_metrics
from .model import PLAYER_FEATURES

# Pinned engine ABI, not arbitrary categorical indexes.
SHALLOW, DEEP, FIELD, MOUNTAIN, FOREST = 1, 2, 3, 4, 5
VILLAGE, RUIN, PORT, BRIDGE = 1, 2, 8, 48
CLIMBING, ORGANIZATION, HUNTING, RIDING, FISHING = 20, 6, 15, 1, 10
ARCHERY, SMITHERY, FARMING, PHILOSOPHY, STRATEGY, ROADS = 18, 24, 8, 22, 7, 4
FORESTRY, MINING = 16, 23
TECH_IDS = (
    CLIMBING, ORGANIZATION, HUNTING, RIDING, FISHING, ARCHERY,
    SMITHERY, FARMING, PHILOSOPHY, STRATEGY, ROADS,
)
# Regular land units; no naval transitions, special-unit skills or combat.
UNIT_MOVEMENT = {2: 1, 3: 2, 4: 3, 5: 1, 8: 1, 9: 1, 10: 1, 11: 1, 12: 1}
MISSING = -1.0
SPATIAL_NAMES = (
    "capital_1_steps", "capital_2_steps", "nearest_village_steps", "nearest_ruin_steps",
    "capital_1_turns", "capital_2_turns",
    "seat_1_nearest_village_turns", "seat_2_nearest_village_turns",
    "seat_1_nearest_ruin_turns", "seat_2_nearest_ruin_turns",
    "seat_1_reachable", "seat_2_reachable",
    "seat_1_reachable_one_turn", "seat_2_reachable_one_turn",
    "capital_turn_difference", "expansion_advantage", "valid_tile",
)
SCALAR_NAMES = (
    "nearest_village_turns", "mean_reachable_village_turns",
    "villages_within_3_turns", "villages_within_5_turns",
    "villages_closer_to_seat", "reachable_land_fraction",
    "immediately_usable_resources", "first_capital_upgrade_cost",
    "capital_separation_steps",
)
BASE_PLAYER_NAMES = PLAYER_FEATURES
PLAYER_NAMES = BASE_PLAYER_NAMES + SCALAR_NAMES
EXPANSION_SPATIAL_NAMES = (
    "seat_1_village_population_potential",
    "seat_2_village_population_potential",
    "contested_village",
)
EXPANSION_SCALAR_NAMES = (
    "clear_villages_within_5_turns",
    "contested_villages_within_5_turns",
    "nearest_two_population_village_turns",
    "best_village_population_within_5_turns",
)
OPENING_SPATIAL_NAMES = (
    "seat_1_opening_objective_turns",
    "seat_2_opening_objective_turns",
)
OPENING_SCALAR_NAMES = (
    "first_village_capture_turn",
    "first_ruin_explore_turn",
    "two_village_capture_turn",
    "village_and_ruin_completion_turn",
    "two_ruin_explore_turn",
    "two_objective_turn_before_opponent",
    "first_capital_upgrade_wait_turns",
    "opposing_capital_turns",
    "opposing_capital_bottleneck_tiles",
)
MULTINOMIAL_SCALAR_NAMES = (
    *(f"multinomial_{name}" for name in SEAT_FEATURE_NAMES),
    "multinomial_opponent_proximity",
    "multinomial_village_access_x_opponent_proximity",
)
# Resource ID -> starting technology, star cost, and direct population gained.
RESOURCE_ACTIONS = {
    1: (HUNTING, 2, 1), 2: (FARMING, 5, 2), 3: (FISHING, 2, 1),
    5: (MINING, 5, 2), 6: (ORGANIZATION, 2, 1),
}


@dataclass(frozen=True)
class EngineeredFeatures:
    """Base arrays follow SPATIAL_NAMES, SCALAR_NAMES and PLAYER_NAMES in order."""

    spatial: NDArray[np.float32]  # [17, H, W], normalized
    scalars: NDArray[np.float32]  # [2, 9], normalized
    player_features: NDArray[np.float32]  # [2, 24], includes base 15
    spatial_raw: NDArray[np.float32]  # distances in steps/turns, -1 if missing
    scalars_raw: NDArray[np.float32]  # natural units, -1 if missing
    first_mover: NDArray[np.float32]  # [1], +1 / -1


def _neighbors(h: int, w: int) -> list[list[int]]:
    return [
        [yy * w + xx
         for yy in range(max(0, y - 1), min(h, y + 2))
         for xx in range(max(0, x - 1), min(w, x + 2))
         if (yy, xx) != (y, x)]
        for y in range(h) for x in range(w)
    ]


def _bfs(graph: list[list[int]], sources: Sequence[int]) -> NDArray[np.float32]:
    """Multi-source graph distance; unreachable nodes are infinity internally."""
    distance = np.full(len(graph), np.inf, dtype=np.float32)
    queue: deque[int] = deque()
    for s in sources:
        if not np.isfinite(distance[s]):
            distance[s] = 0
            queue.append(s)
    while queue:
        u = queue.popleft()
        for v in graph[u]:
            if not np.isfinite(distance[v]):
                distance[v] = distance[u] + 1
                queue.append(v)
    return distance


def _reverse(graph: list[list[int]]) -> list[list[int]]:
    rev: list[list[int]] = [[] for _ in graph]
    for u, edges in enumerate(graph):
        for v in edges:
            rev[v].append(u)
    return rev


def _opening_routes(graph, objectives, is_village, arrivals, first_mover) -> list[float]:
    """Earliest one-unit opening to each objective type and each pair type."""
    own, opponent = arrivals
    available = objectives[np.isfinite(own[objectives])]
    # With the same action cost for both seats, turn order breaks arrival ties.
    ahead = (own < opponent) | ((own == opponent) & first_mover)
    first = [min(own[available[is_village[available] == kind]], default=math.inf)
             for kind in (True, False)]
    pairs = [math.inf] * 3  # Village/village, mixed, ruin/ruin.
    uncontested = math.inf
    for origin in available:
        destinations = available[available != origin]
        walking = _bfs(graph, [origin])[destinations]
        # Each objective consumes a turn after the unit arrives on its tile.
        finish = own[origin] + walking + 2
        pair_kinds = 2 - int(is_village[origin]) - is_village[destinations].astype(int)
        for kind in range(3):
            pairs[kind] = min(pairs[kind], min(finish[pair_kinds == kind], default=math.inf))
        if ahead[origin]:
            before_opponent = (finish < opponent[destinations] + 1) | (
                (finish == opponent[destinations] + 1) & first_mover
            )
            uncontested = min(uncontested, min(finish[before_opponent], default=math.inf))
    return [float(value) if math.isfinite(value) else MISSING
            for value in (first[0] + 1, first[1] + 1, *pairs, uncontested)]


def _capital_bottlenecks(adj, passable, source: int, target: int) -> int:
    """Count internal tiles that every land route between the capitals must use."""
    graph = [[neighbor for neighbor in edges if passable[neighbor]] if passable[tile] else []
             for tile, edges in enumerate(adj)]
    distance = _bfs(graph, [target])
    # The caller checks connectivity. Any required tile lies on this shortest path.
    path = []
    tile = source
    while tile != target:
        tile = next(neighbor for neighbor in graph[tile] if distance[neighbor] < distance[tile])
        if tile != target:
            path.append(tile)
    required = 0
    for blocked in path:
        edges = graph[blocked]
        graph[blocked] = []
        required += int(not np.isfinite(_bfs(graph, [source])[target]))
        graph[blocked] = edges
    return required


def movement_graph(
    terrain: NDArray,
    movement: int,
    *,
    climbing: bool = False,
    roads: NDArray | None = None,
) -> tuple[list[list[int]], NDArray[np.bool_]]:
    """One edge = one complete unit move (one turn), including diagonals.

    Ordinary land units only. Water is impassable. Climbing unlocks mountains;
    entering a mountain or unroaded forest ends the move. Friendly road-to-road
    steps cost half a movement point. A step may start with any positive budget
    left (as in the pinned engine). No fog, combat, ZOC, occupancy or embarkation.
    Call with a seat-specific friendly-road mask; city tiles count as roads.
    """
    terrain = np.asarray(terrain)
    if terrain.ndim != 2 or not terrain.size:
        raise ValueError("terrain must be a nonempty 2-D array")
    if movement < 1 or int(movement) != movement:
        raise ValueError("movement must be a positive integer")
    if not np.isin(terrain, (SHALLOW, DEEP, FIELD, MOUNTAIN, FOREST)).all():
        raise ValueError("Only regular terrain IDs 1..5 are supported")
    if roads is not None and np.shape(roads) != terrain.shape:
        raise ValueError("roads must match the terrain shape")
    road = np.zeros(terrain.size, bool) if roads is None else np.asarray(roads, bool).ravel()
    t = terrain.ravel()
    passable = (t == FIELD) | (t == FOREST) | ((t == MOUNTAIN) & climbing)
    adj = _neighbors(*terrain.shape)
    graph: list[list[int]] = [[] for _ in adj]
    budget = int(movement) * 2  # integer half-movement units
    for source in np.flatnonzero(passable):
        source = int(source)
        best = {source: 0}
        heap = [(0, source)]
        while heap:
            used, u = heappop(heap)
            if used != best[u] or used >= budget:
                continue
            if u != source and (t[u] == MOUNTAIN or (t[u] == FOREST and not road[u])):
                continue
            for v in adj[u]:
                if not passable[v] or v == source:
                    continue
                road_step = road[u] and road[v]
                cost = used + (1 if road_step else 2)
                if t[v] == MOUNTAIN or (t[v] == FOREST and not road_step):
                    cost = max(cost, budget)
                if cost < best.get(v, math.inf):
                    best[v] = cost
                    heappush(heap, (cost, v))
        graph[source] = sorted(v for v in best if v != source)
    return graph, passable


def _clean(array: NDArray) -> NDArray[np.float32]:
    return np.where(np.isfinite(array), array, MISSING).astype(np.float32)


def _scaled_dist(array: NDArray, scale: float) -> NDArray[np.float32]:
    return np.where(np.isfinite(array), array / scale, MISSING).astype(np.float32)


def _min_upgrade_cost(options: list[list[tuple[int, int]]], needed: int) -> float:
    """Minimum stars to add population using at most one action per tile.

    Option tuples are (cost, population); no tech purchases, income, or rewards.
    A cost greater than the current treasury is possible; -1 means impossible.
    """
    if needed <= 0:
        return 0.0
    dp = [0.0] + [math.inf] * needed
    for tile_options in options:
        nxt = dp.copy()
        for pop, cost in enumerate(dp):
            if not math.isfinite(cost):
                continue
            for price, gain in tile_options:
                j = min(needed, pop + gain)
                nxt[j] = min(nxt[j], cost + price)
        dp = nxt
    return dp[needed] if math.isfinite(dp[needed]) else MISSING


def _economic_features(
    *, terrain: NDArray, resource: NDArray, structure: NDArray, owner: NDArray,
    ruling_city: NDArray, unit_owner: NDArray, tech: NDArray, seat: int,
    capital: int, stars: int, needed: int,
) -> tuple[int, float]:
    """Count individually affordable resource actions and direct upgrade cost."""
    count = 0
    options = []
    for i in np.flatnonzero(
        (owner == seat) & (ruling_city == capital) & (structure == 0)
        & ((unit_owner == 0) | (unit_owner == seat))
    ):
        choices: list[tuple[int, int]] = []
        action = RESOURCE_ACTIONS.get(int(resource[i]))
        if action is not None:
            required, price, gain = action
            if tech[required]:
                choices.append((price, gain))
                count += int(price <= stars)
        # Other independent population improvements available with existing tech.
        if terrain[i] == SHALLOW and tech[FISHING]:
            choices.append((7, 1))  # Port; no embarkation modeled in path features.
        if terrain[i] == FOREST and tech[FORESTRY]:
            choices.append((3, 1))  # Lumber hut.
        if choices:
            options.append(choices)
    return count, _min_upgrade_cost(options, needed)


def _single(state: Mapping[str, NDArray], key: str, shape: tuple[int, ...]) -> NDArray:
    """Read exactly one game; accept native leading batch axis or unbatched arrays."""
    a = np.asarray(state[key])
    if a.shape == (1, *shape):
        a = a[0]
    if a.shape != shape:
        raise ValueError(f"{key}: expected {shape} or {(1, *shape)}, got {a.shape}")
    return a


def engineer_features(
    observable: Mapping[str, NDArray] | str | Path,
    *,
    movement_points: Sequence[int] | None = None,
    include_expansion: bool = False,
    include_opening: bool = False,
    include_multinomial: bool = False,
) -> EngineeredFeatures:
    """Extract features from one standard turn-zero observable.npz.

    movement_points optionally overrides the two starting-unit movement speeds
    for an ablation (e.g. (1, 1)). It does not override Climbing.
    include_expansion appends village resource and arrival-margin features.
    include_opening adds expansion, village/ruin routes, upgrade timing and capital access.
    include_multinomial adds opening features and the multinomial layout metrics per seat.
    All seats are physical seats 1/2, not current-turn order. No RNG or labels read.
    """
    if isinstance(observable, (str, Path)):
        with np.load(observable, allow_pickle=False) as state:
            return engineer_features(
                state, movement_points=movement_points, include_expansion=include_expansion,
                include_opening=include_opening, include_multinomial=include_multinomial,
            )
    include_opening = include_opening or include_multinomial
    include_expansion = include_expansion or include_opening
    state = observable
    if int(_single(state, "turn", ())) != 0:
        raise ValueError("Only pre-action turn-zero states are supported")
    if "actions" in state and int(_single(state, "actions", ())) != 0:
        raise ValueError("Expected no actions taken")
    # The native export flattens a square board with a leading game axis.
    terrain = np.asarray(state["tiles.terrain"])
    if terrain.ndim == 2 and terrain.shape[0] == 1:
        terrain = terrain[0]
    if terrain.ndim != 1:
        raise ValueError("Expected a single flattened native tile array")
    n = terrain.size
    size = math.isqrt(n)
    if size < 2 or size * size != n:
        raise ValueError("Expected a square map of at least 2x2")
    if not np.isin(terrain, (SHALLOW, DEEP, FIELD, MOUNTAIN, FOREST)).all():
        raise ValueError("Only regular terrain IDs 1..5 are supported")
    structure = _single(state, "tiles.structure", (n,))
    resource = _single(state, "tiles.resource", (n,))
    owner = _single(state, "tiles.owner", (n,))
    ruling_city = _single(state, "tiles.city", (n,))
    capital = _single(state, "tiles.capital", (n,))
    roads = _single(state, "tiles.road", (n,)).astype(bool)
    city_owner = _single(state, "cities.owner", (n,))
    level = _single(state, "cities.level", (n,))
    pop = _single(state, "cities.population", (n,))
    progress = _single(state, "cities.progress", (n,))
    production = _single(state, "cities.production", (n,))
    unit_owner = _single(state, "units.owner", (n,))
    unit_kind = _single(state, "units.kind", (n,))
    tech = _single(state, "players.tech", (2, 128)).astype(bool)
    stars = _single(state, "players.stars", (2,))
    mover = int(_single(state, "current_player", ()))
    if mover not in (1, 2):
        raise ValueError("current_player must be seat 1 or 2")
    if np.isin(structure, (PORT, BRIDGE)).any():
        raise ValueError("Existing ports and bridges require an extended path model")
    if not np.isin(capital, (0, 1, 2)).all():
        raise ValueError("Only two physical seats are supported")
    if np.count_nonzero(city_owner) != 2 or np.count_nonzero(unit_owner) != 2:
        raise ValueError("Expected one owned city and one starting unit per seat")
    caps = []
    speeds = []
    if movement_points is not None and len(movement_points) != 2:
        raise ValueError("movement_points must contain two speeds")
    for seat in (1, 2):
        found = np.flatnonzero(capital == seat)
        if len(found) != 1:
            raise ValueError(f"Expected one capital for seat {seat}")
        c = int(found[0])
        if city_owner[c] != seat or unit_owner[c] != seat or level[c] < 1:
            raise ValueError("Expected a regular starting city and unit on each capital")
        if int(unit_kind[c]) not in UNIT_MOVEMENT:
            raise ValueError(f"Unsupported starting unit kind: {unit_kind[c]}")
        caps.append(c)
        speeds.append(UNIT_MOVEMENT[int(unit_kind[c])] if movement_points is None
                      else movement_points[seat - 1])
    villages = np.flatnonzero((structure == VILLAGE) & (capital == 0) & (city_owner == 0))
    ruins = np.flatnonzero(structure == RUIN)
    adj = _neighbors(size, size)
    geo = np.stack([_bfs(adj, [caps[0]]), _bfs(adj, [caps[1]]),
                    _bfs(adj, villages), _bfs(adj, ruins)])
    capital_turns, village_turns, ruin_turns = [], [], []
    movement_graphs, passable_tiles = [], []
    for p, c in enumerate(caps):
        # City tiles count as roads, but only neutral/friendly roads speed up a seat.
        friendly_roads = (roads | (structure == VILLAGE) | (city_owner != 0)) & (
            (owner == 0) | (owner == p + 1))
        graph, passable = movement_graph(
            terrain.reshape(size, size), speeds[p], climbing=bool(tech[p, CLIMBING]),
            roads=friendly_roads.reshape(size, size),
        )
        if not passable[c]:
            raise ValueError("Starting capital is not passable for its unit")
        if include_opening:
            movement_graphs.append(graph)
            passable_tiles.append(passable)
        reverse = _reverse(graph)
        capital_turns.append(_bfs(graph, [c]))
        village_turns.append(_bfs(reverse, [int(v) for v in villages if passable[v]]))
        ruin_turns.append(_bfs(reverse, [int(v) for v in ruins if passable[v]]))
    cap = np.stack(capital_turns)
    reachable = np.isfinite(cap)
    both = reachable[0] & reachable[1]
    # Positive means seat 1 arrives sooner. Undefined difference is zero;
    # reachability masks distinguish that case from true ties.
    diff = np.zeros(n, np.float32)
    diff[both] = cap[1, both] - cap[0, both]
    advantage = np.zeros(n, np.float32)
    advantage[cap[0] < cap[1]] = 1
    advantage[cap[1] < cap[0]] = -1
    raw_distance = np.concatenate((geo, cap, village_turns, ruin_turns), axis=0)
    other = np.vstack((reachable, cap <= 1, diff, advantage, np.ones(n)))
    spatial_raw = np.vstack((_clean(raw_distance), other)).astype(np.float32)
    scale = float(size - 1)
    normalized_other = other.astype(np.float32)
    normalized_other[4] /= scale  # signed finite turn difference
    spatial = np.vstack((_scaled_dist(raw_distance, scale), normalized_other))

    if include_expansion:
        # Count only neutral, empty tiles next to a village. This estimates the
        # population available from direct actions after capture, before costs.
        potential = np.zeros((2, n), dtype=np.float32)
        neutral_tiles = (owner == 0) & (structure == 0)
        tile_population = np.zeros((2, n), dtype=np.float32)
        for resource_id, (required, _, gain) in RESOURCE_ACTIONS.items():
            available = neutral_tiles & (resource == resource_id)
            tile_population[:, available] = tech[:, [required]] * gain
        for village in villages:
            potential[:, village] = tile_population[:, adj[village]].sum(axis=1)
        contested_villages = both[villages] & (np.abs(diff[villages]) <= 1)
        contested_plane = np.zeros(n, dtype=np.float32)
        contested_plane[villages] = contested_villages
        spatial_raw = np.vstack((spatial_raw, potential, contested_plane))
        spatial = np.vstack((spatial, potential / 10, contested_plane))

    if include_opening:
        objectives = np.concatenate((villages, ruins))
        is_village = np.zeros(n, dtype=bool)
        is_village[villages] = True
        objective_turns = np.full_like(cap, np.inf)
        objective_turns[:, objectives] = cap[:, objectives] + 1
        spatial_raw = np.vstack((spatial_raw, _clean(objective_turns)))
        spatial = np.vstack((spatial, _scaled_dist(objective_turns, scale)))

    land = np.isin(terrain, (FIELD, FOREST, MOUNTAIN))
    raw_scalars, base = [], []
    for p, c in enumerate(caps):
        d = cap[p, villages]
        finite = d[np.isfinite(d)]
        usable, cost = _economic_features(
            terrain=terrain, resource=resource, structure=structure, owner=owner,
            ruling_city=ruling_city, unit_owner=unit_owner, tech=tech[p], seat=p + 1,
            capital=c, stars=int(stars[p]), needed=int(level[c] + 1 - progress[c]),
        )
        raw_scalars.append([
            float(finite.min()) if finite.size else MISSING,
            float(finite.mean()) if finite.size else MISSING,
            int((d <= 3).sum()), int((d <= 5).sum()),
            int((d < cap[1-p, villages]).sum()),
            float((reachable[p] & land).sum() / max(1, int(land.sum()))),
            usable, cost, float(geo[p, caps[1-p]]),
        ])
        if include_expansion:
            nearby = d <= 5
            village_population = potential[p, villages]
            productive = d[(village_population >= 2) & np.isfinite(d)]
            raw_scalars[-1].extend((
                int((nearby & (cap[1 - p, villages] > d + 1)).sum()),
                int((nearby & contested_villages).sum()),
                float(productive.min()) if productive.size else MISSING,
                float(village_population[nearby].max(initial=0)),
            ))
        # Standard initial capital income: engine production + capital bonus;
        # no markets, embassies, riots or sieges in the supported starting state.
        income = max(0, int(production[c]) + 1 + min(0, int(progress[c])))
        if include_opening:
            opponent = 1 - p
            target = caps[opponent]
            travel = cap[p, target]
            linked = np.isfinite(travel)
            wait = MISSING
            if cost != MISSING:
                deficit = max(0, cost - stars[p])
                wait = math.ceil(deficit / income) if income else (MISSING if deficit else 0)
            raw_scalars[-1].extend(_opening_routes(
                movement_graphs[p], objectives, is_village, cap[[p, opponent]], mover == p + 1
            ))
            raw_scalars[-1].extend((
                wait,
                float(travel) if linked else MISSING,
                _capital_bottlenecks(adj, passable_tiles[p], c, target) if linked else MISSING,
            ))
        base.append([*tech[p, list(TECH_IDS)], stars[p] / 10.0, level[c] / 5.0,
                     pop[c] / 10.0, income / 10.0])
    scalars_raw = np.asarray(raw_scalars, np.float32)
    factors = [scale, scale, 10, 10, 10, 1, 10, 10, scale]
    if include_expansion:
        factors.extend((10, 10, scale, 10))
    if include_opening:
        factors.extend([scale] * len(OPENING_SCALAR_NAMES))
    factors = np.asarray(factors, dtype=np.float32)
    scalars = np.where(scalars_raw == MISSING, MISSING, scalars_raw / factors)
    if include_multinomial:
        metrics, separation = opening_layout_metrics(
            {"terrain": terrain, "structure": structure, "resource": resource, "capitals": caps}
        )
        proximity = 1.0 / (1.0 + separation)
        multinomial = np.asarray(
            [
                [
                    *(seat[name] for name in SEAT_FEATURE_NAMES),
                    proximity,
                    seat["village_access_value"] * proximity,
                ]
                for seat in metrics
            ],
            dtype=np.float32,
        )
        # Compress the positive weighted costs and counts while preserving zero.
        normalized = np.log1p(multinomial)
        normalized[:, -2] = multinomial[:, -2]  # Proximity is already bounded by one.
        scalars_raw = np.concatenate((scalars_raw, multinomial), axis=1)
        scalars = np.concatenate((scalars, normalized), axis=1)
    players = np.concatenate((np.asarray(base, np.float32), scalars), axis=1)
    return EngineeredFeatures(
        spatial=spatial.reshape(-1, size, size),
        scalars=scalars, player_features=players,
        spatial_raw=spatial_raw.reshape(-1, size, size),
        scalars_raw=scalars_raw,
        first_mover=np.array([1 if mover == 1 else -1], np.float32),
    )
