"""Layout features and multinomial baseline from the main branch at 7e6eae5."""

import heapq
import math
from collections import Counter

import numpy as np

CLASSES = ("seat_1_win", "seat_2_win", "draw")
POPULATION_MULTIPLIER = 5.0
# Initial Bardur technology cost and population unlocked by one resource. Hunting is
# already known. The other costs are the opening costs along the shortest tech path.
RESOURCE_TECH_COST = {1: 0.0, 2: 5.0, 3: 5.0, 5: 11.0, 6: 5.0, 8: 18.0, 9: 5.0}
RESOURCE_POPULATION = {1: 1.0, 2: 2.0, 3: 1.0, 5: 2.0, 6: 1.0, 8: 0.0, 9: 1.0}
L2_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)


def _validated_layout(layout):
    required = {"terrain", "structure", "resource", "capitals"}
    if set(layout) != required:
        raise ValueError(f"Layout fields must be exactly {sorted(required)}")
    arrays = {name: np.asarray(value, dtype=np.int32) for name, value in layout.items()}
    terrain = arrays["terrain"]
    size = math.isqrt(terrain.size)
    if terrain.ndim != 1 or size * size != terrain.size:
        raise ValueError("Terrain must be a flattened square board")
    if arrays["structure"].shape != terrain.shape or arrays["resource"].shape != terrain.shape:
        raise ValueError("Terrain, structure, and resource arrays must have the same shape")
    capitals = arrays["capitals"]
    if capitals.shape != (2,) or len(set(map(int, capitals))) != 2:
        raise ValueError("Exactly two distinct ordered capitals are required")
    if np.any(capitals < 0) or np.any(capitals >= terrain.size):
        raise ValueError("Capital index is outside the board")
    if np.any(arrays["structure"][capitals] != 1):
        raise ValueError("Each capital must be on a village tile")
    return arrays, size


def _chebyshev(size, origin):
    tiles = np.arange(size * size)
    return np.maximum(np.abs(tiles % size - origin % size), np.abs(tiles // size - origin // size))


def _resource_population_score(resources):
    counts = Counter(map(int, np.asarray(resources).flat))
    return sum(
        max(
            0.0,
            POPULATION_MULTIPLIER * count * RESOURCE_POPULATION.get(kind, 0.0)
            - RESOURCE_TECH_COST.get(kind, 100.0),
        )
        for kind, count in counts.items()
        if kind
    )


def _connected_start_land(terrain, size, capital):
    passable = np.isin(terrain, (3, 5))
    seen = {int(capital)}
    frontier = [int(capital)]
    while frontier:
        tile = frontier.pop()
        x, y = tile % size, tile // size
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nx, ny = x + dx, y + dy
                neighbor = ny * size + nx
                if (
                    (dx or dy)
                    and 0 <= nx < size
                    and 0 <= ny < size
                    and passable[neighbor]
                    and neighbor not in seen
                ):
                    seen.add(neighbor)
                    frontier.append(neighbor)
    return float(len(seen))


def _path_costs(terrain, structure, capitals, size, origin):
    """Early-expansion path proxy using the generator's terrain/city movement costs."""
    infinity = np.iinfo(np.int32).max
    costs = np.full(terrain.size, infinity, dtype=np.int64)
    costs[origin] = 0
    queue = [(0, int(origin))]
    capital_set = set(map(int, capitals))
    while queue:
        cost, tile = heapq.heappop(queue)
        if cost != costs[tile]:
            continue
        x, y = tile % size, tile // size
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nx, ny = x + dx, y + dy
                if not (dx or dy) or not (0 <= nx < size and 0 <= ny < size):
                    continue
                neighbor = ny * size + nx
                if terrain[neighbor] == 4:
                    step = 4
                elif terrain[neighbor] not in (1, 2):
                    step = 1
                elif terrain[tile] in (1, 2):
                    step = 4
                elif structure[tile] != 1:
                    step = 1000
                elif tile in capital_set:
                    step = 8
                else:
                    step = 16
                candidate = cost + step
                if candidate < costs[neighbor]:
                    costs[neighbor] = candidate
                    heapq.heappush(queue, (candidate, neighbor))
    return costs.astype(np.float64)


def _territory_metrics(terrain, structure, resource, capitals, size):
    paths = np.stack(
        [
            _path_costs(terrain, structure, capitals, size, int(capitals[0])),
            _path_costs(terrain, structure, capitals, size, int(capitals[1])),
        ]
    )
    shares = np.stack(
        [
            (paths[0] < paths[1]).astype(float) + 0.5 * (paths[0] == paths[1]),
            (paths[1] < paths[0]).astype(float) + 0.5 * (paths[0] == paths[1]),
        ]
    )
    reach = size * 0.8 - 3.0
    result = []
    for seat in range(2):
        fraction = np.clip((paths[seat] - 3.0) / reach, 0.0, 1.0)
        score = np.full(terrain.size, 0.1)
        city = structure == 1
        ruin = structure == 2
        score[city] = 100.1 - 90.0 * fraction[city]
        score[city & (paths[seat] == 4)] += 20.0
        score[city & (paths[seat] == 3)] += 40.0
        score[ruin] = 5.1 - 3.0 * fraction[ruin]
        score[ruin & (paths[seat] < 5)] += 5.0
        land = np.isin(terrain, (3, 4, 5, 6))
        score[land] += 1.5 - fraction[land]
        weights = shares[seat]
        result.append(
            {
                "path_territory_score": float(np.sum(weights * score)),
                "path_territory_tiles": float(weights.sum()),
                "path_territory_villages": float(np.sum(weights[city])),
                "path_territory_ruins": float(np.sum(weights[ruin])),
                "path_territory_resource_population": float(
                    np.sum(
                        weights
                        * np.asarray(
                            [RESOURCE_POPULATION.get(int(value), 0.0) for value in resource]
                        )
                    )
                ),
                "mean_village_path_cost": float(paths[seat, city].mean()),
            }
        )
    return result


def extract_features(layout):
    """Return seat-equivariant opening-layout features and their stable names."""
    arrays, size = _validated_layout(layout)
    terrain, structure, resource, capitals = (
        arrays["terrain"],
        arrays["structure"],
        arrays["resource"],
        arrays["capitals"],
    )
    villages = np.flatnonzero(structure == 1)
    villages = villages[~np.isin(villages, capitals)]
    ruins = np.flatnonzero(structure == 2)
    village_quality = {}
    for village in villages:
        local = _chebyshev(size, int(village)) <= 1
        village_quality[int(village)] = 1.0 + _resource_population_score(resource[local])

    territory = _territory_metrics(terrain, structure, resource, capitals, size)

    seats = []
    for capital in map(int, capitals):
        distance = _chebyshev(size, capital)
        village_distances = distance[villages]
        ruin_distances = distance[ruins]
        ring_1 = distance <= 1
        ring_2 = distance <= 2
        metrics = {
            "starting_resource_population": _resource_population_score(resource[ring_1]),
            "resources_within_2": float(np.count_nonzero(resource[ring_2])),
            "nearest_village_distance": float(
                village_distances.min() if village_distances.size else size + 1
            ),
            "villages_within_2": float(np.count_nonzero(village_distances <= 2)),
            "villages_within_4": float(np.count_nonzero(village_distances <= 4)),
            "village_access_value": sum(
                village_quality[int(village)] * 0.5 ** max(int(distance[village]) - 1, 0)
                for village in villages
            ),
            "nearest_ruin_distance": float(
                ruin_distances.min() if ruin_distances.size else size + 1
            ),
            "ruins_within_4": float(np.count_nonzero(ruin_distances <= 4)),
            "ruin_access": float(sum(0.5 ** max(int(value) - 1, 0) for value in ruin_distances)),
            "reachable_start_land": _connected_start_land(terrain, size, capital),
            "water_within_2": float(np.count_nonzero(np.isin(terrain[ring_2], (1, 2)))),
            "mountains_within_2": float(np.count_nonzero(terrain[ring_2] == 4)),
            "forests_within_2": float(np.count_nonzero(terrain[ring_2] == 5)),
        }
        for kind, label in (
            (1, "animal"),
            (3, "fish"),
            (5, "metal"),
            (6, "fruit"),
            (8, "starfish"),
        ):
            metrics[f"{label}_within_2"] = float(np.count_nonzero((resource == kind) & ring_2))
            metrics[f"{label}_within_4"] = float(
                np.count_nonzero((resource == kind) & (distance <= 4))
            )
        metrics.update(territory[len(seats)])
        seats.append(metrics)

    values, names = [], []
    for name in seats[0]:
        values.extend((seats[0][name] - seats[1][name], seats[0][name] + seats[1][name]))
        names.extend((f"{name}_seat1_minus_seat2", f"{name}_total"))
    separation = float(_chebyshev(size, int(capitals[0]))[int(capitals[1])])
    proximity = 1.0 / (1.0 + separation)
    village_difference = seats[0]["village_access_value"] - seats[1]["village_access_value"]
    values.extend((separation, proximity, village_difference * proximity))
    names.extend(
        (
            "capital_distance_chebyshev",
            "opponent_proximity",
            "village_access_difference_x_opponent_proximity",
        )
    )
    return np.asarray(values, dtype=np.float64), names


def _softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=1, keepdims=True)


def fit_multinomial(features, counts, l2):
    """Fit map-equal multinomial logistic regression with unpenalized intercepts."""
    from scipy.optimize import minimize

    features = np.asarray(features, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    if features.ndim != 2 or counts.shape != (features.shape[0], len(CLASSES)):
        raise ValueError("Feature/count shapes do not describe three-class maps")
    if features.shape[0] < 2 or np.any(counts.sum(axis=1) <= 0) or l2 <= 0:
        raise ValueError("Training requires at least two labeled maps and positive L2")
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-12] = 1.0
    standardized = (features - mean) / scale
    targets = counts / counts.sum(axis=1, keepdims=True)
    rows, columns = standardized.shape

    def objective(flat):
        weights = flat[: columns * len(CLASSES)].reshape(columns, len(CLASSES))
        intercept = flat[columns * len(CLASSES) :]
        probabilities = _softmax(standardized @ weights + intercept)
        loss = -np.sum(targets * np.log(np.clip(probabilities, 1e-15, 1.0))) / rows
        loss += 0.5 * l2 * np.sum(weights * weights)
        difference = (probabilities - targets) / rows
        weight_gradient = standardized.T @ difference + l2 * weights
        intercept_gradient = difference.sum(axis=0)
        return loss, np.concatenate((weight_gradient.ravel(), intercept_gradient))

    initial = np.zeros(columns * len(CLASSES) + len(CLASSES), dtype=np.float64)
    result = minimize(objective, initial, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    if not result.success:
        raise RuntimeError(f"Logistic optimization failed: {result.message}")
    weights = result.x[: columns * len(CLASSES)].reshape(columns, len(CLASSES))
    intercept = result.x[columns * len(CLASSES) :]
    return {
        "mean": mean,
        "scale": scale,
        "weights": weights,
        "intercept": intercept,
        "iterations": int(result.nit),
    }


def _predict_matrix(fit, features):
    standardized = (np.asarray(features, dtype=np.float64) - fit["mean"]) / fit["scale"]
    return _softmax(standardized @ fit["weights"] + fit["intercept"])


def _metrics(counts, probabilities):
    counts = np.asarray(counts, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    targets = counts / counts.sum(axis=1, keepdims=True)
    log_loss = -np.mean(np.sum(targets * np.log(np.clip(probabilities, 1e-15, 1.0)), axis=1))
    brier = np.mean(
        1.0 + np.sum(probabilities**2, axis=1) - 2.0 * np.sum(targets * probabilities, axis=1)
    )
    expected_accuracy = np.mean(targets[np.arange(len(targets)), np.argmax(probabilities, axis=1)])
    fairness_error = (probabilities[:, 0] - probabilities[:, 1]) - (targets[:, 0] - targets[:, 1])
    return {
        "maps": len(counts),
        "games": int(counts.sum()),
        "log_loss": float(log_loss),
        "multiclass_brier": float(brier),
        "expected_accuracy": float(expected_accuracy),
        "fairness_rmse": float(np.sqrt(np.mean(fairness_error**2))),
        "mean_predicted": dict(zip(CLASSES, map(float, probabilities.mean(axis=0)), strict=True)),
        "mean_observed": dict(zip(CLASSES, map(float, targets.mean(axis=0)), strict=True)),
    }
