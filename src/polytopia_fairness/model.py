"""Train and use an interpretable multinomial logistic map-fairness baseline."""

import argparse
import heapq
import json
import math
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .config import ROOT
from .dataset import DEFAULT_DB, connect, load_layout
from .storage import file_digest, write_json

CLASSES = ("seat_1_win", "seat_2_win", "draw")
DEFAULT_MODEL = ROOT / "data/models/logistic-v2.json"
POPULATION_MULTIPLIER = 5.0
# Initial Bardur technology cost and population unlocked by one resource. Hunting is
# already known. The other costs are the opening costs along the shortest tech path.
RESOURCE_TECH_COST = {1: 0.0, 2: 5.0, 3: 5.0, 5: 11.0, 6: 5.0, 8: 18.0, 9: 5.0}
RESOURCE_POPULATION = {1: 1.0, 2: 2.0, 3: 1.0, 5: 2.0, 6: 1.0, 8: 0.0, 9: 1.0}
PROXIMITY_RESOURCES = ((1, "animal"), (3, "fish"), (5, "metal"), (6, "fruit"), (8, "starfish"))
SEAT_FEATURE_NAMES = (
    "starting_resource_population",
    "resources_within_2",
    "nearest_village_distance",
    "villages_within_2",
    "villages_within_4",
    "village_access_value",
    "nearest_ruin_distance",
    "ruins_within_4",
    "ruin_access",
    "reachable_start_land",
    "water_within_2",
    "mountains_within_2",
    "forests_within_2",
    *(f"{label}_within_{radius}" for _, label in PROXIMITY_RESOURCES for radius in (2, 4)),
    "path_territory_score",
    "path_territory_tiles",
    "path_territory_villages",
    "path_territory_ruins",
    "path_territory_resource_population",
    "mean_village_path_cost",
)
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


def opening_layout_metrics(layout):
    """Return opening metrics for the ordered seats and their capital separation."""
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
        for kind, label in PROXIMITY_RESOURCES:
            metrics[f"{label}_within_2"] = float(np.count_nonzero((resource == kind) & ring_2))
            metrics[f"{label}_within_4"] = float(
                np.count_nonzero((resource == kind) & (distance <= 4))
            )
        metrics.update(territory[len(seats)])
        seats.append(metrics)

    separation = float(_chebyshev(size, int(capitals[0]))[int(capitals[1])])
    return seats, separation


def extract_features(layout):
    """Return seat-equivariant opening-layout features and their stable names."""
    seats, separation = opening_layout_metrics(layout)
    values, names = [], []
    for name in SEAT_FEATURE_NAMES:
        values.extend((seats[0][name] - seats[1][name], seats[0][name] + seats[1][name]))
        names.extend((f"{name}_seat1_minus_seat2", f"{name}_total"))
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


def _paired_group_bootstrap(counts, model, baseline, families, seed, resamples=10_000):
    counts = np.asarray(counts, dtype=np.float64)
    targets = counts / counts.sum(axis=1, keepdims=True)
    model = np.asarray(model, dtype=np.float64)
    baseline = np.asarray(baseline, dtype=np.float64)
    model_log_loss = -np.sum(targets * np.log(np.clip(model, 1e-15, 1.0)), axis=1)
    baseline_log_loss = -np.sum(targets * np.log(np.clip(baseline, 1e-15, 1.0)), axis=1)
    model_brier = 1.0 + np.sum(model**2, axis=1) - 2.0 * np.sum(targets * model, axis=1)
    baseline_brier = 1.0 + np.sum(baseline**2, axis=1) - 2.0 * np.sum(targets * baseline, axis=1)
    unique = sorted(set(families))
    log_loss_gain, brier_gain = [], []
    for family in unique:
        mask = np.asarray([value == family for value in families])
        log_loss_gain.append(float(np.mean(baseline_log_loss[mask] - model_log_loss[mask])))
        brier_gain.append(float(np.mean(baseline_brier[mask] - model_brier[mask])))
    log_loss_gain = np.asarray(log_loss_gain)
    brier_gain = np.asarray(brier_gain)
    draws = np.random.default_rng(seed).integers(0, len(unique), size=(resamples, len(unique)))

    def summary(values):
        samples = values[draws].mean(axis=1)
        low, high = np.quantile(samples, (0.025, 0.975))
        return {"observed": float(values.mean()), "interval_95": [float(low), float(high)]}

    return {
        "resamples": resamples,
        "seed": seed,
        "layout_families": len(unique),
        "positive_means_logistic_is_better": True,
        "log_loss_gain": summary(log_loss_gain),
        "brier_gain": summary(brier_gain),
    }


def _cross_validate(features, counts, families, seed, folds=5):
    unique = np.asarray(sorted(set(families)), dtype=object)
    if len(unique) < 10:
        raise ValueError("At least ten layout families are required for grouped cross-validation")
    np.random.default_rng(seed).shuffle(unique)
    assignment = {str(family): index % folds for index, family in enumerate(unique)}
    row_folds = np.asarray([assignment[family] for family in families])
    candidates, predictions = [], {}
    baseline = np.zeros_like(counts, dtype=np.float64)
    for fold in range(folds):
        training = row_folds != fold
        held_out = ~training
        prior_counts = counts[training].sum(axis=0)
        prior = (prior_counts + 1.0) / (prior_counts.sum() + len(CLASSES))
        baseline[held_out] = prior
    for l2 in L2_GRID:
        out_of_fold = np.zeros_like(counts, dtype=np.float64)
        iterations = []
        for fold in range(folds):
            training = row_folds != fold
            held_out = ~training
            fit = fit_multinomial(features[training], counts[training], l2)
            iterations.append(fit["iterations"])
            out_of_fold[held_out] = _predict_matrix(fit, features[held_out])
        candidates.append(
            {
                "l2": l2,
                "out_of_fold": _metrics(counts, out_of_fold),
                "fit_iterations": iterations,
            }
        )
        predictions[l2] = out_of_fold
    selected = min(candidates, key=lambda value: (value["out_of_fold"]["log_loss"], value["l2"]))
    return {
        "folds": folds,
        "seed": seed,
        "family_fold": assignment,
        "candidates": candidates,
        "selected_l2": selected["l2"],
        "selected_predictions": predictions[selected["l2"]],
        "baseline_predictions": baseline,
    }


def _load_training_data(database_path, config_id=None):
    with closing(connect(database_path)) as database:
        configurations = [row[0] for row in database.execute("SELECT config_id FROM configs")]
        if config_id is None:
            if len(configurations) != 1:
                raise ValueError("Choose --config-id when the dataset has multiple configurations")
            config_id = configurations[0]
        if config_id not in configurations:
            raise ValueError("Unknown configuration ID")
        rows = database.execute(
            """SELECT ordered_map_id, layout_family_id, seat_1_wins, seat_2_wins, draws
               FROM map_labels WHERE config_id=? ORDER BY ordered_map_id""",
            (config_id,),
        ).fetchall()
        features, names = [], None
        for map_id, _, *_ in rows:
            vector, current_names = extract_features(load_layout(database, config_id, map_id))
            if names is None:
                names = current_names
            elif names != current_names:
                raise ValueError("Feature schema changed between maps")
            features.append(vector)
    if not rows:
        raise ValueError("No labeled maps found for the selected configuration")
    return {
        "config_id": config_id,
        "map_ids": [row[0] for row in rows],
        "families": [row[1] for row in rows],
        "counts": np.asarray([row[2:] for row in rows], dtype=np.float64),
        "features": np.asarray(features, dtype=np.float64),
        "feature_names": names,
    }


def train(database_path=DEFAULT_DB, output=DEFAULT_MODEL, *, seed=20261130, config_id=None):
    data = _load_training_data(database_path, config_id)
    cross_validation = _cross_validate(data["features"], data["counts"], data["families"], seed)
    fit = fit_multinomial(data["features"], data["counts"], cross_validation["selected_l2"])
    training_counts = data["counts"].sum(axis=0)
    prior = (training_counts + 1.0) / (training_counts.sum() + len(CLASSES))
    raw_coefficients = fit["weights"] / fit["scale"][:, None]
    artifact = {
        "schema": "polytopia-logistic-baseline-v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "database": {
            "path": str(Path(database_path).resolve()),
            "sha256": file_digest(Path(database_path)),
            "config_id": data["config_id"],
            "maps": len(data["map_ids"]),
            "games": int(data["counts"].sum()),
        },
        "classes": list(CLASSES),
        "feature_spec": {
            "population_multiplier": POPULATION_MULTIPLIER,
            "resource_tech_cost": RESOURCE_TECH_COST,
            "resource_population": RESOURCE_POPULATION,
            "distance": "Chebyshev grid proxy",
            "access_decay": "0.5 ** max(distance - 1, 0)",
        },
        "feature_names": data["feature_names"],
        "cross_validation": {
            "seed": cross_validation["seed"],
            "folds": cross_validation["folds"],
            "family_fold": cross_validation["family_fold"],
        },
        "selection": {
            "candidates": cross_validation["candidates"],
            "selected_l2": cross_validation["selected_l2"],
            "criterion": "lowest grouped out-of-fold log loss",
        },
        "fit": {
            "mean": fit["mean"].tolist(),
            "scale": fit["scale"].tolist(),
            "weights": fit["weights"].tolist(),
            "intercept": fit["intercept"].tolist(),
            "raw_feature_coefficients": raw_coefficients.tolist(),
            "iterations": fit["iterations"],
            "trained_maps": len(data["map_ids"]),
        },
        "evaluation": {
            "constant_prior": dict(zip(CLASSES, map(float, prior), strict=True)),
            "constant_out_of_fold": _metrics(
                data["counts"], cross_validation["baseline_predictions"]
            ),
            "logistic_out_of_fold": _metrics(
                data["counts"], cross_validation["selected_predictions"]
            ),
            "paired_family_bootstrap": _paired_group_bootstrap(
                data["counts"],
                cross_validation["selected_predictions"],
                cross_validation["baseline_predictions"],
                data["families"],
                seed + 1,
            ),
        },
    }
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, artifact)
    return artifact


def load_model(path=DEFAULT_MODEL):
    artifact = json.loads(Path(path).read_text())
    if artifact.get("schema") != "polytopia-logistic-baseline-v1":
        raise ValueError("Unsupported model artifact")
    if artifact.get("classes") != list(CLASSES):
        raise ValueError("Model class order differs from this scorer")
    return artifact


def score_layout(artifact, layout):
    vector, names = extract_features(layout)
    if names != artifact["feature_names"]:
        raise ValueError("Model and feature schema differ")
    stored = artifact["fit"]
    fit = {
        key: np.asarray(stored[key], dtype=np.float64)
        for key in ("mean", "scale", "weights", "intercept")
    }
    probabilities = _predict_matrix(fit, vector[None, :])[0]
    result = dict(zip(CLASSES, map(float, probabilities), strict=True))
    result["fairness"] = result["seat_1_win"] - result["seat_2_win"]
    return result


def audit_run(model_path, run, output=None, *, seed=20261132):
    model_path, run = Path(model_path).resolve(), Path(run).resolve()
    artifact = load_model(model_path)
    manifest_path, verification_path, journal_path = (
        run / "manifest.json",
        run / "verification.json",
        run / "games.jsonl",
    )
    manifest = json.loads(manifest_path.read_text())
    verification = json.loads(verification_path.read_text())
    if manifest.get("status") != "completed" or verification.get("status") != "verified":
        raise ValueError("Audit run must be completed and replay-verified")
    if manifest.get("config_id") != artifact["database"]["config_id"]:
        raise ValueError("Audit run configuration differs from the fitted model")
    records = [
        row
        for line in journal_path.read_text().splitlines()
        if (row := json.loads(line)).get("status") == "completed"
    ]
    if len(records) != verification.get("games"):
        raise ValueError("Verified game count differs from the completed journal")
    grouped = {}
    for row in records:
        counts = grouped.setdefault(row["ordered_map_id"], np.zeros(len(CLASSES), dtype=float))
        counts[CLASSES.index(row["outcome"])] += 1
    map_ids = sorted(grouped)
    probabilities = []
    for map_id in map_ids:
        probabilities.append(
            [
                score_layout(artifact, _read_layout(run / "maps" / map_id / "layout.npz"))[name]
                for name in CLASSES
            ]
        )
    counts = np.asarray([grouped[map_id] for map_id in map_ids])
    probabilities = np.asarray(probabilities)
    targets = counts / counts.sum(axis=1, keepdims=True)
    predicted = np.argmax(probabilities, axis=1)
    map_accuracy = targets[np.arange(len(targets)), predicted]
    draws = np.random.default_rng(seed).integers(
        0, len(map_accuracy), size=(10_000, len(map_accuracy))
    )
    interval = np.quantile(map_accuracy[draws].mean(axis=1), (0.025, 0.975))
    result = {
        "schema": "polytopia-logistic-audit-v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "model": {"path": str(model_path), "sha256": file_digest(model_path)},
        "run": {
            "path": str(run),
            "manifest_sha256": file_digest(manifest_path),
            "verification_sha256": file_digest(verification_path),
            "journal_sha256": file_digest(journal_path),
        },
        "metrics": _metrics(counts, probabilities),
        "accuracy_map_bootstrap": {
            "resamples": 10_000,
            "seed": seed,
            "interval_95": list(map(float, interval)),
        },
    }
    if output is not None:
        output = Path(output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        write_json(output, result)
    return result


def _read_layout(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train", help="Fit and evaluate a grouped logistic baseline")
    trainer.add_argument("--db", type=Path, default=DEFAULT_DB)
    trainer.add_argument("--out", type=Path, default=DEFAULT_MODEL)
    trainer.add_argument("--seed", type=int, default=20261130)
    trainer.add_argument("--config-id")
    scorer = commands.add_parser("score", help="Score one saved layout.npz without simulation")
    scorer.add_argument("layout", type=Path)
    scorer.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    auditor = commands.add_parser("audit-run", help="Evaluate a frozen model on a verified run")
    auditor.add_argument("run", type=Path)
    auditor.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    auditor.add_argument("--out", type=Path)
    auditor.add_argument("--seed", type=int, default=20261132)
    args = parser.parse_args()
    if args.command == "train":
        artifact = train(args.db, args.out, seed=args.seed, config_id=args.config_id)
        print(json.dumps(artifact["evaluation"], indent=2))
        print(f"Saved {Path(args.out).resolve()}")
    elif args.command == "score":
        result = score_layout(load_model(args.model), _read_layout(args.layout))
        print(json.dumps(result, indent=2))
    else:
        print(json.dumps(audit_run(args.model, args.run, args.out, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
