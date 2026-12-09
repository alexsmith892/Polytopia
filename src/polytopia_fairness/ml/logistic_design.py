"""Shared logistic designs for turn-zero map features."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter

from ..model import _predict_matrix, fit_multinomial
from .data import EXPANSION_FEATURE_SCHEMA, FEATURE_NAMES
from .features import FIELD, FOREST, MOUNTAIN

_SWAPPED_OUTCOMES = [1, 0, 2]


@dataclass(frozen=True)
class LogisticDesign:
    features: np.ndarray
    feature_names: tuple[str, ...]
    signs: np.ndarray
    factorized: bool = False

    def fit_rows(self, indices, counts, l2):
        features, labels = self.features[indices], np.asarray(counts)[indices]
        if self.factorized:
            return _fit_factorized(features, labels, self.signs, l2)
        return fit_multinomial(
            np.concatenate((features, features * self.signs)),
            np.concatenate((labels, labels[:, _SWAPPED_OUTCOMES])),
            l2,
        )

    def predict_rows(self, model, indices):
        features = self.features[indices]
        if self.factorized:
            return _predict_factorized(model, features, self.signs)
        regular = _predict_matrix(model, features)
        swapped = _predict_matrix(model, features * self.signs)[:, _SWAPPED_OUTCOMES]
        return (regular + swapped) * 0.5


def _opening_features(archive):
    """Summarize neutral objectives by arrival time, ownership potential, and value."""
    board_names, player_names = FEATURE_NAMES[EXPANSION_FEATURE_SCHEMA]
    boards = archive["boards"]
    players = archive["players"]
    if boards.shape[1] != len(board_names) or players.shape[1:] != (2, len(player_names)):
        raise ValueError("Rich logistic features require the prepared expansion schema")

    def planes(*names):
        return boards[:, [board_names.index(name) for name in names]]

    capitals = planes("tiles.capital=1", "tiles.capital=2").any(axis=1, keepdims=True)
    villages = (planes("tiles.structure=1") > 0) & ~capitals
    ruins = planes("tiles.structure=2") > 0
    reachable = planes("seat_1_reachable", "seat_2_reachable") > 0
    turns = np.rint(planes("capital_1_turns", "capital_2_turns") * (boards.shape[-1] - 1))
    population = planes(
        "seat_1_village_population_potential", "seat_2_village_population_potential"
    )
    contested = planes("contested_village") > 0
    advantage = planes("expansion_advantage") * np.array([1, -1])[None, :, None, None]
    # Half the expansion weight per extra turn. Unreachable villages receive zero weight.
    discount = np.exp2(-np.maximum(turns.astype(np.float64) - 1, 0)) * reachable

    tile_features = {
        "villages_within_2_turns": villages & reachable & (turns <= 2),
        "discounted_villages": discount * villages,
        "discounted_closer_villages": discount * villages * (advantage > 0),
        "discounted_contested_villages": discount * contested,
        "discounted_village_population": discount * villages * population,
        "discounted_ruins": discount * ruins,
    }
    features = {
        f"start_{name}": players[:, :, i].astype(np.float64) for i, name in enumerate(player_names)
    }
    features.update({name: plane.sum(axis=(-2, -1)) for name, plane in tile_features.items()})
    return features


def logistic_designs(archive, feature_names):
    """Build comparable designs directly from one prepared archive, with no labels read."""
    names = tuple(feature_names)
    baseline_features = np.asarray(archive["logistic_features"], dtype=np.float64)
    if baseline_features.ndim != 2 or baseline_features.shape[1] != len(names):
        raise ValueError("Prepared logistic features and names do not match")
    baseline_signs = np.array(
        [
            -1
            if name.endswith("_seat1_minus_seat2")
            or name
            in {
                "village_access_difference_x_opponent_proximity",
                "first_mover",
            }
            else 1
            for name in names
        ]
    )
    baseline = LogisticDesign(baseline_features, names, baseline_signs)

    differences, totals = {}, {}
    extra_signs = []
    for name, seats in _opening_features(archive).items():
        differences[name] = seats[:, 0] - seats[:, 1]
        totals[name] = seats[:, 0] + seats[:, 1]
    extra = {f"{name}_seat1_minus_seat2": value for name, value in differences.items()}
    extra_signs.extend([-1] * len(differences))
    extra.update({f"{name}_total": value for name, value in totals.items()})
    extra_signs.extend([1] * len(totals))

    proximity = baseline_features[:, names.index("opponent_proximity")]
    mover = baseline_features[:, names.index("first_mover")]
    extra.update(
        {
            "first_mover_x_opponent_proximity": mover * proximity,
            "first_mover_x_contested_villages": mover * totals["discounted_contested_villages"],
            "discounted_closer_villages_x_opponent_proximity": (
                differences["discounted_closer_villages"] * proximity
            ),
        }
    )
    extra_signs.extend([-1, -1, -1])
    for name in (
        "discounted_villages",
        "discounted_closer_villages",
        "discounted_village_population",
        "start_first_capital_upgrade_cost",
    ):
        extra[f"absolute_{name}_gap"] = np.abs(differences[name])
        extra_signs.append(1)

    features = np.column_stack((baseline_features, *extra.values()))
    rich_names = names + tuple(extra)
    rich_signs = np.concatenate((baseline_signs, extra_signs))
    return {
        "logistic-baseline": baseline,
        "logistic-rich": LogisticDesign(features, rich_names, rich_signs),
        "logistic-factorized": LogisticDesign(features, rich_names, rich_signs, factorized=True),
    }


def _fit_binary(features, positive, negative, l2, *, intercept):
    from scipy.optimize import minimize
    from scipy.special import expit

    rows, columns = features.shape
    initial = np.zeros(columns + int(intercept))
    if intercept:
        initial[-1] = np.log((positive.sum() + 0.5) / (negative.sum() + 0.5))
        if positive.sum() == 0 or negative.sum() == 0:
            return initial

    def objective(parameters):
        weights = parameters[:columns]
        logits = features @ weights + (parameters[-1] if intercept else 0.0)
        loss = np.mean(positive * np.logaddexp(0.0, -logits) + negative * np.logaddexp(0.0, logits))
        loss += 0.5 * l2 * (weights @ weights)
        residuals = ((positive + negative) * expit(logits) - positive) / rows
        gradient = features.T @ residuals + l2 * weights
        if intercept:
            gradient = np.append(gradient, residuals.sum())
        return loss, gradient

    fit = minimize(objective, initial, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    if not fit.success:
        raise RuntimeError(f"Factorized logistic optimization failed: {fit.message}")
    return fit.x


def _fit_factorized(features, counts, signs, l2):
    # Seat-odd variables must stay centered at zero to preserve exact relabeling.
    mean = np.where(signs > 0, features.mean(axis=0), 0.0)
    scale = np.sqrt(((features - mean) ** 2).mean(axis=0))
    scale[scale < 1e-12] = 1.0
    standardized = (features - mean) / scale
    seat_one, seat_two, draws = (counts / counts.sum(axis=1, keepdims=True)).T
    decisive = _fit_binary(standardized[:, signs < 0], seat_one, seat_two, l2, intercept=False)
    draw = _fit_binary(standardized[:, signs > 0], draws, seat_one + seat_two, l2, intercept=True)
    return {
        "mean": mean,
        "scale": scale,
        "decisive": decisive,
        "draw": draw,
    }


def _predict_factorized(model, features, signs):
    from scipy.special import expit

    standardized = (features - model["mean"]) / model["scale"]
    decisive_logit = standardized[:, signs < 0] @ model["decisive"]
    draw_logit = standardized[:, signs > 0] @ model["draw"][:-1] + model["draw"][-1]
    decisive, draw = expit(-draw_logit), expit(draw_logit)
    return np.column_stack(
        (
            decisive * expit(decisive_logit),
            decisive * expit(-decisive_logit),
            draw,
        )
    )


def _followon_links(villages, passable, *, horizon=4):
    """Find other villages within a few land steps by flooding from each village."""
    map_ids, ys, xs = np.nonzero(villages[:, 0])
    discounted_count = np.zeros(passable.shape, dtype=np.float32)
    nearest = np.full(passable.shape, np.inf, dtype=np.float32)
    if not len(map_ids):
        return discounted_count, nearest

    land = passable[map_ids]
    destinations = villages[map_ids]
    frontier = np.zeros_like(land)
    frontier[np.arange(len(map_ids)), :, ys, xs] = True
    frontier &= land
    visited = frontier.copy()
    weights = np.zeros(land.shape[:2], dtype=np.float32)
    steps_to_first = np.full_like(weights, np.inf)
    for step in range(1, horizon + 1):
        # The 3×3 filter is one compass step, including diagonals. Map and seat axes stay fixed.
        adjacent = maximum_filter(frontier, size=(1, 1, 3, 3), mode="constant")
        frontier = adjacent & land & ~visited
        visited |= frontier
        # Each other village is counted once, on its first reachable step.
        hits = (frontier & destinations).sum(axis=(-2, -1))
        weights += hits * 0.5 ** (step - 1)
        steps_to_first = np.minimum(steps_to_first, np.where(hits > 0, step, np.inf))
    discounted_count[map_ids, :, ys, xs] = weights
    nearest[map_ids, :, ys, xs] = steps_to_first
    return discounted_count, nearest


def _chain_features(archive):
    """Summarize terrain-aware village-to-village options reachable early in play."""
    board_names, player_names = FEATURE_NAMES[EXPANSION_FEATURE_SCHEMA]
    boards = archive["boards"]

    def planes(*names):
        return boards[:, [board_names.index(name) for name in names]]

    villages = (planes("tiles.structure=1") > 0) & ~planes(
        "tiles.capital=1", "tiles.capital=2", "tiles.owner=1", "tiles.owner=2"
    ).any(axis=1, keepdims=True)
    lowland = planes(f"tiles.terrain={FIELD}", f"tiles.terrain={FOREST}").any(axis=1, keepdims=True)
    climbing = archive["players"][:, :, player_names.index("climbing")] > 0
    mountains = planes(f"tiles.terrain={MOUNTAIN}") > 0
    passable = lowland | (mountains & climbing[..., None, None])
    followon_value, steps_to_second = _followon_links(villages, passable)

    reachable = planes("seat_1_reachable", "seat_2_reachable") > 0
    scaled_turns = planes("capital_1_turns", "capital_2_turns")
    turns = np.where(reachable, np.rint(scaled_turns * (boards.shape[-1] - 1)), np.inf)
    first_discount = np.exp2(-np.maximum(turns - 1, 0))
    onward_options = first_discount * followon_value
    earliest_chain = (turns + steps_to_second).min(axis=(-2, -1))
    return {
        "opening_discounted_followon_villages": onward_options.sum(axis=(-2, -1)),
        "opening_best_followon_hub": onward_options.max(axis=(-2, -1)),
        "opening_early_village_chain": np.exp2(-np.maximum(earliest_chain - 4, 0)),
    }


def _with_seat_features(design, new_features):
    features, names, signs = [], [], []
    for name, per_seat in new_features.items():
        features.extend((per_seat[:, 0] - per_seat[:, 1], per_seat.sum(axis=1)))
        names.extend((f"{name}_seat1_minus_seat2", f"{name}_total"))
        signs.extend((-1, 1))
    return LogisticDesign(
        np.column_stack((design.features, *features)),
        design.feature_names + tuple(names),
        np.concatenate((design.signs, signs)),
    )


def village_chain_design(archive, feature_names):
    rich = logistic_designs(archive, feature_names)["logistic-rich"]
    return _with_seat_features(rich, _chain_features(archive))
