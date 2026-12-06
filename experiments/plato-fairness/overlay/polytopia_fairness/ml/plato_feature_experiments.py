"""Ridge logistic feature ablations and compact opening summaries for Plato maps."""

import numpy as np
from scipy.ndimage import maximum_filter

from .data import EXPANSION_FEATURE_SCHEMA, FEATURE_NAMES
from .features import FIELD, FOREST, MOUNTAIN
from .model import PLAYER_FEATURES
from .plato_logistic_experiments import LogisticDesign, logistic_designs

_COMPACT = {
    "first_mover",
    "capital_distance_chebyshev",
    "start_immediately_usable_resources",
    "start_first_capital_upgrade_cost",
    "start_reachable_land_fraction",
    "start_nearest_village_turns",
    "start_villages_closer_to_seat",
    "discounted_closer_villages",
    "discounted_contested_villages",
    "discounted_village_population",
    "discounted_ruins",
}
_GEOGRAPHY = {
    "reachable_start_land",
    "water_within_2",
    "mountains_within_2",
    "forests_within_2",
    "path_territory_tiles",
    "capital_distance_chebyshev",
    "opponent_proximity",
    "start_reachable_land_fraction",
    "start_capital_separation_steps",
}
_ECONOMY = {
    "starting_resource_population",
    "resources_within_2",
    "path_territory_resource_population",
    "start_immediately_usable_resources",
    "start_first_capital_upgrade_cost",
    *(f"start_{name}" for name in PLAYER_FEATURES),
    *(f"{name}_within_{radius}" for name in ("animal", "fish", "metal", "fruit", "starfish")
      for radius in (2, 4)),
}
_EXPANSION = {
    "nearest_village_distance",
    "villages_within_2",
    "villages_within_4",
    "village_access_value",
    "nearest_ruin_distance",
    "ruins_within_4",
    "ruin_access",
    "path_territory_score",
    "path_territory_villages",
    "path_territory_ruins",
    "mean_village_path_cost",
    "start_nearest_village_turns",
    "start_mean_reachable_village_turns",
    "start_villages_within_3_turns",
    "start_villages_within_5_turns",
    "start_villages_closer_to_seat",
    "start_clear_villages_within_5_turns",
    "start_contested_villages_within_5_turns",
    "start_nearest_two_population_village_turns",
    "start_best_village_population_within_5_turns",
    "villages_within_2_turns",
    "discounted_villages",
    "discounted_closer_villages",
    "discounted_contested_villages",
    "discounted_village_population",
    "discounted_ruins",
}
_GROUPS = {
    "expansion": _EXPANSION,
    "economy": _ECONOMY,
    "geometry": _GEOGRAPHY,
}
_INTERACTION_GROUPS = {
    "village_access_difference_x_opponent_proximity": ("expansion", "geometry"),
    "first_mover_x_opponent_proximity": ("geometry",),
    "first_mover_x_contested_villages": ("expansion",),
    "discounted_closer_villages_x_opponent_proximity": ("expansion", "geometry"),
    "absolute_discounted_villages_gap": ("expansion",),
    "absolute_discounted_closer_villages_gap": ("expansion",),
    "absolute_discounted_village_population_gap": ("expansion",),
    "absolute_start_first_capital_upgrade_cost_gap": ("economy",),
}


def _base_name(name):
    return name.removesuffix("_seat1_minus_seat2").removesuffix("_total")


def feature_group(name):
    """Classify one rich input column for an interpretable block refit."""
    if name == "first_mover":
        return "first_mover"
    if name in _INTERACTION_GROUPS:
        return "interactions"
    for group, features in _GROUPS.items():
        if _base_name(name) in features:
            return group
    raise ValueError(f"Unclassified rich logistic feature {name}")


def _subset(design, keep):
    mask = np.asarray(keep, dtype=bool)
    names = tuple(name for name, selected in zip(design.feature_names, mask, strict=True)
                  if selected)
    return LogisticDesign(design.features[:, mask], names, design.signs[mask])


def _route_features(archive):
    """Find early opportunities with an uncontested arrival margin on the starting board."""
    board_names, _ = FEATURE_NAMES[EXPANSION_FEATURE_SCHEMA]
    boards = archive["boards"]
    height, width = boards.shape[-2:]

    def planes(*names):
        return boards[:, [board_names.index(name) for name in names]].reshape(
            len(boards), len(names), height * width
        )

    capitals = planes("tiles.capital=1", "tiles.capital=2") > 0
    villages = (planes("tiles.structure=1") > 0) & ~capitals.any(axis=1, keepdims=True)
    reachable = planes("seat_1_reachable", "seat_2_reachable") > 0
    scaled_turns = planes("capital_1_turns", "capital_2_turns")
    turns = np.where(reachable, np.rint(scaled_turns * (width - 1)), np.inf)
    population = planes(
        "seat_1_village_population_potential", "seat_2_village_population_potential"
    )
    # A clear arrival is at least two turns ahead of the opponent or unreachable for them.
    clear = villages & reachable & (turns + 1 < turns[:, ::-1])
    absent = 7
    clear_turns = np.minimum(np.where(clear, turns, absent), absent)
    productive_turns = np.where(population >= 0.2, clear_turns, absent)
    second_own = np.partition(clear_turns, 1, axis=2)[:, :, 1]

    tiles = np.arange(height * width)
    origin = np.argmax(capitals, axis=2)[..., None]
    dx = np.sign(tiles % width - origin % width)
    dy = np.sign(tiles // width - origin // width)
    # Relative directions are permuted by square-board rotations and reflections.
    direction = 3 * (dy + 1) + dx + 1
    early = clear & (turns <= 5)
    approach_count = sum(
        np.any(early & (direction == bearing), axis=2) for bearing in range(9) if bearing != 4
    )
    return {
        "opening_first_clear_productive_village": np.min(productive_turns, axis=2),
        "opening_second_clear_village": second_own,
        "opening_clear_village_directions": approach_count,
    }


def _with_race_pressure(rich, archive):
    """Add productive village races and nearby pressure from starting-unit travel times."""
    board_names, _ = FEATURE_NAMES[EXPANSION_FEATURE_SCHEMA]
    boards = archive["boards"]
    height, width = boards.shape[-2:]

    def planes(*names):
        return boards[:, [board_names.index(name) for name in names]].reshape(
            len(boards), len(names), height * width
        )

    capitals = planes("tiles.capital=1", "tiles.capital=2") > 0
    villages = (planes("tiles.structure=1") > 0) & ~capitals.any(axis=1, keepdims=True)
    reachable = planes("seat_1_reachable", "seat_2_reachable") > 0
    turns = np.rint(planes("capital_1_turns", "capital_2_turns") * (width - 1))
    turns = np.where(reachable, turns, height * width)
    other_turns = turns[:, ::-1]
    population = planes("seat_1_village_population_potential",
                        "seat_2_village_population_potential") * 10
    value = population * np.exp2(-np.maximum(turns - 1, 0))
    early = villages & (turns <= 5)
    narrow_lead = early & (turns + 1 == other_turns)
    clear = early & (turns + 1 < other_turns)
    tie = early & (turns == other_turns)

    tiles = np.arange(height * width)
    defender = np.argmax(capitals[:, ::-1], axis=2)[..., None]
    distance = np.maximum(abs(tiles % width - defender % width),
                          abs(tiles // width - defender // width))
    near_enemy = (distance >= 1) & (distance <= 2)
    defenders_reach = (other_turns < height * width) & (turns <= other_turns + 1)
    approach = near_enemy & (turns <= 4) & defenders_reach
    pressure = (np.exp2(-np.maximum(turns - 1, 0)) * approach).sum(axis=2)

    design = _with_seat_features(rich, {
        "opening_productive_villages_narrow_lead": (value * narrow_lead).sum(axis=2),
        "opening_early_capital_approach": pressure,
    })
    tied_value = (value * tie).sum(axis=2).mean(axis=1)
    fallback_value = (value * clear).sum(axis=(1, 2))
    mover = np.asarray(archive["movers"]).reshape(-1)
    return LogisticDesign(
        np.column_stack((design.features, mover * tied_value,
                         mover * tied_value / (1 + fallback_value))),
        design.feature_names + ("opening_tied_village_initiative",
                                "opening_tied_village_initiative_without_fallback"),
        np.concatenate((design.signs, [-1, -1])),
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
    lowland = planes(f"tiles.terrain={FIELD}", f"tiles.terrain={FOREST}").any(
        axis=1, keepdims=True
    )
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


def _with_tech_unlock(rich, archive):
    """Add the reachable village upgrade potential of buying one early technology."""
    board_names, _ = FEATURE_NAMES[EXPANSION_FEATURE_SCHEMA]
    boards = archive["boards"]
    height, width = boards.shape[-2:]

    def plane(name):
        return boards[:, board_names.index(name)] > 0

    empty_neutral = ~np.logical_or.reduce([
        plane(name) for name in board_names if name.startswith(("tiles.owner=", "tiles.structure="))
    ])

    def nearby_resource(resource):
        padded = np.pad(plane(f"tiles.resource={resource}") & empty_neutral,
                        ((0, 0), (1, 1), (1, 1)))
        return sum(padded[:, dy:dy + height, dx:dx + width]
                   for dy in range(3) for dx in range(3) if (dy, dx) != (1, 1))

    animals, fish, fruit = (nearby_resource(resource) for resource in (1, 3, 6))
    villages = plane("tiles.structure=1") & ~plane("tiles.capital=1") & ~plane("tiles.capital=2")
    possible = villages & (animals < 2)
    fish_unlock = possible & (animals + fish >= 2)
    fruit_unlock = possible & (animals + fruit >= 2)

    times = np.stack([boards[:, board_names.index(f"capital_{seat}_turns")]
                      for seat in (1, 2)], axis=1) * (width - 1)
    turns = np.rint(times)
    early = (turns >= 1) & (turns <= 5)
    discount = np.exp2(-np.maximum(turns - 1, 0)) * early
    best = np.maximum((discount * fish_unlock[:, None]).sum(axis=(2, 3)),
                      (discount * fruit_unlock[:, None]).sum(axis=(2, 3)))
    return _with_seat_features(rich, {"opening_single_tech_upgrade_opportunities": best})


def _with_routes(design, archive):
    return _with_seat_features(design, _route_features(archive))


def additive_feature_designs(archive, rich):
    """Append small feature bundles independently to the same rich ridge baseline."""
    variants = {
        "logistic-rich-plus-routes": _with_routes(rich, archive),
        "logistic-rich-plus-chains": _with_seat_features(rich, _chain_features(archive)),
        "logistic-rich-plus-race-pressure": _with_race_pressure(rich, archive),
        "logistic-rich-plus-tech-unlock": _with_tech_unlock(rich, archive),
    }
    width = rich.features.shape[1]
    extra_names = tuple(name for design in variants.values() for name in design.feature_names[width:])
    extra_columns = (design.features[:, width:] for design in variants.values())
    combined = LogisticDesign(
        np.column_stack((rich.features, *extra_columns)),
        rich.feature_names + extra_names,
        np.concatenate((rich.signs, *(design.signs[width:] for design in variants.values()))),
    )
    return {**variants, "logistic-rich-plus-all": combined}


def feature_designs(archive, feature_names):
    """Return unchanged comparison baselines and the prespecified feature-only variants."""
    originals = logistic_designs(archive, feature_names)
    rich = originals["logistic-rich"]
    groups = [feature_group(name) for name in rich.feature_names]
    variants = {name: originals[name] for name in ("logistic-baseline", "logistic-rich")}
    for drop in ("expansion", "economy", "geometry", "interactions"):
        keep = [group != drop and drop not in _INTERACTION_GROUPS.get(name, ())
                for name, group in zip(rich.feature_names, groups, strict=True)]
        variants[f"logistic-rich-minus-{drop}"] = _subset(rich, keep)

    expansion = [
        group in {"expansion", "first_mover"}
        or _INTERACTION_GROUPS.get(name) == ("expansion",)
        for name, group in zip(rich.feature_names, groups, strict=True)
    ]
    variants["logistic-expansion-only"] = _subset(rich, expansion)

    compact = _subset(rich, [_base_name(name) in _COMPACT for name in rich.feature_names])
    variants["logistic-compact"] = compact
    variants["logistic-compact-routes"] = _with_routes(compact, archive)
    return variants
