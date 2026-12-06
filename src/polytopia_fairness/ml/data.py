"""Read verified matches and encode their organizer-visible starting positions."""

import gzip
import hashlib
import io
import json
import random
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from zipfile import BadZipFile
from zlib import error as ZlibError

import numpy as np

from ..config import ROOT, Config
from ..storage import json_digest
from .features import (
    EXPANSION_SCALAR_NAMES,
    EXPANSION_SPATIAL_NAMES,
    MULTINOMIAL_SCALAR_NAMES,
    OPENING_SCALAR_NAMES,
    OPENING_SPATIAL_NAMES,
    PLAYER_NAMES,
    SPATIAL_NAMES,
    TECH_IDS,
    engineer_features,
)
from .model import OUTCOMES, PLAYER_FEATURES

DEFAULT_DB = ROOT / "data/fairness.sqlite3"
BUNDLED_CHECKOUT_DB = ROOT / "data/datasets/fairness.sqlite3"
FEATURE_CACHE_DIR = ROOT / "data/feature-cache"
RAW_FEATURE_SCHEMA = "bardur-observable-v1"
# Bump when the encoded inputs change so earlier cache entries stay isolated.
FEATURE_SCHEMA = "bardur-observable-v2"
EXPANSION_FEATURE_SCHEMA = "bardur-observable-v3"
OPENING_FEATURE_SCHEMA = "bardur-observable-v4"
MULTINOMIAL_FEATURE_SCHEMA = "bardur-observable-v5"
UPSTREAM_COMMIT = "03b8dd2680e2fbff716e1a14d9857e951b87f0ea"
TILE_CATEGORIES = {
    "tiles.terrain": (1, 2, 3, 4, 5, 6),
    "tiles.resource": tuple(range(1, 10)),
    "tiles.structure": (1, 2, 47),
    "tiles.capital": (1, 2),
    "tiles.owner": (1, 2),
    "units.owner": (1, 2),
    "units.kind": (2,),
}
RAW_BOARD_CHANNELS = (
    *(f"{field}={value}" for field, values in TILE_CATEGORIES.items() for value in values),
    "tiles.explored.seat_1",
    "tiles.explored.seat_2",
)
BOARD_CHANNELS = RAW_BOARD_CHANNELS + SPATIAL_NAMES
OPENING_CHANNELS = BOARD_CHANNELS + EXPANSION_SPATIAL_NAMES + OPENING_SPATIAL_NAMES
OPENING_PLAYER_NAMES = PLAYER_NAMES + EXPANSION_SCALAR_NAMES + OPENING_SCALAR_NAMES
FEATURE_NAMES = {
    RAW_FEATURE_SCHEMA: (RAW_BOARD_CHANNELS, PLAYER_FEATURES),
    FEATURE_SCHEMA: (BOARD_CHANNELS, PLAYER_NAMES),
    EXPANSION_FEATURE_SCHEMA: (
        BOARD_CHANNELS + EXPANSION_SPATIAL_NAMES, PLAYER_NAMES + EXPANSION_SCALAR_NAMES,
    ),
    OPENING_FEATURE_SCHEMA: (OPENING_CHANNELS, OPENING_PLAYER_NAMES),
    MULTINOMIAL_FEATURE_SCHEMA: (
        OPENING_CHANNELS, OPENING_PLAYER_NAMES + MULTINOMIAL_SCALAR_NAMES,
    ),
}


def seat_swap_channels(channels: tuple[str, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Channel permutation and sign flips needed to relabel physical seats."""
    pairs = (
        ("tiles.capital=1", "tiles.capital=2"),
        ("tiles.owner=1", "tiles.owner=2"),
        ("units.owner=1", "units.owner=2"),
        ("tiles.explored.seat_1", "tiles.explored.seat_2"),
        ("capital_1_steps", "capital_2_steps"),
        ("capital_1_turns", "capital_2_turns"),
        *((f"seat_1_{suffix}", f"seat_2_{suffix}") for suffix in (
            "nearest_village_turns", "nearest_ruin_turns", "reachable", "reachable_one_turn",
            "village_population_potential", "opening_objective_turns",
        )),
    )
    indexes = {name: index for index, name in enumerate(channels)}
    permutation = list(range(len(channels)))
    for first, second in pairs:
        if first in indexes:
            permutation[indexes[first]], permutation[indexes[second]] = (
                indexes[second], indexes[first]
            )
    signed = tuple(indexes[name] for name in ("capital_turn_difference", "expansion_advantage")
                   if name in indexes)
    return tuple(permutation), signed


def long_game_threshold(round_cap: int) -> int:
    return (round_cap + 1) // 2


@dataclass(frozen=True)
class MapExample:
    family: str
    board: np.ndarray
    players: np.ndarray
    first_mover: float
    outcome_counts: tuple[int, int, int]
    long_games: int | None = None


def encode_observable(
    snapshot, board_size: int, *, feature_schema: str = FEATURE_SCHEMA
) -> tuple[np.ndarray, np.ndarray, float]:
    """Encode a frozen Bardur start. Passing an NPZ path uses the feature cache."""
    if feature_schema not in FEATURE_NAMES:
        raise ValueError(f"Unknown feature schema: {feature_schema}")
    if isinstance(snapshot, (str, Path)):
        payload = Path(snapshot).read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        return _cached_encoding(payload, digest, board_size, feature_schema)

    tiles = board_size**2

    def field(name, shape):
        value = snapshot[name]
        if value.shape == (1, *shape):
            return value[0]
        if value.shape == shape:
            return value
        raise ValueError(f"Unexpected observable shape for {name}: {value.shape}")

    planes = []
    for name, categories in TILE_CATEGORIES.items():
        values = field(name, (tiles,))
        allowed = categories if name == "tiles.terrain" else (0, *categories)
        if not np.isin(values, allowed).all():
            raise ValueError(f"Unexpected observable category in {name}")
        planes.extend(values == value for value in categories)
    planes.extend(field("tiles.explored", (2, tiles)))
    board = np.asarray(planes, dtype=np.float32).reshape(-1, board_size, board_size)

    if feature_schema != RAW_FEATURE_SCHEMA:
        engineered = engineer_features(
            snapshot, include_expansion=feature_schema == EXPANSION_FEATURE_SCHEMA,
            include_opening=feature_schema == OPENING_FEATURE_SCHEMA,
            include_multinomial=feature_schema == MULTINOMIAL_FEATURE_SCHEMA,
        )
        board = np.concatenate((board, engineered.spatial), axis=0)
        return board, engineered.player_features, float(engineered.first_mover[0])

    mover = int(field("current_player", ()))
    if field("turn", ()) != 0 or mover not in (1, 2):
        raise ValueError("Expected a pre-action board and a 1-based moving seat")
    capitals = field("tiles.capital", (tiles,))
    if any(np.count_nonzero(capitals == seat) != 1 for seat in (1, 2)):
        raise ValueError("Expected one capital per seat")
    indices = [np.flatnonzero(capitals == seat)[0] for seat in (1, 2)]
    tech = field("players.tech", (2, 128))[:, TECH_IDS]
    # Generated starts have one uncontested capital per seat and no other income sources.
    economy = np.column_stack(
        (
            field("players.stars", (2,)) / 10,
            field("cities.level", (tiles,))[indices] / 5,
            field("cities.population", (tiles,))[indices] / 10,
            (field("cities.production", (tiles,))[indices] + 1) / 10,
        )
    )
    players = np.column_stack((tech, economy)).astype(np.float32)
    return board, players, 1.0 if mover == 1 else -1.0


def _read_cached_encoding(
    cache_file: Path, digest: str, board_size: int, feature_schema: str
) -> tuple[np.ndarray, np.ndarray, float] | None:
    channels, player_names = FEATURE_NAMES[feature_schema]
    try:
        with np.load(io.BytesIO(cache_file.read_bytes()), allow_pickle=False) as cached:
            board, players, mover = cached["board"], cached["players"], cached["first_mover"]
            if (
                cached["observable_sha256"].item() == digest
                and cached["feature_schema"].item() == feature_schema
                and board.shape == (len(channels), board_size, board_size)
                and players.shape == (2, len(player_names))
                and board.dtype == players.dtype == mover.dtype == np.float32
                and mover.shape == ()
                and mover.item() in (-1, 1)
                and np.isfinite(board).all()
                and np.isfinite(players).all()
            ):
                return board, players, float(mover)
    except (
        FileNotFoundError,
        PermissionError,
        BadZipFile,
        EOFError,
        KeyError,
        TypeError,
        ValueError,
        ZlibError,
    ):
        # Cache entries are derived data. Rebuild a missing or unreadable entry.
        pass
    return None


def _cached_encoding(
    payload: bytes, digest: str, board_size: int, feature_schema: str
) -> tuple[np.ndarray, np.ndarray, float]:
    cache_file = FEATURE_CACHE_DIR / feature_schema / f"{digest}.npz"
    cached = _read_cached_encoding(cache_file, digest, board_size, feature_schema)
    if cached is not None:
        return cached

    with np.load(io.BytesIO(payload), allow_pickle=False) as snapshot:
        board, players, mover = encode_observable(
            snapshot, board_size, feature_schema=feature_schema
        )
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=cache_file.parent, suffix=".tmp", delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            np.savez_compressed(
                temporary,
                board=board,
                players=players,
                first_mover=np.float32(mover),
                observable_sha256=digest,
                feature_schema=feature_schema,
            )
        for delay in (0.01, 0.05, 0.1):
            try:
                temporary_path.replace(cache_file)
            except PermissionError:
                # Windows may lock the destination during a concurrent read or publish.
                sleep(delay)
                cached = _read_cached_encoding(cache_file, digest, board_size, feature_schema)
                if cached is not None:
                    break
            else:
                break
        else:
            temporary_path.replace(cache_file)
    finally:
        temporary_path.unlink(missing_ok=True)
    return board, players, mover


def load_examples(
    path: Path, config_id: str | None = None, *, feature_schema: str = FEATURE_SCHEMA,
    game_length_auxiliary: bool = False,
) -> tuple[str, Config, list[MapExample]]:
    """Read one frozen experiment in a single read-only SQLite transaction."""
    if feature_schema not in FEATURE_NAMES:
        raise ValueError(f"Unknown feature schema: {feature_schema}")
    if not path.is_file():
        raise FileNotFoundError(f"Training database not found: {path}")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        if db.execute("SELECT schema_version FROM dataset_info").fetchall() != [(1,)]:
            raise ValueError("Training requires fairness database schema version 1")
        configs = dict(db.execute("SELECT config_id, config_json FROM configs"))
        if config_id is None:
            if len(configs) != 1:
                raise ValueError("Expected one configuration. Select one with --config-id.")
            config_id = next(iter(configs))
        if config_id not in configs:
            raise ValueError(f"Configuration not found: {config_id}")
        config = Config(**json.loads(configs[config_id]))
        config.validate()
        if config.upstream_commit != UPSTREAM_COMMIT or json_digest(config.as_dict()) != config_id:
            raise ValueError("The stored configuration does not match the encoder's pinned rules")

        lengths = {}
        if game_length_auxiliary:
            lengths = {
                (family, map_id): (total, long_games)
                for family, map_id, total, long_games in db.execute(
                    """SELECT layout_family_id, ordered_map_id, COUNT(*),
                              SUM(rounds_completed >= ?)
                       FROM games WHERE config_id = ? GROUP BY layout_family_id, ordered_map_id""",
                    (long_game_threshold(config.round_cap), config_id),
                )
            }
        rows = db.execute(
            """SELECT labels.layout_family_id, labels.ordered_map_id, labels.games,
                      labels.seat_1_wins, labels.seat_2_wins, labels.draws, maps.observable_sha256,
                      artifacts.raw_bytes, artifacts.data
               FROM map_labels AS labels
               JOIN maps USING (config_id, ordered_map_id)
               JOIN artifacts ON artifacts.sha256 = maps.observable_sha256
               WHERE labels.config_id = ?
               ORDER BY labels.layout_family_id, labels.ordered_map_id""",
            (config_id,),
        )
        examples = []
        for family, map_id, games, seat_1, seat_2, draws, digest, length, blob in rows:
            counts = (seat_1, seat_2, draws)
            if games < 1 or games != sum(counts):
                raise ValueError(f"Invalid outcome counts for family {family}")
            payload = gzip.decompress(blob)
            if len(payload) != length or hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError(f"Observable artifact checksum mismatch: {digest}")
            board, players, mover = _cached_encoding(
                payload, digest, config.board_size, feature_schema
            )
            long_games = None
            if game_length_auxiliary:
                total, long_games = lengths.get((family, map_id), (0, 0))
                if total != games or not draws <= long_games <= games:
                    raise ValueError(f"Invalid game-length counts for family {family}")
            examples.append(MapExample(family, board, players, mover, counts, long_games))
    if not examples:
        raise ValueError(f"No completed games for configuration {config_id}")
    return config_id, config, examples


def split_examples(examples: list[MapExample], seed: int) -> dict[str, list[MapExample]]:
    """Reserve about 15% of layout families for each held-out split when possible."""
    families = sorted({example.family for example in examples})
    random.Random(seed).shuffle(families)
    holdout = max(1, round(len(families) * 0.15))
    test = set(families[:holdout]) if len(families) >= 3 else set()
    validation = set(families[len(test) : len(test) + holdout]) if len(families) >= 2 else set()
    held_out = test | validation
    return {
        "train": [example for example in examples if example.family not in held_out],
        "validation": [example for example in examples if example.family in validation],
        "test": [example for example in examples if example.family in test],
    }


def validation_folds(
    examples: list[MapExample], folds: int, seed: int
) -> list[tuple[list[MapExample], list[MapExample]]]:
    """Rotate whole layout families through validation, capping k at the family count."""
    if folds < 2:
        raise ValueError("Cross-validation requires at least two requested folds")
    families = sorted({example.family for example in examples})
    if len(families) < 2:
        return []
    random.Random(seed).shuffle(families)
    folds = min(folds, len(families))
    result = []
    for index in range(folds):
        validation = set(families[index::folds])
        result.append((
            [example for example in examples if example.family not in validation],
            [example for example in examples if example.family in validation],
        ))
    return result


def describe_split(examples: list[MapExample]) -> dict:
    counts = [sum(example.outcome_counts[index] for example in examples) for index in range(3)]
    return {
        "layout_families": sorted({example.family for example in examples}),
        "maps": len(examples),
        "games": sum(counts),
        "outcomes": dict(zip(OUTCOMES, counts, strict=True)),
    }
