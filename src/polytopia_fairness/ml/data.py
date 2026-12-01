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

import numpy as np

from ..config import ROOT, Config
from ..storage import json_digest
from .model import OUTCOMES, TECHNOLOGIES

DEFAULT_DB = ROOT / "data/fairness.sqlite3"
BUNDLED_CHECKOUT_DB = ROOT / "data/datasets/fairness.sqlite3"
FEATURE_SCHEMA = "bardur-observable-v1"
UPSTREAM_COMMIT = "03b8dd2680e2fbff716e1a14d9857e951b87f0ea"
# Engine IDs in the pinned rule table.
TECH_IDS = {
    "climbing": 20,
    "organization": 6,
    "hunting": 15,
    "riding": 1,
    "fishing": 10,
    "archery": 18,
    "smithery": 24,
    "farming": 8,
    "philosophy": 22,
    "strategy": 7,
    "roads": 4,
}
TILE_CATEGORIES = {
    "tiles.terrain": (1, 2, 3, 4, 5, 6),
    "tiles.resource": tuple(range(1, 10)),
    "tiles.structure": (1, 2, 47),
    "tiles.capital": (1, 2),
    "tiles.owner": (1, 2),
    "units.owner": (1, 2),
    "units.kind": (2,),
}
BOARD_CHANNELS = (
    *(f"{field}={value}" for field, values in TILE_CATEGORIES.items() for value in values),
    "tiles.explored.seat_1",
    "tiles.explored.seat_2",
)


@dataclass(frozen=True)
class MapExample:
    family: str
    board: np.ndarray
    players: np.ndarray
    first_mover: float
    outcome_counts: tuple[int, int, int]


def encode_observable(snapshot, board_size: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Encode a pre-action snapshot from the frozen two-seat Bardur generator."""
    tiles = board_size**2

    def field(name, shape):
        value = snapshot[name]
        if value.shape != (1, *shape):
            raise ValueError(f"Unexpected observable shape for {name}: {value.shape}")
        return value[0]

    mover = int(field("current_player", ()))
    if field("turn", ()) != 0 or mover not in (1, 2):
        raise ValueError("Expected a pre-action board and a 1-based moving seat")

    planes = []
    for name, categories in TILE_CATEGORIES.items():
        values = field(name, (tiles,))
        allowed = categories if name == "tiles.terrain" else (0, *categories)
        if not np.isin(values, allowed).all():
            raise ValueError(f"Unexpected observable category in {name}")
        planes.extend(values == value for value in categories)
    planes.extend(field("tiles.explored", (2, tiles)))
    board = np.asarray(planes, dtype=np.float32).reshape(-1, board_size, board_size)

    capitals = field("tiles.capital", (tiles,))
    if any(np.count_nonzero(capitals == seat) != 1 for seat in (1, 2)):
        raise ValueError("Expected one capital per seat")
    indices = [np.flatnonzero(capitals == seat)[0] for seat in (1, 2)]
    tech = field("players.tech", (2, 128))[:, [TECH_IDS[name] for name in TECHNOLOGIES]]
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


def load_examples(path: Path, config_id: str | None = None) -> tuple[str, Config, list[MapExample]]:
    """Read one frozen experiment in a single read-only SQLite transaction."""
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

        rows = db.execute(
            """SELECT labels.layout_family_id, labels.games, labels.seat_1_wins,
                      labels.seat_2_wins, labels.draws, maps.observable_sha256,
                      artifacts.raw_bytes, artifacts.data
               FROM map_labels AS labels
               JOIN maps USING (config_id, ordered_map_id)
               JOIN artifacts ON artifacts.sha256 = maps.observable_sha256
               WHERE labels.config_id = ?
               ORDER BY labels.layout_family_id, labels.ordered_map_id""",
            (config_id,),
        )
        examples = []
        for family, games, seat_1, seat_2, draws, digest, length, blob in rows:
            counts = (seat_1, seat_2, draws)
            if games < 1 or games != sum(counts):
                raise ValueError(f"Invalid outcome counts for family {family}")
            payload = gzip.decompress(blob)
            if len(payload) != length or hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError(f"Observable artifact checksum mismatch: {digest}")
            with np.load(io.BytesIO(payload), allow_pickle=False) as snapshot:
                board, players, mover = encode_observable(snapshot, config.board_size)
            examples.append(MapExample(family, board, players, mover, counts))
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


def describe_split(examples: list[MapExample]) -> dict:
    counts = [sum(example.outcome_counts[index] for example in examples) for index in range(3)]
    return {
        "layout_families": sorted({example.family for example in examples}),
        "maps": len(examples),
        "games": sum(counts),
        "outcomes": dict(zip(OUTCOMES, counts, strict=True)),
    }
