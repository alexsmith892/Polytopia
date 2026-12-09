"""Load the narrowly supported pilot scope; reject silent changes to the endpoint."""

import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLATO = "vendor/polytopia-bot/weights/plato/final.npz"
PLATO_SHA256 = "aced9e4ea74527631b63236a0e0697bff37896549d7349083698d672c15e9420"


@dataclass(frozen=True)
class Config:
    schema_version: int
    upstream_commit: str
    checkpoint: str
    checkpoint_sha256: str
    map_type: str
    board_size: int
    players: int
    tribe: str
    temperature: float
    search: bool
    fog: bool
    no_resign: bool
    no_peace: bool
    round_cap: int
    max_actions: int
    cap_adjudication: str
    event_randomness: str

    def validate(self):
        expected = {
            "schema_version": 1,
            "map_type": "lakes",
            "board_size": 14,
            "players": 2,
            "tribe": "Bardur",
            "temperature": 1.0,
            "search": False,
            "fog": True,
            "cap_adjudication": "draw",
            "event_randomness": "fixed_saved_engine_state",
        }
        for field, value in expected.items():
            if getattr(self, field) != value:
                raise ValueError(f"Unsupported {field}: expected {value!r}")
        if not 1 <= self.round_cap <= 100 or self.max_actions < 1:
            raise ValueError("round_cap must be 1..100 and max_actions must be positive")

    def as_dict(self):
        return asdict(self)

    @property
    def checkpoint_path(self):
        return ROOT / self.checkpoint


def load_config(path: Path | None = None) -> Config:
    with (path or ROOT / "configs/pilot.toml").open("rb") as stream:
        config = Config(**tomllib.load(stream))
    config.validate()
    return config
