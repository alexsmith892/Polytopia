"""Stable observable identities and separate, lossless engine restart artifacts."""

import hashlib
import json
from pathlib import Path

import numpy as np


def json_digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_digest(arrays: dict[str, np.ndarray]) -> str:
    """Canonical little-endian encoding, including field names, shapes, and types."""
    digest = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        array = np.asarray(value)
        array = np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<")))
        header = json.dumps([name, array.dtype.str, list(array.shape)], separators=(",", ":"))
        digest.update(header.encode() + b"\0")
        digest.update(array.tobytes())
    return digest.hexdigest()


def observable_arrays(state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Allowlist initial organizer-visible state; never include engine RNG or IDs."""
    return {
        key: value
        for key, value in state.items()
        if key.startswith(("tiles.", "cities.", "units.", "players."))
        or key in ("current_player", "turn", "fog")
    }


def family_id(layout, size: int = 14) -> str:
    """Group D4 orientations and either seating of the same generated layout.

    This applies to the standard generated Bardur initial states in this project,
    not arbitrary hand-edited states with different starting units/economies.
    """
    capitals = np.zeros(size * size, dtype=np.int32)
    capitals[np.asarray(layout.capitals)] = 1
    planes = np.stack([layout.terrain, layout.structure, layout.resource, capitals])
    planes = planes.reshape(4, size, size)
    candidates = []
    for rotation in range(4):
        rotated = np.rot90(planes, rotation, axes=(1, 2))
        for variant in (rotated, np.flip(rotated, axis=2)):
            candidates.append(array_digest({"layout": variant}))
    return min(candidates)


def write_json(path: Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_state(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: np.ascontiguousarray(archive[key]) for key in archive.files}
