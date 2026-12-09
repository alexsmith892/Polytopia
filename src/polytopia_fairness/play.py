"""Open an exported starting board in the pinned local simulator."""

import json
import os
from pathlib import Path

from .config import PLATO, PLATO_SHA256, ROOT
from .storage import array_digest, file_digest, load_state, observable_arrays


def prepare_session(board: Path, storage: Path, seat: int):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    from polytopia_bot.learning.memory import PublicMemory
    from polytopia_bot.rl.rust_engine import dict_to_state
    from polytopia_bot.rl.search import first
    from polytopia_bot.studio.service import Studio

    metadata = json.loads((board / "metadata.json").read_text(encoding="utf-8"))
    state_path = board / "initial-state.npz"
    initial = load_state(state_path)
    if (
        file_digest(state_path) != metadata["initial_state_sha256"]
        or array_digest(observable_arrays(initial)) != metadata["ordered_map_id"]
        or initial["turn"][0] != 0
        or initial["terminated"][0]
        or initial["truncated"][0]
    ):
        raise ValueError("The frozen engine state does not match the saved starting board")
    checkpoint = ROOT / PLATO
    if file_digest(checkpoint) != PLATO_SHA256:
        raise ValueError("Plato checkpoint checksum mismatch")
    studio = Studio(storage, checkpoint, name="Plato", short="Plato")
    studio.warmup_job = None
    response = studio.create(
        {
            "mode": "play",
            "seat": seat,
            "seed": metadata["generator_seed"],
            "search": False,
        }
    )
    game = studio.games[response["game_id"]]
    env = game["env"]
    env.load(first(dict_to_state(initial)))
    if array_digest(env.games.batch.export()) != array_digest(initial):
        raise ValueError("Studio did not restore the exported board exactly")
    env.memory = PublicMemory()
    game["title"] = f"Bardur Lakes · seed {metadata['generator_seed']} · You vs Plato"
    game["frames"] = [studio.frame(game)]
    studio.persist(game)
    return studio, game


def play(board: Path, storage: Path, seat: int, port: int) -> None:
    from polytopia_bot.studio.server import serve

    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535")
    studio, game = prepare_session(board, storage, seat)
    web = ROOT / "vendor/polytopia-bot/web/dist"
    print(
        f'Open http://127.0.0.1:{port} and resume "{game["title"]}" in the game library. '
        "Ctrl+C stops the server.",
        flush=True,
    )
    try:
        serve(studio, port, web if (web / "index.html").is_file() else None)
    except KeyboardInterrupt:
        pass
