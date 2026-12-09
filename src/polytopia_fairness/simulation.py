"""Auditable single-game adapter around the pinned upstream engine and frozen policy."""

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from .config import ROOT, Config
from .storage import (
    array_digest,
    family_id,
    file_digest,
    json_digest,
    observable_arrays,
    write_json,
)


def git(*args: str, directory: Path = ROOT) -> str:
    # A Windows checkout may contain CRLF while Linux Git's global config differs.
    # Normalize text consistently without changing either user's Git settings.
    return subprocess.check_output(
        ["git", "-c", "core.autocrlf=true", "-C", str(directory), *args],
        text=True,
        stderr=subprocess.PIPE,
    ).strip()


def provenance(config: Config) -> dict:
    from polytopia_bot.gpu import ENGINE_REVISION
    from polytopia_bot.ruleset import RULESET_ID, rules_digest

    upstream = ROOT / "vendor/polytopia-bot"
    revision = git("rev-parse", "HEAD", directory=upstream)
    if revision != config.upstream_commit:
        raise ValueError(f"Upstream revision mismatch: {revision}")
    if git("status", "--porcelain", directory=upstream):
        raise ValueError("Upstream submodule has local modifications")
    if file_digest(config.checkpoint_path) != config.checkpoint_sha256:
        raise ValueError("Policy checkpoint SHA-256 mismatch")
    return {
        "upstream_commit": revision,
        "checkpoint_sha256": config.checkpoint_sha256,
        "checkpoint_metadata_sha256": file_digest(config.checkpoint_path.with_suffix(".json")),
        "ruleset": RULESET_ID,
        "rules_digest": rules_digest(),
        "engine_revision": ENGINE_REVISION,
        "project_commit": git("rev-parse", "HEAD"),
        # Upstream cleanliness was checked separately; avoid rescanning it here.
        "project_dirty": bool(git("status", "--porcelain", "--ignore-submodules=all")),
        "uv_lock_sha256": file_digest(ROOT / "uv.lock"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            package: importlib.metadata.version(package)
            for package in ("jax", "jaxlib", "numpy", "polytopia-engine-rs")
        },
    }


def _seeds(base: int, map_seed: int, replicate: int) -> tuple[int, int]:
    values = np.random.SeedSequence([base, map_seed, replicate]).generate_state(2)
    return int(values[0]), int(values[1])


def adjudicate(state: dict, cap: int) -> dict:
    """Use terminal state flags, never score-at-cap or a missing/failed trace."""
    terminated, truncated = bool(state["terminated"][0]), bool(state["truncated"][0])
    rounds = int(state["turn"][0])
    if truncated:
        if terminated or rounds < cap:
            raise ValueError("Unexpected truncation; cannot label as a capped draw")
        return {"winning_seat": None, "outcome": "draw", "terminal_reason": "round_cap"}
    if not terminated:
        raise ValueError("Cannot adjudicate an unfinished game")
    killed = np.asarray(state["players.killed_turn"])[0] > 0
    resigned = np.asarray(state["players.resigned_turn"])[0] > 0
    alive = ~(killed | resigned)
    if alive.sum() != 1:
        raise ValueError("Unexpected native terminal state; inspect before assigning a label")
    winner = int(np.flatnonzero(alive)[0]) + 1
    return {
        "winning_seat": winner,
        "outcome": f"seat_{winner}_win",
        "terminal_reason": "resignation" if resigned.any() else "elimination",
    }


class Simulator:
    """One checkpoint load/JIT per process, reused across independently seeded games."""

    def __init__(self, config: Config, *, validated_provenance: dict | None = None):
        # Set before importing JAX. This initial environment is deliberately CPU-only.
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
        import jax
        from polytopia_bot.gpu import ENGINE_REVISION
        from polytopia_bot.rl import network
        from polytopia_bot.rl.cpu_engine import view_features, view_layout
        from polytopia_bot.rl.distributed import checkpoint_template
        from polytopia_bot.rl.runner import load_checkpoint
        from polytopia_bot.ruleset import rules_json
        from polytopia_engine_rs import GameBatch

        self.config = config
        # A supervised worker may reuse its parent's one-time source validation,
        # just as the original long-lived process reuses it across all games.
        self.provenance = (
            provenance(config) if validated_provenance is None else validated_provenance
        )
        self.config_id = json_digest(config.as_dict())
        self.params = load_checkpoint(
            config.checkpoint_path, checkpoint_template(config.checkpoint_path)
        )
        self.engine = GameBatch(
            config.board_size,
            1,
            rules_json(),
            ENGINE_REVISION,
            config.round_cap,
            config.no_resign,
            config.max_actions,
            config.players,
            config.no_peace,
        )
        layout = view_layout(config.board_size, config.players)
        if [name for name, _ in layout] != list(self.engine.view_fields()):
            raise RuntimeError("Rust and Python observation layouts differ")
        self.encode = jax.jit(jax.vmap(lambda view: view_features(view, layout, config.board_size)))
        self.act = jax.jit(
            jax.vmap(
                lambda params, features, masks, key: network.sample(
                    params,
                    features,
                    masks,
                    key,
                    size=config.board_size,
                    deterministic=False,
                )[0],
                in_axes=(None, 0, 0, 0),
            )
        )
        self.devices = [str(device) for device in jax.devices()]

    def generate(self, seed: int, directory: Path) -> dict:
        from polytopia_bot.maps.stream import MapSource

        _, layout = MapSource(self.config.map_type, self.config.board_size).layout(seed)

        def i32(value):
            return np.ascontiguousarray(np.asarray(value, dtype=np.int32)[None, ...])

        self.engine.reset_layouts(
            np.array([seed], np.int32),
            i32(layout.terrain),
            i32(layout.structure),
            i32(layout.resource),
            i32(layout.capitals),
        )
        state = self.engine.export()
        if not state["fog"][0] or int(state["turn"][0]) != 0:
            raise ValueError("Expected a fresh fog-of-war board")
        observable = observable_arrays(state)
        ordered_id = array_digest(observable)
        destination = directory / ordered_id
        destination.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(destination / "initial-state.npz", **state)
        np.savez_compressed(destination / "observable.npz", **observable)
        np.savez_compressed(
            destination / "layout.npz",
            terrain=layout.terrain,
            structure=layout.structure,
            resource=layout.resource,
            capitals=layout.capitals,
        )
        metadata = {
            "ordered_map_id": ordered_id,
            "layout_family_id": family_id(layout),
            "generator_seed": seed,
            "config_id": self.config_id,
            "first_moving_seat": int(state["current_player"][0]),
            "capital_tiles_by_seat": np.asarray(layout.capitals).tolist(),
            "initial_state_sha256": file_digest(destination / "initial-state.npz"),
            "observable_sha256": file_digest(destination / "observable.npz"),
            "state_path": str(destination / "initial-state.npz"),
        }
        write_json(destination / "metadata.json", metadata)
        return metadata

    def play(
        self,
        initial: dict,
        policy_seeds: tuple[int, int],
        trace_path: Path,
        *,
        timeout_seconds: float = 900,
    ) -> dict:
        import jax
        from polytopia_bot.rl.rust_engine import split_masks

        self.engine.import_({key: np.array(value, copy=True) for key, value in initial.items()})
        reloaded = self.engine.export()
        if array_digest(reloaded) != array_digest(initial):
            raise ValueError("Engine state did not survive export/import exactly")
        if not reloaded["fog"][0] or reloaded["turn"][0] != 0:
            raise ValueError("Expected a pre-action board with fog enabled")
        if int(reloaded["reference_max_turns"][0]) != self.config.round_cap:
            raise ValueError("Saved engine state's round cap differs from the run configuration")
        keys = [jax.random.key(seed) for seed in policy_seeds]
        trace_digest = hashlib.sha256()
        started, actions, last_progress = time.monotonic(), 0, time.monotonic()
        with trace_path.open("x", encoding="utf-8") as trace:
            while True:
                scalars = self.engine.scalars()
                if scalars["terminated"][0] or scalars["truncated"][0]:
                    break
                if actions >= self.config.max_actions:
                    raise RuntimeError("Action safety limit reached; game is missing data")
                if time.monotonic() - started >= timeout_seconds:
                    raise TimeoutError("Wall-clock safety limit reached; game is missing data")
                seat = int(scalars["current_player"][0])
                keys[seat - 1], sample_key = jax.random.split(keys[seat - 1])
                features = self.encode(self.engine.observe())
                masks = split_masks(self.engine.legal_masks(), self.config.board_size)
                choice = self.act(self.params, features, masks, jax.random.split(sample_key, 1))
                move = [np.ascontiguousarray(np.asarray(field), dtype=np.int32) for field in choice]
                entry = {
                    "action": actions,
                    "seat": seat,
                    "round": int(scalars["turn"][0]),
                    "choice": [int(field[0]) for field in move],
                }
                line = json.dumps(entry, separators=(",", ":")) + "\n"
                trace.write(line)
                trace_digest.update(line.encode())
                status = int(self.engine.step(*move)[0])
                if status:
                    raise RuntimeError(f"Illegal action at step {actions}: engine status {status}")
                actions += 1
                if time.monotonic() - last_progress >= 30:
                    print(f"  {actions} actions, round {entry['round']}", flush=True)
                    last_progress = time.monotonic()
        final = self.engine.export()
        result = adjudicate(final, self.config.round_cap)
        result.update(
            {
                "policy_seeds": list(policy_seeds),
                "event_randomness": self.config.event_randomness,
                "first_moving_seat": int(initial["current_player"][0]),
                "rounds_completed": int(final["turn"][0]),
                "actions": actions,
                "terminated": bool(final["terminated"][0]),
                "truncated": bool(final["truncated"][0]),
                "raw_rewards": np.asarray(self.engine.terminal_rewards())[0].tolist(),
                "raw_scores": np.asarray(final["players.score"])[0].tolist(),
                "trace_sha256": trace_digest.hexdigest(),
                "final_state_digest": array_digest(final),
                "seconds": time.monotonic() - started,
            }
        )
        if result["winning_seat"] is not None:
            winner = result["winning_seat"]
            result["winning_capital_tile"] = int(
                np.flatnonzero(initial["tiles.capital"][0] == winner)[0]
            )
        else:
            result["winning_capital_tile"] = None
        return result
