"""Reconstruct recorded actions, verify the final state, and export Studio frames."""

import gzip
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import webbrowser
from pathlib import Path

import numpy as np

from .config import ROOT, Config
from .simulation import adjudicate, provenance
from .storage import (
    array_digest,
    file_digest,
    json_digest,
    load_state,
    observable_arrays,
    write_json,
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def inside(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Run artifact path points outside its run directory")
    return path


def select_game(run: Path, number: int) -> dict:
    """Number successful non-replay games in journal order; retries are not new games."""
    games = []
    seen = set()
    for line in (run / "games.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["status"] != "completed" or row.get("reproducibility_replay", False):
            continue
        if row["run_id"] in seen:
            raise ValueError("Duplicate successful job in journal")
        seen.add(row["run_id"])
        games.append(row)
    if not 1 <= number <= len(games):
        raise ValueError(f"Choose --game 1..{len(games)} (completed, non-replay games)")
    return games[number - 1]


class ReplayBoard:
    """Rendering-only adapter to Studio's serializers; the Rust engine owns all rules.

    No checkpoint is loaded, no policy is evaluated, and rendering's omniscient
    scratch state is never imported into the actual replay engine.
    """

    def __init__(self, config: Config, initial: dict):
        from polytopia_bot.gpu import ENGINE_REVISION
        from polytopia_bot.rl.cpu_engine import unpack_view, view_layout
        from polytopia_bot.ruleset import rules_json
        from polytopia_engine_rs import GameBatch

        self.size = config.board_size
        self.layout = view_layout(self.size, config.players)
        self.unpack = unpack_view
        args = (
            self.size,
            1,
            rules_json(),
            ENGINE_REVISION,
            config.round_cap,
            config.no_resign,
            config.max_actions,
            config.players,
            config.no_peace,
        )
        self.engine, self.render = GameBatch(*args), GameBatch(*args)
        self.engine.import_(initial)
        self.sync()
        if array_digest(self.exported) != array_digest(initial):
            raise ValueError("Replay engine did not reload the initial state exactly")

    def sync(self):
        import jax
        from polytopia_bot.rl.rust_engine import dict_to_state

        self.exported = self.engine.export()
        self.state = jax.tree.map(lambda value: value[0], dict_to_state(self.exported))

    def view(self, player, state=None):
        import jax
        from polytopia_bot.rl.rust_engine import state_to_dict

        engine = self.engine
        if state is not None:
            self.render.import_(state_to_dict(jax.tree.map(lambda value: value[None], state)))
            engine = self.render
        packed = np.asarray(engine.observe(int(player)))[0]
        view = {key: np.asarray(value) for key, value in self.unpack(packed, self.layout).items()}
        view["state_version"] = np.int32(self.state.state_version)
        return view

    def observe(self, player):
        from polytopia_bot.learning.adapter import serialize

        return serialize(self.view(player), size=self.size, legal=[])

    def income(self, player):
        return int(self.engine.income(int(player))[0])

    def frame(self, index: int, event=None):
        from polytopia_bot.studio.service import compact, with_hud, world_view

        return {
            "index": index,
            "current_player": int(self.state.current_player),
            "terminated": bool(self.state.terminated),
            "truncated": bool(self.state.truncated),
            "views": {
                "1": with_hud(compact(self.observe(1)), self, 1),
                "2": with_hud(compact(self.observe(2)), self, 2),
                "all": with_hud(world_view(self), self, int(self.state.current_player)),
            },
            "event": event,
        }


def export_replay(run: Path, number: int = 1, storage: Path = ROOT / "runs/studio") -> dict:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    from polytopia_bot.rl.actions import offsets, shapes
    from polytopia_bot.studio.service import action_label

    run, storage = run.resolve(), storage.resolve()
    manifest = read_json(run / "manifest.json")
    config = Config(**manifest["config"])
    config.validate()
    current = provenance(config)
    for field in ("upstream_commit", "rules_digest", "engine_revision"):
        if current[field] != manifest["provenance"][field]:
            raise ValueError(f"Recorded {field} differs from this replay environment")
    row = select_game(run, number)
    if (
        row["config_id"] != json_digest(config.as_dict())
        or row["config_id"] != manifest["config_id"]
    ):
        raise ValueError("Game configuration does not match the run manifest")
    map_dir = inside(run / "maps", row["ordered_map_id"])
    metadata = read_json(map_dir / "metadata.json")
    initial_path = map_dir / "initial-state.npz"
    trace_path = inside(run, row["trace_path"])
    if file_digest(initial_path) != row["initial_state_sha256"]:
        raise ValueError("Saved initial state checksum differs from the game record")
    if metadata["ordered_map_id"] != row["ordered_map_id"]:
        raise ValueError("Map metadata does not match the game record")
    if file_digest(trace_path) != row["trace_sha256"]:
        raise ValueError("Action trace checksum differs from the game record")
    initial = load_state(initial_path)
    if array_digest(observable_arrays(initial)) != row["ordered_map_id"]:
        raise ValueError("Observable starting map identity differs from the game record")
    if int(initial["reference_max_turns"][0]) != config.round_cap:
        raise ValueError("Saved state's round cap differs from the recorded configuration")

    identity = {
        "exporter_sha256": file_digest(Path(__file__)),
        "game_record_sha256": json_digest(row),
        "upstream_commit": current["upstream_commit"],
        "rules_digest": current["rules_digest"],
    }
    replay_id = json_digest(identity)[:32]
    destination = storage / "replays" / f"{replay_id}.json.gz"
    receipt_path = destination.with_suffix(".receipt.json")
    if destination.exists():
        if receipt_path.exists():
            receipt = read_json(receipt_path)
            if receipt["identity"] == identity and receipt["sha256"] == file_digest(destination):
                print(f"Using verified replay: {destination}", flush=True)
                return {**receipt, "path": str(destination), "replay_id": replay_id}
        raise ValueError(
            "Existing replay has no matching verification receipt; use another --storage"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    board = ReplayBoard(config, initial)
    title = f"Hero vs Hero | Lakes | game {number} | {row['outcome']}"
    header = {
        "schema": "bardur-replay-v1",
        "title": title,
        "created": time.time(),
        "ruleset": current["ruleset"],
        "available_views": ["all", "1", "2", "actor"],
        "complete": True,
        "terminal_frame_recorded": True,
        "result": row,
        "bot": {
            "name": "Hero vs Hero",
            "checkpoint_sha256": config.checkpoint_sha256,
            "training": "Released hero-1v1; sampled policy, temperature 1; no search",
        },
        "note": f"Verified recorded actions. {config.round_cap}-round cap; capped games are draws. "
        "Native randomness is conditional on the saved engine state.",
    }
    bounds, dimensions = offsets(config.board_size), shapes(config.board_size)
    count = 0
    handle = tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False)
    temporary = Path(handle.name)
    try:
        # Stream frames to compressed storage; large games need not fit in exporter RAM.
        with handle as raw, gzip.open(raw, "wt", encoding="utf-8") as output:
            output.write(json.dumps(header, separators=(",", ":"))[:-1] + ',"frames":[')
            json.dump(board.frame(0), output, separators=(",", ":"), allow_nan=False)
            with trace_path.open(encoding="utf-8") as trace:
                for line in trace:
                    entry = json.loads(line)
                    if entry["action"] != count or entry["seat"] != int(board.state.current_player):
                        raise ValueError(f"Trace action/seat mismatch at action {count}")
                    if entry["round"] != int(board.state.turn):
                        raise ValueError(f"Trace round mismatch at action {count}")
                    if bool(board.state.terminated) or bool(board.state.truncated):
                        raise ValueError("Trace contains actions after the game ended")
                    choice = entry["choice"]
                    if len(choice) != 3 or any(type(value) is not int for value in choice):
                        raise ValueError(f"Invalid encoded action at {count}")
                    family, source, target = choice
                    if not 0 <= family < len(dimensions):
                        raise ValueError(f"Invalid action family at {count}")
                    height, width = dimensions[family]
                    if not (0 <= source < height and 0 <= target < width):
                        raise ValueError(f"Invalid action coordinates at {count}")
                    index = int(bounds[family] + source * width + target)
                    if not board.engine.legal_masks()[0, index]:
                        raise ValueError(f"Recorded action {count} is illegal in this state")
                    arrays = [np.array([value], np.int32) for value in choice]
                    command = dict(
                        zip(
                            ("kind", "source", "target", "parameter"),
                            map(int, board.engine.decode(*arrays)[0]),
                            strict=True,
                        )
                    )
                    status = int(board.engine.step(*arrays)[0])
                    if status:
                        raise ValueError(f"Engine rejected action {count}: status {status}")
                    board.sync()
                    event = {
                        "player": entry["seat"],
                        "turn": entry["round"],
                        "source": "recorded",
                        "action": {
                            "action_id": str(index),
                            "command": command,
                            "label": action_label(command),
                        },
                        "rewards": {
                            str(seat): float(reward)
                            for seat, reward in enumerate(board.engine.terminal_rewards()[0], 1)
                        },
                        "reason": row["terminal_reason"]
                        if board.state.terminated or board.state.truncated
                        else None,
                    }
                    count += 1
                    output.write(",")
                    json.dump(
                        board.frame(count, event), output, separators=(",", ":"), allow_nan=False
                    )
                    if count % 100 == 0:
                        print(f"Reconstructed {count}/{row['actions']} actions", flush=True)
            if count != row["actions"]:
                raise ValueError("Reconstructed action count differs from the game record")
            if array_digest(board.exported) != row["final_state_digest"]:
                raise ValueError("Reconstructed final state differs from the recorded game")
            for key, value in adjudicate(board.exported, config.round_cap).items():
                if value != row[key]:
                    raise ValueError(f"Reconstructed {key} differs from the game record")
            verified = {
                "source": "verified-engine-replay",
                "identity": identity,
                "source_run_id": row["run_id"],
                "source_map_id": row["ordered_map_id"],
                "trace_sha256": row["trace_sha256"],
                "verified_actions": count,
                "final_state_digest": row["final_state_digest"],
                "checkpoint_selection_replayed": False,
            }
            output.write('],"provenance":' + json.dumps(verified) + "}")
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    receipt = {
        "identity": identity,
        "sha256": file_digest(destination),
        "frames": count + 1,
        "verified_actions": count,
        "final_state_digest": row["final_state_digest"],
    }
    write_json(receipt_path, receipt)
    print(f"Verified {count} actions and the final state. Replay: {destination}", flush=True)
    return {**receipt, "path": str(destination), "replay_id": replay_id}


def open_browser(url: str):
    powershell = shutil.which("powershell.exe")
    if sys.platform == "linux" and powershell:
        # WSL has no Linux desktop browser; open the user's Windows browser.
        subprocess.Popen(
            [
                powershell,
                "-NoProfile",
                "-WindowStyle",
                "Hidden",
                "-Command",
                f"Start-Process '{url}'",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        webbrowser.open(url)


def launch_viewer(receipt: dict, storage: Path, port: int, browser: bool):
    web = ROOT / "vendor/polytopia-bot/web/dist"
    if not (web / "index.html").is_file():
        raise ValueError(
            "Build the viewer first: run scripts/build-viewer.ps1 in PowerShell "
            "or bash scripts/build-viewer.sh with Linux Node.js"
        )
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise ValueError(f"Port {port} is already in use; choose another --port")
    command = [
        sys.executable,
        "-m",
        "polytopia_bot.studio.server",
        "--storage",
        str(storage.resolve()),
        "--checkpoint",
        str(ROOT / "vendor/polytopia-bot/weights/hero-1v1/final.npz"),
        "--no-warmup",
        "--featured",
        receipt["replay_id"],
        "--web",
        str(web),
        "--port",
        str(port),
        "--name",
        "Hero replay viewer",
        "--short",
        "Hero",
    ]
    process = subprocess.Popen(command)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(600):
            if process.poll() is not None:
                raise RuntimeError("Replay Studio exited during startup")
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", port)) == 0:
                    print(f"Open {url} | Ctrl+C stops the viewer", flush=True)
                    if browser:
                        open_browser(url)
                    break
            time.sleep(0.1)
        else:
            raise TimeoutError("Replay Studio did not start within 60 seconds")
        process.wait()
    except KeyboardInterrupt:
        print("\nStopping Replay Studio.", flush=True)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
