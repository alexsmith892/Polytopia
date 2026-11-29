import gzip
import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from polytopia_fairness.cli import run
from polytopia_fairness.config import load_config
from polytopia_fairness.replay import export_replay, select_game
from polytopia_fairness.storage import file_digest


@pytest.fixture(scope="module")
def recorded_run(tmp_path_factory):
    destination = tmp_path_factory.mktemp("replay-source") / "run"
    run(replace(load_config(), round_cap=2), destination, 1, 1, 123, 10000)
    return destination


@pytest.mark.integration
def test_export_is_exact_importable_and_never_resamples_policy(recorded_run, tmp_path, monkeypatch):
    from polytopia_bot.rl import network
    from polytopia_bot.studio.service import Studio

    def forbidden(*args, **kwargs):
        raise AssertionError("Replay must not evaluate the policy")

    monkeypatch.setattr(network, "sample", forbidden)
    before = {path: file_digest(path) for path in recorded_run.rglob("*") if path.is_file()}
    receipt = export_replay(recorded_run, storage=tmp_path / "studio")
    row = select_game(recorded_run, 1)
    with gzip.open(receipt["path"], "rt") as source:
        replay = json.load(source)
    assert replay["schema"] == "bardur-replay-v1"
    assert len(replay["frames"]) == row["actions"] + 1
    assert replay["provenance"]["final_state_digest"] == row["final_state_digest"]
    assert replay["provenance"]["checkpoint_selection_replayed"] is False
    first, last = replay["frames"][0], replay["frames"][-1]
    assert first["event"] is None
    assert sum(tile["known"] for tile in first["views"]["1"]["visible_state"]["tiles"]) < 196
    assert all(tile["known"] for tile in first["views"]["all"]["visible_state"]["tiles"])
    assert last["truncated"] and not last["terminated"]
    assert replay["result"]["outcome"] == "draw"
    assert {path: file_digest(path) for path in before} == before

    studio = Studio(tmp_path / "imported", load_config().checkpoint_path)
    try:
        imported = studio.import_trace(Path(receipt["path"]).read_bytes())
        frame = studio.replay_frame(imported["replay_id"], row["actions"], "all")
        assert frame["truncated"] and frame["frame_index"] == row["actions"]
        assert frame["result"]["winning_seat"] is None
    finally:
        studio.pool.shutdown(wait=True)

    # Verified cached exports should open without reconstructing every action again.
    monkeypatch.setattr("polytopia_fairness.replay.ReplayBoard", forbidden)
    cached = export_replay(recorded_run, storage=tmp_path / "studio")
    assert cached["sha256"] == receipt["sha256"]


@pytest.mark.integration
@pytest.mark.parametrize("damage", ["trace", "state", "final_digest", "outcome"])
def test_damaged_recordings_never_publish_a_replay(recorded_run, tmp_path, damage):
    copied = tmp_path / "source"
    shutil.copytree(recorded_run, copied)
    row = select_game(copied, 1)
    if damage == "trace":
        with (copied / row["trace_path"]).open("a") as stream:
            stream.write("\n")
    elif damage == "state":
        with (copied / "maps" / row["ordered_map_id"] / "initial-state.npz").open("ab") as stream:
            stream.write(b"changed")
    else:
        row["final_state_digest" if damage == "final_digest" else "outcome"] = "incorrect"
        (copied / "games.jsonl").write_text(json.dumps(row) + "\n")
    storage = tmp_path / "output"
    with pytest.raises(ValueError, match="differs"):
        export_replay(copied, storage=storage)
    assert not list(storage.rglob("*.json.gz"))
    assert not list(storage.rglob("*.tmp"))


def test_game_numbers_exclude_failed_attempts_and_reproducibility_replays(tmp_path):
    rows = [
        {"status": "failed", "run_id": "a"},
        {"status": "completed", "run_id": "a"},
        {"status": "completed", "run_id": "replay", "reproducibility_replay": True},
        {"status": "completed", "run_id": "b"},
    ]
    (tmp_path / "games.jsonl").write_text("\n".join(map(json.dumps, rows)))
    assert select_game(tmp_path, 1)["run_id"] == "a"
    assert select_game(tmp_path, 2)["run_id"] == "b"
    with pytest.raises(ValueError, match="1..2"):
        select_game(tmp_path, 3)
