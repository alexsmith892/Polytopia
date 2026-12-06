import json
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from polytopia_fairness import campaign, recover
from polytopia_fairness.storage import file_digest


@pytest.mark.parametrize("seconds", [0, -1, float("nan"), float("inf")])
def test_invalid_time_budget_is_rejected(tmp_path, seconds):
    with pytest.raises(ValueError):
        campaign.Budget(tmp_path, seconds, 0)


def test_budget_checks_actual_output_volume_and_deadline(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(campaign.time, "monotonic", lambda: clock[0])
    checked = []

    def disk_usage(path):
        checked.append(path)
        return SimpleNamespace(free=9)

    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    budget = campaign.Budget(tmp_path, 10, 10)
    with pytest.raises(campaign.CollectionStopped, match="disk_reserve"):
        budget.check()
    assert checked == [tmp_path]
    clock[0] = 110
    with pytest.raises(campaign.CollectionStopped, match="time_limit"):
        budget.check()


def test_disk_stop_terminates_a_worker_even_inside_native_wait(tmp_path, monkeypatch):
    original = subprocess.Popen
    children = []

    def stuck(args, **kwargs):
        child = original([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)
        children.append(child)
        return child

    def stop():
        raise campaign.CollectionStopped("disk_reserve")

    monkeypatch.setattr(recover.subprocess, "Popen", stuck)
    with pytest.raises(campaign.CollectionStopped, match="disk_reserve"):
        recover.supervised_worker(tmp_path / "task.json", "cpu", 60, 60, guard=stop)
    assert children[0].poll() is not None


@pytest.mark.parametrize("interrupted", [False, True])
def test_budget_stop_finalizes_an_empty_campaign_without_starting_games(
    tmp_path, monkeypatch, interrupted
):
    monkeypatch.setattr(campaign.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(campaign, "provenance", lambda config: {})

    def stop(self):
        if interrupted:
            raise KeyboardInterrupt
        raise campaign.CollectionStopped("disk_reserve")

    monkeypatch.setattr(campaign.Budget, "check", stop)
    output = tmp_path / "campaign"
    result = campaign.campaign(output)
    assert result["status"] == "completed"
    assert result["stop_reason"] == ("user_interrupt" if interrupted else "disk_reserve")
    assert result["completed_games"] == result["verified_games"] == 0
    assert (output / "completed-games.jsonl").read_text() == ""
    assert not (output / "shards").exists()


def test_catalog_excludes_partial_attempts_and_rolls_back_duplicate_labels(tmp_path):
    run = tmp_path / "shards/000001"
    map_dir = run / "maps/map1"
    map_dir.mkdir(parents=True)
    (map_dir / "metadata.json").write_text(
        json.dumps(
            {
                "ordered_map_id": "map1",
                "layout_family_id": "family1",
                "generator_seed": 40000,
            }
        )
    )
    (run / "manifest.json").write_text("{}")
    (run / "verification.json").write_text("{}")
    rows = [
        {
            "run_id": "game1",
            "ordered_map_id": "map1",
            "layout_family_id": "family1",
            "replicate_id": 0,
            "status": "completed",
            "outcome": "draw",
            "trace_path": "traces/game1.jsonl",
        },
        {"run_id": "game1", "status": "failed", "outcome": None},
    ]
    (run / "games.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    report = {
        "games": 1,
        "journal_sha256": file_digest(run / "games.jsonl"),
        "manifest_sha256": file_digest(run / "manifest.json"),
    }
    database = campaign.open_catalog(tmp_path / "catalog.sqlite")
    with database:
        database.execute(
            "INSERT INTO shards VALUES ('shards/000001', 40000, 1, 1, 'pending', NULL)"
        )
    assert database.execute("SELECT COUNT(*) FROM verified_games").fetchone()[0] == 0
    campaign.index_verified(database, tmp_path, run, report)
    assert database.execute("SELECT outcome, trace_path FROM verified_games").fetchall() == [
        ("draw", "shards/000001/traces/game1.jsonl")
    ]
    with pytest.raises(campaign.sqlite3.IntegrityError):
        campaign.index_verified(database, tmp_path, run, report)
    assert database.execute("SELECT COUNT(*) FROM verified_games").fetchone()[0] == 1
    (run / "games.jsonl").write_text("tampered")
    with pytest.raises((ValueError, json.JSONDecodeError)):
        campaign.index_verified(database, tmp_path, run, report)
    database.close()
