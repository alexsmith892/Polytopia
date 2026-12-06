import json
import sqlite3
from contextlib import closing

import numpy as np
import pytest

from polytopia_fairness import dataset
from polytopia_fairness.config import load_config
from polytopia_fairness.storage import file_digest, json_digest, write_json


def make_run(path, *, seed=10, outcome="draw", replicate=0):
    """Small artifact/receipt fixture; replay correctness belongs to engine integration tests."""
    path.mkdir(parents=True)
    config = load_config().as_dict()
    config_id = json_digest(config)
    map_id, family = "map1", "family1"
    maps = path / "maps" / map_id
    maps.mkdir(parents=True)
    (path / "traces").mkdir()
    np.savez(maps / "layout.npz", terrain=np.array([1, 2]), capitals=np.array([0, 1]))
    np.savez(maps / "observable.npz", tiles=np.array([1, 2]))
    np.savez(maps / "initial-state.npz", tiles=np.array([1, 2]), rng=np.array([3]))
    initial_sha = file_digest(maps / "initial-state.npz")
    write_json(
        maps / "metadata.json",
        {
            "config_id": config_id,
            "ordered_map_id": map_id,
            "layout_family_id": family,
            "generator_seed": 123,
            "initial_state_sha256": initial_sha,
            "state_path": "maps/map1/initial-state.npz",
        },
    )
    job = {
        "config_id": config_id,
        "ordered_map_id": map_id,
        "layout_family_id": family,
        "replicate_id": replicate,
        "policy_seeds": [seed, seed + 1],
        "reproducibility_replay": False,
        "initial_state_sha256": initial_sha,
    }
    game_id = json_digest(job)
    trace = path / "traces" / f"{game_id}.jsonl"
    trace.write_text('{"action": 0, "choice": [0, 0, 1]}\n')
    row = dict(
        job,
        run_id=game_id,
        outcome=outcome,
        winning_seat=None,
        terminal_reason="round_cap",
        first_moving_seat=1,
        actions=1,
        rounds_completed=100,
        terminated=False,
        truncated=True,
        raw_scores=[100, 100],
        raw_rewards=[0, 0],
        trace_sha256=file_digest(trace),
        final_state_digest="final",
        winning_capital_tile=None,
        event_randomness="fixed_saved_engine_state",
        status="completed",
        attempt=1,
        trace_path=f"traces/{trace.name}",
        seconds=1.0,
    )
    failed = dict(row, status="failed", outcome=None, trace_path="missing-failed-attempt.jsonl")
    (path / "games.jsonl").write_text(json.dumps(failed) + "\n" + json.dumps(row) + "\n")
    write_json(
        path / "manifest.json",
        {
            "schema": "polytopia-fairness-run-v1",
            "status": "completed",
            "config": config,
            "config_id": config_id,
            "requested_maps": 1,
            "replicates_per_map": 1,
        },
    )
    write_json(
        path / "verification.json",
        {
            "schema": "polytopia-dataset-verification-v1",
            "status": "verified",
            "games": 1,
            "manifest_sha256": file_digest(path / "manifest.json"),
            "journal_sha256": file_digest(path / "games.jsonl"),
            "artifact_sha256": {
                p.relative_to(path).as_posix(): file_digest(p) for p in [*maps.iterdir(), trace]
            },
        },
    )
    return row


def test_append_is_idempotent_and_new_policy_samples_can_share_a_map(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    make_run(first)
    make_run(second, seed=30)  # Replicate IDs may repeat across future collections.
    target = tmp_path / "dataset.sqlite3"
    assert dataset.append(target, [first])["added_games"] == 1
    repeated = dataset.append(target, [first])
    assert repeated["added_games"] == 0 and repeated["sources"] == 1
    result = dataset.append(target, [second])
    assert result["games"] == 2 and result["maps"] == 1 and result["sources"] == 2
    with closing(dataset.connect(target)) as db:
        assert db.execute("SELECT games, draws FROM map_labels").fetchone() == (2, 2)
        assert db.execute("SELECT COUNT(*) FROM games WHERE outcome IS NULL").fetchone()[0] == 0
    assert dataset.check(target)["status"] == "verified"


def test_export_is_self_contained_and_preserves_all_audited_bytes(tmp_path):
    source = tmp_path / "source"
    row = make_run(source)
    expected = {
        p.relative_to(source).as_posix(): p.read_bytes() for p in source.rglob("*") if p.is_file()
    }
    target = tmp_path / "dataset.sqlite3"
    dataset.append(target, [source])
    source.rename(tmp_path / "original-no-longer-at-import-path")
    with closing(dataset.connect(target)) as db:
        source_id = db.execute("SELECT source_id FROM sources").fetchone()[0]
        layout = dataset.load_layout(db, row["config_id"], row["ordered_map_id"])
        np.testing.assert_array_equal(layout["terrain"], [1, 2])
        assert "rng" not in layout
        assert dataset.read_artifact(db, row["trace_sha256"]).startswith(b'{"action":')
    output = tmp_path / "export"
    dataset.export_run(target, source_id, output)
    for name, data in expected.items():
        assert (output / name).read_bytes() == data
    with pytest.raises(FileExistsError):
        dataset.export_run(target, source_id, output)


def test_corrupt_later_source_rolls_back_the_entire_append(tmp_path):
    first, corrupt = tmp_path / "first", tmp_path / "corrupt"
    make_run(first)
    row = make_run(corrupt, seed=30)
    (corrupt / row["trace_path"]).write_text("changed after audit")
    target = tmp_path / "dataset.sqlite3"
    with pytest.raises(ValueError, match="checksum"):
        dataset.append(target, [first, corrupt])
    with closing(dataset.connect(target)) as db:
        for table in ("games", "sources", "maps", "artifacts", "configs"):
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


def test_conflicting_results_are_rejected_without_changing_existing_data(tmp_path):
    first, conflict = tmp_path / "first", tmp_path / "conflict"
    make_run(first)
    make_run(conflict, outcome="seat_1_win")
    target = tmp_path / "dataset.sqlite3"
    before = dataset.append(target, [first])
    with pytest.raises(ValueError, match="Conflicting result"):
        dataset.append(target, [conflict])
    after = dataset.check(target)
    assert after["games"] == before["games"] == 1
    assert after["sources"] == before["sources"] == 1
    assert after["outcomes"] == {"draw": 1}


def test_same_random_streams_cannot_be_counted_twice_under_different_replicate_ids(tmp_path):
    first, duplicate = tmp_path / "first", tmp_path / "duplicate"
    make_run(first)
    make_run(duplicate, replicate=1)
    target = tmp_path / "dataset.sqlite3"
    dataset.append(target, [first])
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        dataset.append(target, [duplicate])
    assert dataset.check(target)["games"] == 1


def test_campaign_import_excludes_the_interrupted_shard(tmp_path):
    source = tmp_path / "campaign"
    make_run(source / "shards/000001")
    incomplete = source / "shards/000002"
    incomplete.mkdir()
    write_json(incomplete / "manifest.json", {"status": "interrupted"})
    write_json(
        source / "manifest.json",
        {
            "schema": "polytopia-fairness-campaign-v1",
            "status": "completed",
            "verified_games": 1,
        },
    )
    assert dataset.append(tmp_path / "dataset.sqlite3", [source])["games"] == 1


def test_database_corruption_is_detected(tmp_path):
    source, target = tmp_path / "source", tmp_path / "dataset.sqlite3"
    make_run(source)
    dataset.append(target, [source])
    with sqlite3.connect(target) as db:
        db.execute(
            "UPDATE artifacts SET data = ? WHERE sha256 = (SELECT sha256 FROM artifacts LIMIT 1)",
            (dataset.gzip.compress(b"wrong bytes"),),
        )
    with pytest.raises(ValueError, match="checksum"):
        dataset.check(target)


def test_label_edits_in_the_database_are_detected_against_the_saved_audit(tmp_path):
    source, target = tmp_path / "source", tmp_path / "dataset.sqlite3"
    make_run(source)
    dataset.append(target, [source])
    with sqlite3.connect(target) as db:
        db.execute("UPDATE games SET outcome = 'seat_1_win'")
    with pytest.raises(ValueError, match="audited record"):
        dataset.check(target)


@pytest.mark.parametrize("path", ["../outside", "/absolute", "C:\\outside", "maps/../../outside"])
def test_artifact_paths_cannot_escape_the_source_or_export(tmp_path, path):
    with pytest.raises(ValueError):
        dataset.artifact_path(tmp_path, path)
