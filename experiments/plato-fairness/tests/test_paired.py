import gzip
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from polytopia_fairness.config import load_config
from polytopia_fairness.paired import check_run, collect, load_plan, read_result, result_path
from polytopia_fairness.storage import json_digest


def test_matched_shards_resume_and_bind_to_hero_export(tmp_path, monkeypatch):
    from polytopia_fairness import batch, paired

    class StubSimulator:
        devices = ["cpu"]
        provenance = {}

        def __init__(self, config, *, games, platform):
            assert config.checkpoint == paired.PLATO
            self.games = games

        def play_cohort(self, initials, seeds, timeout):
            assert seeds == [(7, 8)]
            trace = [[1, 0, 0, 0, 1]]
            yield 0, {"outcome": "draw", "actions": 1, "trace_sha256": json_digest(trace)}, trace

        def verify_trace(self, initial, result, trace):
            checked.append(trace)

    checked = []
    monkeypatch.setattr(batch, "BatchSimulator", StubSimulator)
    monkeypatch.setattr(paired, "initial_state", lambda db, match: {})
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(
            """
            CREATE TABLE dataset_info (schema_version INTEGER);
            INSERT INTO dataset_info VALUES (1);
            CREATE TABLE configs (config_id TEXT, config_json TEXT);
            CREATE TABLE maps (
                config_id TEXT, ordered_map_id TEXT, layout_family_id TEXT, observable_sha256 TEXT
            );
            CREATE TABLE games (
                config_id TEXT, run_id TEXT, ordered_map_id TEXT, layout_family_id TEXT,
                initial_state_sha256 TEXT, policy_seed_1 INT, policy_seed_2 INT, outcome TEXT
            );
            """
        )
        config = load_config().as_dict()
        ident = json_digest(config)
        db.execute("INSERT INTO configs VALUES (?, ?)", (ident, json.dumps(config)))
        for n in range(2):
            db.execute("INSERT INTO maps VALUES (?, ?, ?, 'observable')", (ident, str(n), str(n)))
            db.execute(
                "INSERT INTO games VALUES (?, ?, ?, ?, 'saved-state', 7, 8, 'seat_1_win')",
                (ident, str(n), str(n), str(n)),
            )
        plan, _, _, matches = load_plan(db)
        run = tmp_path / "run"
        kwargs = dict(batch_size=2, platform="cpu", shards=2, shard=1)
        assert collect(db, run, **kwargs)["completed"] == 1
        assert collect(db, run, **kwargs)["completed"] == 0
        assert len(checked) == 1
        assert not result_path(run, matches[0]).exists()
        path = result_path(run, matches[1])
        record = read_result(path, matches[1], plan)
        assert record["match"] == asdict(matches[1])
        assert record["result"]["outcome"] == "draw"
        check_run(run, plan, "cpu")
        with pytest.raises(ValueError, match="different source"):
            check_run(run, plan, "cuda")
        with pytest.raises(ValueError, match="mismatched"):
            read_result(path, matches[0], plan)
        record["trace"][0][0] = 2
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            json.dump(record, stream)
        with pytest.raises(ValueError, match="mismatched"):
            read_result(path, matches[1], plan)


@pytest.mark.integration
def test_plato_batched_trace_replays_from_saved_engine_start(tmp_path):
    from dataclasses import replace

    import jax

    from polytopia_fairness.batch import BatchSimulator
    from polytopia_fairness.paired import PLATO, PLATO_SHA256
    from polytopia_fairness.simulation import Simulator
    from polytopia_fairness.storage import load_state

    config = replace(load_config(), round_cap=2, checkpoint=PLATO, checkpoint_sha256=PLATO_SHA256)
    simulator = Simulator(config)
    metadata = simulator.generate(10005, tmp_path / "maps")
    initial = load_state(Path(metadata["state_path"]))
    batch = BatchSimulator(config, games=2, platform="cpu")
    first = dict(
        (lane, (result, trace))
        for lane, result, trace in batch.play_cohort(
            [initial, initial],
            [(123, 456), (789, 1011)],
            900,
        )
    )
    [(lane, result, trace)] = list(batch.play_cohort([initial], [(123, 456)], 900))
    assert lane == 0
    assert result["outcome"] == "draw"
    assert result["trace_sha256"] == first[0][0]["trace_sha256"]
    assert result["final_state_digest"] == first[0][0]["final_state_digest"]
    assert np.isfinite(result["seconds"])
    batch.verify_trace(initial, result, trace)
    batch.verify_trace(initial, *first[1])

    serial_path = tmp_path / "serial.jsonl"
    serial = simulator.play(initial, (789, 1011), serial_path)
    serial_trace = []
    for line in serial_path.read_text().splitlines():
        entry = json.loads(line)
        serial_trace.append([entry["seat"], entry["round"], *entry["choice"]])
    assert first[1][1] == serial_trace
    assert first[1][0]["final_state_digest"] == serial["final_state_digest"]
    streams = batch.seed_streams(np.array([[123, 456], [789, 1011]], np.uint32))
    np.testing.assert_array_equal(jax.random.key_data(streams)[..., 1], [[123, 456], [789, 1011]])


def test_paired_compare_cli_fits_and_scores_both_policies(tmp_path, monkeypatch, capsys):
    import sys
    from dataclasses import replace

    from polytopia_fairness import cli
    from polytopia_fairness.ml import compare
    from polytopia_fairness.ml.data import EXPANSION_FEATURE_SCHEMA, FEATURE_NAMES, MapExample
    from polytopia_fairness.paired import PLATO, PLATO_SHA256

    hero = load_config()
    plato = replace(hero, checkpoint=PLATO, checkpoint_sha256=PLATO_SHA256)
    channels, player_features = FEATURE_NAMES[EXPANSION_FEATURE_SCHEMA]
    boards = np.zeros((10, len(channels), 14, 14), dtype=np.float32)
    players = np.zeros((2, len(player_features)), dtype=np.float32)
    for i, board in enumerate(boards):
        board[0, i, i] = 1
    hero_rows = [
        MapExample(str(i), board, players, 1.0, (2, 1, 1)) for i, board in enumerate(boards)
    ]
    plato_rows = [
        MapExample(str(i), board, players, 1.0, (1, 2, 1)) for i, board in enumerate(boards)
    ]
    datasets = {
        "hero": (json_digest(hero.as_dict()), hero, hero_rows),
        "plato": (json_digest(plato.as_dict()), plato, plato_rows),
    }
    monkeypatch.setattr(compare, "_paired_examples", lambda db, run: ({"maps": 10}, datasets))
    database = tmp_path / "hero.sqlite3"
    sqlite3.connect(database).close()
    output = tmp_path / "comparison"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "polytopia-fairness",
            "paired-compare",
            "--db",
            str(database),
            "--run",
            str(tmp_path / "paired"),
            "--out",
            str(output),
            "--epochs",
            "1",
            "--folds",
            "2",
        ],
    )

    cli.main()

    capsys.readouterr()
    report = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    assert report["test_maps"] > 0
    assert report["selected_epochs"] == {"hero": 1, "plato": 1}
    assert set(report["scores_by_test_policy"]) == {"hero", "plato"}
    for policy in report["scores_by_test_policy"].values():
        assert set(policy["predictors"]) == {"hero", "plato"}
        for scores in policy["predictors"].values():
            assert np.isfinite(scores["log_loss"])
