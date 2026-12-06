"""Exercise the audited database training path without the game engine."""

import csv
import gzip
import hashlib
import io
import json
import sqlite3
from contextlib import closing
from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from polytopia_fairness.config import load_config  # noqa: E402
from polytopia_fairness.ml import PolytopiaFairnessCNN  # noqa: E402
from polytopia_fairness.ml.data import (  # noqa: E402
    BOARD_CHANNELS,
    EXPANSION_FEATURE_SCHEMA,
    MULTINOMIAL_FEATURE_SCHEMA,
    FEATURE_SCHEMA,
    OPENING_FEATURE_SCHEMA,
    RAW_BOARD_CHANNELS,
    RAW_FEATURE_SCHEMA,
    MapExample,
    encode_observable,
    load_examples,
    seat_swap_channels,
    split_examples,
    validation_folds,
)
from polytopia_fairness.ml.features import PLAYER_NAMES, engineer_features  # noqa: E402
from polytopia_fairness.ml.train import _batches, train  # noqa: E402
from polytopia_fairness.storage import json_digest  # noqa: E402


def test_augmentation_transforms_both_seats_without_changing_labels():
    board = np.zeros((2, 3, 3), dtype=np.float32)
    board[0, 0, 0] = board[1, 0, 1] = 1
    players = np.arange(30, dtype=np.float32).reshape(2, 15)
    example = MapExample("family", board, players, -1.0, (1, 2, 3))
    batches = _batches([example], 8, augment=True)
    views, features, movers, labels = next(iter(batches))
    assert len(batches.dataset) == 8
    positions = [view.nonzero().tolist() for view in views]
    assert positions == [
        [[0, 0, 0], [1, 0, 1]],
        [[0, 0, 2], [1, 0, 1]],
        [[0, 2, 0], [1, 1, 0]],
        [[0, 2, 2], [1, 1, 2]],
        [[0, 2, 2], [1, 2, 1]],
        [[0, 2, 0], [1, 2, 1]],
        [[0, 0, 2], [1, 1, 2]],
        [[0, 0, 0], [1, 1, 0]],
    ]
    torch.testing.assert_close(features, torch.from_numpy(players).expand(8, -1, -1))
    assert movers.flatten().tolist() == [-1.0] * 8
    assert labels.tolist() == [[1, 2, 3]] * 8


def test_layout_folds_cover_each_development_family_once():
    examples = [
        MapExample(family, np.empty(0), np.empty(0), 1, (1, 0, 0))
        for family in ("a", "a", "b", "c", "d", "e", "f", "g")
    ]
    test = {example.family for example in split_examples(examples, 3)["test"]}
    development = [example for example in examples if example.family not in test]
    seen = set()
    assert len(validation_folds(development, 5, 3)) == 5
    for training, validation in validation_folds(development, 5, 3):
        training_families = {example.family for example in training}
        validation_families = {example.family for example in validation}
        assert not (training_families & validation_families)
        assert not (seen & validation_families)
        assert not (test & (training_families | validation_families))
        seen.update(validation_families)
    assert seen == {example.family for example in development}


@pytest.mark.parametrize(("augment", "feature_schema", "channel_count", "player_dim"), [
    (False, FEATURE_SCHEMA, 44, 24),
    (True, FEATURE_SCHEMA, 44, 24),
    (True, EXPANSION_FEATURE_SCHEMA, 47, 28),
    (True, OPENING_FEATURE_SCHEMA, 49, 37),
    (True, MULTINOMIAL_FEATURE_SCHEMA, 49, 68),
])
def test_training_checkpoint_and_family_split(
    tmp_path, augment, feature_schema, channel_count, player_dim, monkeypatch
):
    path = tmp_path / "games.sqlite3"
    cache_dir = tmp_path / "feature-cache"
    monkeypatch.setattr("polytopia_fairness.ml.data.FEATURE_CACHE_DIR", cache_dir)
    config = load_config().as_dict()
    config_id = json_digest(config)
    expansion = feature_schema == EXPANSION_FEATURE_SCHEMA
    opening = feature_schema in (OPENING_FEATURE_SCHEMA, MULTINOMIAL_FEATURE_SCHEMA)
    capitals = np.zeros((1, 196), dtype=np.int32)
    capitals[0, [12, 163]] = [1, 2]
    occupied = (capitals > 0).astype(np.int32)
    structures = occupied.copy()
    structures[0, 13] = 1  # Neutral village next to seat 1.
    ruling_city = np.full_like(capitals, -1)
    ruling_city[0, [12, 163]] = [12, 163]
    tech = np.zeros((1, 2, 128), dtype=bool)
    tech[:, :, 15] = True
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        **{
            "tiles.terrain": np.full_like(capitals, 3),
            "tiles.resource": capitals * 0,
            "tiles.structure": structures,
            "tiles.capital": capitals,
            "tiles.owner": capitals,
            "tiles.city": ruling_city,
            "tiles.road": np.zeros_like(capitals, dtype=bool),
            "units.owner": capitals,
            "units.kind": occupied * 2,
            "tiles.explored": np.zeros((1, 2, 196), dtype=bool),
            "turn": np.array([0]),
            "current_player": np.array([2]),
            "players.tech": tech,
            "players.stars": np.array([[5, 6]]),
            "cities.owner": capitals,
            "cities.level": occupied,
            "cities.population": capitals * 0,
            "cities.progress": capitals * 0,
            "cities.production": occupied,
        },
    )
    raw = buffer.getvalue()
    digest = hashlib.sha256(raw).hexdigest()
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE dataset_info (schema_version);
            INSERT INTO dataset_info VALUES (1);
            CREATE TABLE configs (config_id, config_json);
            CREATE TABLE maps (config_id, ordered_map_id, observable_sha256);
            CREATE TABLE artifacts (sha256, raw_bytes, data);
            CREATE TABLE map_labels (config_id, ordered_map_id, layout_family_id,
                games, seat_1_wins, seat_2_wins, draws);
        """)
        db.execute("INSERT INTO configs VALUES (?, ?)", (config_id, json.dumps(config)))
        db.execute("INSERT INTO artifacts VALUES (?, ?, ?)", (digest, len(raw), gzip.compress(raw)))
        if opening:
            db.execute("""CREATE TABLE games (
                config_id, ordered_map_id, layout_family_id, rounds_completed
            )""")
        for map_id, family in enumerate(("a", "b", "b", "c")):
            db.execute("INSERT INTO maps VALUES (?, ?, ?)", (config_id, map_id, digest))
            db.execute(
                "INSERT INTO map_labels VALUES (?, ?, ?, 4, 1, 2, 1)", (config_id, map_id, family)
            )
            if opening:
                db.executemany("INSERT INTO games VALUES (?, ?, ?, ?)", [
                    (config_id, map_id, family, rounds) for rounds in (12, 49, 50, 100)
                ])
        db.commit()

    with patch("polytopia_fairness.ml.data.engineer_features", wraps=engineer_features) as extract:
        _, _, examples = load_examples(
            path, feature_schema=feature_schema, game_length_auxiliary=opening
        )
    assert extract.call_count == 1  # The four rows share one observable artifact.
    entry = cache_dir / feature_schema / f"{digest}.npz"
    assert entry.is_file()
    example = examples[0]
    assert example.first_mover == -1
    assert example.outcome_counts == (1, 2, 1)
    assert example.long_games == (2 if opening else None)
    assert example.board.shape == (channel_count, 14, 14)
    assert example.players.shape == (2, player_dim)
    np.testing.assert_allclose(example.players[:, 2], [1, 1])  # Hunting in model order.
    np.testing.assert_allclose(
        example.players[:, 11:15], [[0.5, 0.2, 0, 0.2], [0.6, 0.2, 0, 0.2]]
    )
    np.testing.assert_allclose(
        example.players[:, PLAYER_NAMES.index("nearest_village_turns")], [1 / 13, 11 / 13]
    )
    capital_2 = example.board[BOARD_CHANNELS.index("tiles.capital=2")]
    assert np.flatnonzero(capital_2).tolist() == [163]
    assert example.board[BOARD_CHANNELS.index("capital_1_turns"), 0, 13] == pytest.approx(1 / 13)
    assert np.all(example.board[BOARD_CHANNELS.index("valid_tile")] == 1)
    with np.load(io.BytesIO(raw), allow_pickle=False) as snapshot:
        raw_board, raw_players, raw_mover = encode_observable(
            snapshot, 14, feature_schema=RAW_FEATURE_SCHEMA
        )
    np.testing.assert_array_equal(raw_board, example.board[: len(RAW_BOARD_CHANNELS)])
    np.testing.assert_array_equal(raw_players, example.players[:, :15])
    assert raw_mover == example.first_mover

    snapshot_path = tmp_path / "observable.npz"
    snapshot_path.write_bytes(raw)
    with patch("polytopia_fairness.ml.data.engineer_features", side_effect=AssertionError):
        board, players, mover = encode_observable(
            snapshot_path, config["board_size"], feature_schema=feature_schema
        )
    np.testing.assert_array_equal(board, example.board)
    np.testing.assert_array_equal(players, example.players)
    assert mover == example.first_mover

    entry.write_bytes(b"broken cache")
    repaired_board, _, _ = encode_observable(
        snapshot_path, config["board_size"], feature_schema=feature_schema
    )
    np.testing.assert_array_equal(repaired_board, example.board)

    output = tmp_path / "model"
    with patch("polytopia_fairness.ml.data.engineer_features", side_effect=AssertionError):
        report = train(
            path, output, epochs=1, batch_size=2, augment=augment,
            feature_schema=feature_schema, capital_pooling=expansion,
            average_orientations=expansion or opening,
            factorized_outcomes=expansion or opening,
            seat_symmetry=opening, village_pooling=opening, game_length_auxiliary=opening,
        )
    assert report["training"]["views_per_map"] == (8 if augment else 1)
    assert sum(split["games"] for split in report["splits"].values()) == 16
    test_families = set(report["splits"]["test"]["layout_families"])
    development_families = set(report["splits"]["train"]["layout_families"])
    assert test_families | development_families == {"a", "b", "c"}
    assert not (test_families & development_families)
    assert report["training"]["folds"] == 2
    assert len(report["refit_history"]) == report["selected_epoch"] == 1
    assert {tuple(fold["validation"]["layout_families"]) for fold in report["folds"]} == {
        (family,) for family in development_families
    }
    assert report["history"][0]["validation"]["log_loss"] == pytest.approx(
        sum(fold["history"][0]["validation"]["log_loss"] * fold["validation"]["maps"]
            for fold in report["folds"]) / report["splits"]["train"]["maps"]
    )
    pooled_counts = np.sum(
        [fold["history"][0]["validation"]["confusion_matrix"] for fold in report["folds"]],
        axis=0,
    )
    assert report["history"][0]["validation"]["confusion_matrix"] == pooled_counts.tolist()
    assert report["test"]["log_loss"] > 0
    checkpoint = torch.load(output / "model.pt", weights_only=True)
    model_config = {"map_channels": channel_count, "player_dim": player_dim}
    if expansion:
        model_config["capital_channels"] = (
            BOARD_CHANNELS.index("tiles.capital=1"), BOARD_CHANNELS.index("tiles.capital=2")
        )
    if expansion or opening:
        model_config["average_orientations"] = True
        model_config["factorized_outcomes"] = True
    if opening:
        permutation, signed = seat_swap_channels(tuple(report["board_channels"]))
        model_config.update(
            seat_permutation=permutation, seat_signed_channels=signed, game_length_auxiliary=True,
            village_pool_channels=tuple(report["board_channels"].index(name) for name in (
                "tiles.structure=1", "tiles.capital=1", "tiles.capital=2", "expansion_advantage",
                "contested_village",
            )),
        )
        assert report["training"]["long_game_threshold_rounds"] == 50
    assert checkpoint["model_config"] == model_config
    assert checkpoint["feature_schema"] == report["feature_schema"] == feature_schema
    assert checkpoint["board_channels"] == report["board_channels"]
    assert checkpoint["board_channels"][:44] == list(BOARD_CHANNELS)
    assert checkpoint["player_features"] == report["player_features"]
    assert checkpoint["player_features"][:24] == list(PLAYER_NAMES)
    model = PolytopiaFairnessCNN(**checkpoint["model_config"]).eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    board, players, mover = encode_observable(
        snapshot_path, config["board_size"], feature_schema=checkpoint["feature_schema"]
    )
    probabilities = model.predict_fairness(
        torch.from_numpy(board[None]),
        torch.from_numpy(players[None]),
        torch.tensor([[mover]]),
    )
    if opening:
        swapped = board[list(permutation)].copy()
        swapped[list(signed)] *= -1
        original_args = torch.from_numpy(board[None]), torch.from_numpy(players[None])
        swapped_args = torch.from_numpy(swapped[None]), torch.from_numpy(players[None].copy()).flip(1)
        ratings = torch.tensor([[1400.0, 1700.0]])
        original = model(*original_args, ratings, torch.tensor([[mover]])).softmax(1)
        relabeled = model(*swapped_args, ratings.flip(1), torch.tensor([[-mover]])).softmax(1)
        torch.testing.assert_close(original[:, [1, 0, 2]], relabeled)
    torch.testing.assert_close(probabilities.sum(dim=1), torch.ones(1))
    predicted = probabilities.argmax(dim=1).item()
    matrix = np.zeros((3, 3), dtype=int)
    matrix[:, predicted] = example.outcome_counts
    scores = report["test"]
    assert scores["confusion_matrix"] == matrix.tolist()
    assert scores["accuracy"] == pytest.approx(example.outcome_counts[predicted] / 4)
    for index, name in enumerate(report["outcomes"]):
        assert scores["per_outcome"][name]["support"] == example.outcome_counts[index]
        assert scores["per_outcome"][name]["recall"] == float(index == predicted)
        precision = scores["accuracy"] if index == predicted else 0
        assert scores["per_outcome"][name]["precision"] == pytest.approx(precision)
    assert scores["macro_recall"] == pytest.approx(1 / 3)
    assert (output / "log-loss.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    with (output / "log-loss.csv").open(encoding="utf-8", newline="") as stream:
        losses = list(csv.DictReader(stream))
    epoch = report["history"][0]
    assert len(losses) == 1
    if opening:
        for column, source in (
            ("train_game_length_log_loss", epoch),
            ("refit_game_length_log_loss", report["refit_history"][0]),
        ):
            assert float(losses[0].pop(column)) == source["train_game_length_log_loss"] > 0
    assert losses == [{
        "epoch": "1",
        "train_log_loss": str(epoch["train_log_loss"]),
        "validation_log_loss": str(epoch["validation"]["log_loss"]),
        "validation_base_rate_log_loss": str(epoch["validation"]["base_rate_log_loss"]),
        "selected": "1",
        "refit_train_log_loss": str(report["refit_history"][0]["train_log_loss"]),
    }]
    summary = (output / "model-report.html").read_text(encoding="utf-8")
    assert 'src="log-loss.png"' in summary
    assert 'href="log-loss.csv"' in summary
    assert "Out-of-fold validation" in summary
    assert "Test confusion matrix" in summary
    assert f"{player_dim} features per seat" in summary
    if expansion or opening:
        assert "Evaluation averages probabilities over eight orientations" in summary
    assert scores["draw_probabilities"]["observed_rate"] == 0.25
    assert scores["draw_probabilities"]["average_precision"] == 0.25
    assert json.loads((output / "metrics.json").read_text(encoding="utf-8")) == report
