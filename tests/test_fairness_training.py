"""Exercise the audited database training path without the game engine."""

import gzip
import hashlib
import io
import json
import sqlite3
from contextlib import closing

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from polytopia_fairness.config import load_config  # noqa: E402
from polytopia_fairness.ml import PolytopiaFairnessCNN  # noqa: E402
from polytopia_fairness.ml.data import BOARD_CHANNELS, MapExample, load_examples  # noqa: E402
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


@pytest.mark.parametrize("augment", [False, True])
def test_training_checkpoint_and_family_split(tmp_path, augment):
    path = tmp_path / "games.sqlite3"
    config = load_config().as_dict()
    config_id = json_digest(config)
    capitals = np.zeros((1, 196), dtype=np.int32)
    capitals[0, [12, 163]] = [1, 2]
    tech = np.zeros((1, 2, 128), dtype=bool)
    tech[:, :, 15] = True
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        **{
            "tiles.terrain": np.full_like(capitals, 3),
            "tiles.resource": capitals * 0,
            "tiles.structure": (capitals > 0).astype(np.int32),
            "tiles.capital": capitals,
            "tiles.owner": capitals,
            "units.owner": capitals,
            "units.kind": (capitals > 0).astype(np.int32) * 2,
            "tiles.explored": np.zeros((1, 2, 196), dtype=bool),
            "turn": np.array([0]),
            "current_player": np.array([2]),
            "players.tech": tech,
            "players.stars": np.array([[5, 6]]),
            "cities.level": (capitals > 0).astype(np.int32),
            "cities.population": capitals * 0,
            "cities.production": (capitals > 0).astype(np.int32),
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
        for map_id, family in enumerate(("a", "b", "b", "c")):
            db.execute("INSERT INTO maps VALUES (?, ?, ?)", (config_id, map_id, digest))
            db.execute(
                "INSERT INTO map_labels VALUES (?, ?, ?, 4, 1, 2, 1)", (config_id, map_id, family)
            )
        db.commit()

    _, _, examples = load_examples(path)
    example = examples[0]
    assert example.first_mover == -1
    assert example.outcome_counts == (1, 2, 1)
    np.testing.assert_allclose(example.players[:, 2], [1, 1])  # Hunting in model order.
    np.testing.assert_allclose(example.players[:, -4:], [[0.5, 0.2, 0, 0.2], [0.6, 0.2, 0, 0.2]])
    capital_2 = example.board[BOARD_CHANNELS.index("tiles.capital=2")]
    assert np.flatnonzero(capital_2).tolist() == [163]

    output = tmp_path / "model"
    report = train(path, output, epochs=1, batch_size=2, augment=augment)
    assert report["training"]["views_per_map"] == (8 if augment else 1)
    assert sum(split["games"] for split in report["splits"].values()) == 16
    assert {tuple(split["layout_families"]) for split in report["splits"].values()} == {
        ("a",),
        ("b",),
        ("c",),
    }
    assert report["test"]["log_loss"] > 0
    checkpoint = torch.load(output / "model.pt", weights_only=True)
    model = PolytopiaFairnessCNN(**checkpoint["model_config"]).eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    probabilities = model.predict_fairness(
        torch.from_numpy(example.board[None]),
        torch.from_numpy(example.players[None]),
        torch.tensor([[example.first_mover]]),
    )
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
    summary = (output / "model-report.html").read_text(encoding="utf-8")
    assert 'src="log-loss.png"' in summary
    assert "Test confusion matrix" in summary
    assert json.loads((output / "metrics.json").read_text(encoding="utf-8")) == report
