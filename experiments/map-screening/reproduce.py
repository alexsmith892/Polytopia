"""Reproduce the released model comparison and historical shortlist counts."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from polytopia_fairness.ml.predict import FairnessPredictor

ARCHIVE = Path(__file__).with_name("plato-training-and-evaluation.zip")


def compare_models(predictor, archive, training_families):
    predictions = {"cnn": [], "logistic": [], "blend": []}
    counts, occupied = [], set(training_families)
    for size in (200, 250, 360):
        with np.load(archive.open(f"evaluation/external-{size}.npz"), allow_pickle=False) as maps:
            families = set(maps["families"])
            if len(families) != size or families & occupied:
                raise ValueError("External layout families overlap or are missing")
            occupied.update(families)
            names = json.loads(str(maps["metadata"]))["logistic_feature_names"]
            outputs = predictor.predict_arrays(
                maps["boards"], maps["players"], maps["movers"], maps["logistic_features"], names
            )
            counts.append(maps["counts"])
            for name, values in outputs.items():
                predictions[name].append(values)
    labels = np.concatenate(counts)
    rows = np.arange(len(labels))
    scores = {}
    for name, batches in predictions.items():
        p = np.concatenate(batches)
        loss = -(labels * np.log(p.clip(min=1e-15))).sum(axis=1) / labels.sum(axis=1)
        scores[name] = {
            "log_loss": float(loss.mean()),
            "game_accuracy": float(labels[rows, p.argmax(axis=1)].sum() / labels.sum()),
        }
    return {"maps": len(labels), "games": int(labels.sum()), "models": scores}


def reproduce_shortlist(archive, families, counts):
    with np.load(
        archive.open("reference/20261205/win-only/predictions.npz"), allow_pickle=False
    ) as saved:
        predicted = dict(
            zip(
                np.r_[saved["dev_families"], saved["test_families"]],
                np.r_[saved["dev_probabilities"], saved["test_probabilities"]],
                strict=True,
            )
        )
        assert len(predicted) == len(families) and set(predicted) == set(families)
        p = np.array([predicted[family] for family in families], dtype=np.float64)
    q = p[:, 0] / p[:, :2].sum(axis=1)
    decisive = counts[:, :2].sum(axis=1)
    obs = np.divide(counts[:, 0], decisive, out=np.full(len(counts), np.nan), where=decisive > 0)
    balanced = (0.40 <= obs) & (obs <= 0.60)
    bands = []
    for margin in range(1, 6):
        low, high = (50 - margin) / 100, (50 + margin) / 100
        selected = (low <= q) & (q <= high)
        outcomes = obs[selected & (decisive > 0)]
        bands.append(
            {
                "band": [low, high],
                "candidates": int(selected.sum()),
                "candidates_with_decisive_games": len(outcomes),
                "observed_balanced": int((selected & balanced).sum()),
                "observed_20_point_bins": np.histogram(outcomes, np.linspace(0, 1, 6))[0].tolist(),
            }
        )
    bins = np.linspace(0, 1, 11)
    return {
        "maps": len(counts),
        "games": int(counts.sum()),
        "all_draw_maps": int((decisive == 0).sum()),
        "observed_balanced": int(balanced.sum()),
        "predicted_10_point_bins": np.histogram(q, bins)[0].tolist(),
        "observed_10_point_bins": np.histogram(obs[decisive > 0], bins)[0].tolist(),
        "bands": bands,
        "random_batches_per_observed_balanced_map": len(counts) / int(balanced.sum()),
        "shortlisted_batches_per_observed_balanced_map": (
            bands[-1]["candidates"] / bands[-1]["observed_balanced"]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with ZipFile(args.archive) as archive:
        with np.load(archive.open("training/labels-120k.npz"), allow_pickle=False) as training:
            families, counts = training["families"], training["counts"]
        print(
            json.dumps(
                {
                    "external_comparison": compare_models(FairnessPredictor(), archive, families),
                    "historical_cnn_shortlist": reproduce_shortlist(archive, families, counts),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
