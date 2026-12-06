"""Update the grid CNN and logistic blend using the verified 120,000-game archive."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..storage import write_json
from .data import describe_split, training_splits
from .model import OUTCOMES, PolytopiaFairnessCNN
from .plato_ablation_study import _paired
from .plato_cnn import _prepared_examples
from .plato_feature_experiments import _chain_features, _with_seat_features
from .plato_logistic_experiments import logistic_designs
from .plato_model_experiments import (
    _aligned,
    _blend,
    _bounded_minimum,
    _diagnostics,
    _json_arrays,
    _map_log_loss,
    _targets,
)
from .plato_village import load_rows
from .train import _Fit, _batches, _log_probabilities

SPLIT_SEED = 20261204
FOLDS = 5
MODEL_SEEDS = (20261204, 20261205)
PENALTIES = (0.0001, 0.001, 0.01)
RICH = "logistic-rich"
CHAINS = "logistic-rich-plus-chains"
BLENDS = {"blend-rich": RICH, "blend-chains": CHAINS}


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _dataset(path):
    with np.load(path, allow_pickle=False) as archive:
        metadata, rows = _prepared_examples(archive)
        inputs = {key: archive[key] for key in ("boards", "players", "logistic_features")}
    designs = logistic_designs(inputs, metadata["logistic_feature_names"])
    rich = designs[RICH]
    return metadata, rows, {
        "logistic-baseline": designs["logistic-baseline"],
        RICH: rich,
        CHAINS: _with_seat_features(rich, _chain_features(inputs)),
    }


def _reference_path(reference, seed):
    return reference / str(seed) / "win-only"


def _checked_reference(reference, seed, development, test, partitions):
    path = _reference_path(reference, seed)
    report = _read_json(path / "metrics.json")
    settings = report["training"]
    if (settings["model_seed"] != seed or settings["seed"] != SPLIT_SEED
            or settings["pooling"] != "grid" or settings["income_round"] is not None
            or settings.get("village_classes") or not settings["equal_map_weight"]
            or report["splits"] != {"train": describe_split(development),
                                    "test": describe_split(test)}
            or [fold["validation"] for fold in report["folds"]]
            != [describe_split(validation) for _, validation in partitions]):
        raise ValueError(f"Expected the matched win-only CNN and out-of-fold predictions: {path}")
    return path, report


def _fit_logistic(design, counts, development, partitions):
    candidates = []
    for penalty in PENALTIES:
        predictions = np.full(counts.shape, np.nan, dtype=np.float64)
        for fitting, validation in partitions:
            model = design.fit_rows(fitting, counts, penalty)
            predictions[validation] = design.predict_rows(model, validation)
        probabilities = predictions[development]
        loss = float(_map_log_loss(counts[development], probabilities).mean())
        candidates.append((loss, penalty, probabilities))
    loss, penalty, probabilities = min(candidates, key=lambda result: result[0])
    return probabilities, {"l2": penalty, "out_of_fold_log_loss": loss,
                           "tried": {str(l2): value for value, l2, _ in candidates}}


def fit_tabular(dataset, labels, reference, output):
    metadata, rows = load_rows(dataset, labels)
    _, _, designs = _dataset(dataset)
    development, test, partitions = training_splits(rows, FOLDS, SPLIT_SEED)
    index = {row.family: i for i, row in enumerate(rows)}

    def positions(examples):
        return np.array([index[row.family] for row in examples])

    dev = positions(development)
    folds = [(positions(fit), positions(validation)) for fit, validation in partitions]
    counts = _targets(rows)
    dev_predictions, models = {}, {}
    for name, design in designs.items():
        probabilities, tuning = _fit_logistic(design, counts, dev, folds)
        dev_predictions[name] = probabilities
        penalty = tuning["l2"]
        print(f"{name} CV log loss {tuning['out_of_fold_log_loss']:.6f}, L2 {penalty:g}", flush=True)
        models[name] = {
            **tuning, "features": list(design.feature_names),
            "matched": _json_arrays(design.fit_rows(dev, counts, penalty)),
            "full": _json_arrays(design.fit_rows(np.arange(len(rows)), counts, penalty)),
        }
    blend_weights = {}
    for seed in MODEL_SEEDS:
        source, _ = _checked_reference(reference, seed, development, test, partitions)
        cnn = _aligned(source / "predictions.npz", "dev", development)
        blend_weights[str(seed)] = {}
        for name, logistic in BLENDS.items():
            def loss(weight):
                probabilities = _blend(cnn, dev_predictions[logistic], weight)
                return _map_log_loss(counts[dev], probabilities).mean()

            weight = _bounded_minimum(loss, 0, 1, 1)
            blend_weights[str(seed)][name] = {"cnn_weight": weight,
                                               "out_of_fold_log_loss": float(loss(weight))}
    write_json(output, {"archive": metadata, "development": describe_split(development),
                        "internal_holdout": describe_split(test), "logistic": models,
                        "blend_weights": blend_weights})


def refit_cnn(dataset, labels, reference, output, model_seed, device):
    _, rows = load_rows(dataset, labels)
    development, test, partitions = training_splits(rows, FOLDS, SPLIT_SEED)
    source, report = _checked_reference(reference, model_seed, development, test, partitions)
    original = torch.load(source / "model.pt", map_location="cpu", weights_only=True)
    settings = report["training"]
    torch.manual_seed(model_seed)
    generator = torch.Generator().manual_seed(model_seed)
    model = PolytopiaFairnessCNN(**original["model_config"]).to(device)
    details = describe_split(rows)
    counts = torch.tensor([details["outcomes"][name] + 1 for name in OUTCOMES], device=device)
    baseline = counts / counts.sum()
    with torch.no_grad():
        seat_1, seat_2, draw = baseline
        model.prediction_head[-1].bias.copy_(torch.stack((seat_1.log() - seat_2.log(),
                                                         torch.logit(draw))))
    batches = _batches(rows, settings["batch_size"], generator, augment=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
    fitting = _Fit(model, optimizer, batches, baseline, len(batches.dataset), .2, 1., True, None)
    epochs = report["selected_epoch"]
    history = []
    for epoch in range(1, epochs + 1):
        loss = fitting.train_epoch(device)
        history.append(loss)
        print(f"Full fit epoch {epoch}/{epochs}, train log loss {loss:.6f}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    scratch = output.with_suffix(".tmp")
    torch.save({**{key: original[key] for key in ("model_config", "board_channels",
                                                 "player_features", "outcomes", "feature_schema",
                                                 "schema_version")},
                "model_state_dict": model.cpu().state_dict(),
                "full_refit": {"training": settings, "epochs": epochs,
                               "archive": details, "train_log_loss": history}}, scratch)
    scratch.replace(output)


@torch.inference_mode()
def _predict_cnn(checkpoint, rows):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = PolytopiaFairnessCNN(**saved["model_config"])
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    return np.concatenate([
        _log_probabilities(model, board, players, mover).exp().numpy()
        for board, players, mover, _ in _batches(rows, 32)
    ])


def _score(rows, cnn, logistic, weights):
    predictions = {"cnn-grid": cnn, **logistic}
    for name, component in BLENDS.items():
        predictions[name] = _blend(cnn, logistic[component], weights[name]["cnn_weight"])
    pairs = [(RICH, "logistic-baseline"), (CHAINS, RICH), ("blend-chains", "blend-rich")]
    pairs.extend((name, "cnn-grid") for name in BLENDS)
    counts = _targets(rows)
    return {"maps": len(rows), "games": int(counts.sum()),
            "scores": {name: _diagnostics(counts, p) for name, p in predictions.items()},
            "paired": _paired(rows, predictions, pairs)}


def summarize(dataset, labels, reference, tabular, output, fresh):
    metadata, rows = load_rows(dataset, labels)
    base, _, designs = _dataset(dataset)
    development, test, partitions = training_splits(rows, FOLDS, SPLIT_SEED)
    models = _read_json(tabular)
    if models["archive"] != metadata or models["development"] != describe_split(development):
        raise ValueError("The tabular models used a different archive or split")
    names = {row.family for row in test}
    internal_indices = np.array([i for i, row in enumerate(rows) if row.family in names])

    holdout, fresh_logistic = [], {fit: {name: [] for name in designs} for fit in ("matched", "full")}
    occupied = {row.family for row in rows}
    fresh_sizes = []
    for path in fresh:
        config, examples, fresh_designs = _dataset(path)
        families = {row.family for row in examples}
        if (not families or len(families) != len(examples) or families & occupied
                or any(config[key] != base[key] for key in ("config", "logistic_feature_names"))):
            raise ValueError(f"Mismatched or overlapping external layouts: {path}")
        occupied.update(families)
        holdout.extend(examples)
        fresh_sizes.append({"name": path.parent.parent.name, "maps": len(examples),
                            "games": int(_targets(examples).sum())})
        for fit, predictions in fresh_logistic.items():
            for name, design in fresh_designs.items():
                predictions[name].append(design.predict_rows(models["logistic"][name][fit],
                                                            np.arange(len(examples))))
    if not holdout:
        raise ValueError("Provide at least one independent external archive")
    fresh_logistic = {fit: {name: np.concatenate(chunks) for name, chunks in predictions.items()}
                      for fit, predictions in fresh_logistic.items()}
    internal_logistic = {name: design.predict_rows(models["logistic"][name]["matched"],
                                                   internal_indices)
                         for name, design in designs.items()}
    results = {}
    for seed in MODEL_SEEDS:
        source, report = _checked_reference(reference, seed, development, test, partitions)
        weights = models["blend_weights"][str(seed)]
        checkpoint = output / f"cnn-grid-{seed}.pt"
        full_receipt = torch.load(checkpoint, map_location="cpu", weights_only=True)["full_refit"]
        if full_receipt["archive"] != describe_split(rows) or full_receipt["epochs"] != report["selected_epoch"]:
            raise ValueError(f"Incomplete or mismatched full-data checkpoint: {checkpoint}")
        results[str(seed)] = {
            "epochs": report["selected_epoch"], "blend_weights": weights,
            "matched_internal": _score(test, _aligned(source / "predictions.npz", "test", test),
                                       internal_logistic, weights),
            "matched_external": _score(holdout, _predict_cnn(source / "model.pt", holdout),
                                       fresh_logistic["matched"], weights),
            "full_external": _score(holdout, _predict_cnn(checkpoint, holdout),
                                    fresh_logistic["full"], weights),
        }
    for name, model in models["logistic"].items():
        write_json(output / f"{name}.json", {"features": model["features"], "l2": model["l2"],
                                             "fit": model["full"]})
    write_json(output / "blend-weights.json", models["blend_weights"])
    write_json(output / "comparison.json", {
        "archive": {"maps": len(rows), "games": metadata["games"]},
        "matched_fit": {"maps": len(development), "games": models["development"]["games"]},
        "split_seed": SPLIT_SEED, "folds": FOLDS, "external_sources": fresh_sizes,
        "logistic": {name: {key: value for key, value in model.items() if key not in {"matched", "full"}}
                     for name, model in models["logistic"].items()},
        "seeds": results,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    tabular = sub.add_parser("fit-tabular")
    cnn = sub.add_parser("refit-cnn")
    summary = sub.add_parser("summarize")
    for command in (tabular, cnn, summary):
        for name in ("dataset", "labels", "reference", "output"):
            command.add_argument(name, type=Path)
    cnn.add_argument("--model-seed", type=int, choices=MODEL_SEEDS, required=True)
    cnn.add_argument("--device", default="cuda")
    summary.add_argument("--tabular", type=Path, required=True)
    summary.add_argument("--fresh", type=Path, action="append", required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    {"fit-tabular": fit_tabular, "refit-cnn": refit_cnn, "summarize": summarize}[command](**args)


if __name__ == "__main__":
    main()
