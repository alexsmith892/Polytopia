"""Compare starting-map probability models using matched layout-family splits."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from ..storage import write_json
from .data import training_splits
from .logistic import L2_GRID, _metrics
from .plato_cnn import _prepared_examples, fit

BASELINE = "cnn-grid"
BASE_MODELS = (BASELINE, "cnn-residual", "logistic-baseline", "logistic-rich",
               "logistic-factorized")


def _dataset(path):
    with np.load(path, allow_pickle=False) as archive:
        metadata, rows = _prepared_examples(archive)
    return metadata, rows


def _targets(rows):
    return np.asarray([row.outcome_counts for row in rows], dtype=float)


def _family_names(rows):
    return np.asarray([row.family for row in rows])


def _json_arrays(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _json_arrays(item) for key, item in value.items()}
    return value


def fit_logistics(dataset, output, folds, seed, penalties=L2_GRID, only=None):
    from .plato_logistic_experiments import logistic_designs

    with np.load(dataset, allow_pickle=False) as archive:
        metadata, rows = _prepared_examples(archive)
        designs = logistic_designs(archive, metadata["logistic_feature_names"])
    if only is not None:
        designs = {only: designs[only]}
    if not penalties or any(not np.isfinite(value) or value <= 0 for value in penalties):
        raise ValueError("Every logistic penalty must be finite and positive")
    development, test, partitions = training_splits(rows, folds, seed)
    index = {row.family: i for i, row in enumerate(rows)}

    def positions(examples):
        return np.asarray([index[row.family] for row in examples])

    dev_index, test_index = positions(development), positions(test)
    fold_indices = [(positions(a), positions(b)) for a, b in partitions]
    counts = _targets(rows)
    for name, design in designs.items():
        directory = output / name
        if directory.exists():
            raise FileExistsError(directory)
        candidates = []
        best_loss = float("inf")
        for l2 in penalties:
            probabilities = np.full_like(counts, np.nan)
            for fitting, validation in fold_indices:
                model = design.fit_rows(fitting, counts, l2)
                probabilities[validation] = design.predict_rows(model, validation)
            loss = _metrics(counts[dev_index], probabilities[dev_index])["log_loss"]
            candidates.append({"l2": l2, "cv_log_loss": loss})
            print(f"{name} L2={l2:g} CV log loss={loss:.6f}", flush=True)
            if loss < best_loss:
                best_loss, best_l2, dev_predictions = loss, l2, probabilities[dev_index]
        model = design.fit_rows(dev_index, counts, best_l2)
        directory.mkdir(parents=True)
        write_json(directory / "model.json", _json_arrays(model))
        np.savez(directory / "predictions.npz", dev_families=_family_names(development),
                 dev_probabilities=dev_predictions, test_families=_family_names(test),
                 test_probabilities=design.predict_rows(model, test_index))
        write_json(directory / "metrics.json", {"selected_l2": best_l2, "cv": candidates})


def _validate_probabilities(probabilities, size):
    if (probabilities.shape != (size, 3) or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0) or not np.allclose(probabilities.sum(axis=1), 1)):
        raise ValueError("Expected one normalized three-outcome vector per layout family")
    return probabilities


def _aligned(path, split, rows):
    names = _family_names(rows)
    with np.load(path, allow_pickle=False) as archive:
        families = archive[f"{split}_families"]
        index = {family: i for i, family in enumerate(families)}
        if len(families) != len(index) or set(index) != set(names):
            raise ValueError(f"{path}: {split} layout families do not match the experiment")
        probabilities = archive[f"{split}_probabilities"][[index[family] for family in names]]
    return _validate_probabilities(probabilities, len(rows))


def _map_log_loss(counts, probabilities):
    rates = counts / counts.sum(axis=1, keepdims=True)
    return -np.sum(rates * np.log(np.clip(probabilities, 1e-15, 1)), axis=1)


def _bounded_minimum(objective, low, high, identity):
    result = minimize_scalar(objective, bounds=(low, high), method="bounded")
    if not result.success or not np.isfinite(result.fun):
        raise ValueError("Could not fit probability postprocessing")
    return float(min((identity, low, high, result.x), key=objective))


def _calibrate(probabilities, inverse_temperature):
    return softmax(np.log(np.clip(probabilities, 1e-15, 1)) * inverse_temperature, axis=1)


def _blend(cnn, logistic, cnn_weight):
    return cnn_weight * cnn + (1 - cnn_weight) * logistic


def _factors(probabilities):
    decisive = probabilities[:, 0] / np.maximum(probabilities[:, :2].sum(axis=1), 1e-15)
    return np.clip(np.stack((decisive, probabilities[:, 2]), axis=1), 1e-12, 1 - 1e-12)


def _factor_blend(cnn, logistic, win_weight, draw_weight):
    weights = np.asarray([win_weight, draw_weight])
    win, draw = (weights * _factors(cnn) + (1 - weights) * _factors(logistic)).T
    return np.column_stack(((1 - draw) * win, (1 - draw) * (1 - win), draw))


def _postprocess_fit(counts, predictions, cnn, logistic):
    left, right = predictions[cnn], predictions[logistic]

    def tune(make, low=0, high=1, identity=1):
        return _bounded_minimum(
            lambda param: _map_log_loss(counts, make(param)).mean(), low, high, identity
        )

    return {
        "cnn": cnn, "logistic": logistic,
        "inverse_temperature": tune(lambda value: _calibrate(left, value), .25, 4),
        "cnn_weight": tune(lambda value: _blend(left, right, value)),
        "win_cnn_weight": tune(lambda value: _factor_blend(left, right, value, 1)),
        "draw_cnn_weight": tune(lambda value: _factor_blend(left, right, 1, value)),
    }


def _postprocess_predict(predictions, fit_parameters):
    left = predictions[fit_parameters["cnn"]]
    right = predictions[fit_parameters["logistic"]]
    return {
        "cnn-calibrated": _calibrate(left, fit_parameters["inverse_temperature"]),
        "cnn-logistic-blend": _blend(left, right, fit_parameters["cnn_weight"]),
        "cnn-logistic-factor-blend": _factor_blend(
            left, right, fit_parameters["win_cnn_weight"], fit_parameters["draw_cnn_weight"]
        ),
    }


def _choose_sources(counts, predictions):
    losses = {name: _map_log_loss(counts, values).mean() for name, values in predictions.items()}
    return tuple(min((name for name in losses if name.startswith(prefix)), key=losses.get)
                 for prefix in ("cnn-", "logistic-"))


def _diagnostics(counts, probabilities):
    report = _metrics(counts, probabilities)
    outcomes = np.asarray([1, 0, .5])
    rates = counts / counts.sum(axis=1, keepdims=True)
    observed, expected = rates @ outcomes, probabilities @ outcomes
    close = np.abs(expected - .5) <= .05
    tail = np.abs(expected - .5) >= .25
    weights = counts.sum(axis=1)
    report["game_weighted_accuracy"] = float(
        counts[np.arange(len(counts)), probabilities.argmax(axis=1)].sum() / weights.sum()
    )
    conditional_win, draw = _factors(probabilities).T
    report["draw_log_loss_component"] = float(
        -(rates[:, 2] * np.log(draw) + rates[:, :2].sum(axis=1) * np.log1p(-draw)).mean()
    )
    report["decisive_log_loss_component"] = float(
        -(rates[:, 0] * np.log(conditional_win) + rates[:, 1] * np.log1p(-conditional_win)).mean()
    )
    report["seat1_score_rmse"] = float(np.sqrt(np.mean((expected - observed)**2)))
    if np.all(weights > 1):
        # Estimate the sampling variance of each empirical expected score.
        variance = (rates @ outcomes**2 - observed**2) / (weights - 1)
        net_mse = np.mean((expected - observed)**2 - variance)
        report["seat1_score_noise_adjusted_rmse"] = float(np.sqrt(max(0, net_mse)))
    report["predicted_close_maps"] = int(close.sum())
    report["predicted_close_score_rmse"] = (
        float(np.sqrt(np.mean((expected[close] - observed[close])**2))) if close.any() else None
    )
    report["predicted_strong_favorite_maps"] = int(tail.sum())
    report["strong_favorite_observed_mean_score"] = float(
        np.where(expected[tail] > .5, observed[tail], 1 - observed[tail]).mean()
    ) if tail.any() else None
    return report


def _evaluate(rows, predictions):
    counts = _targets(rows)
    baseline = _map_log_loss(counts, predictions[BASELINE])
    bootstrap = np.random.default_rng(20261204).integers(0, len(rows), (5000, len(rows)))
    results = {}
    for name, probabilities in predictions.items():
        difference = _map_log_loss(counts, probabilities) - baseline
        results[name] = {
            **_diagnostics(counts, probabilities),
            "log_loss_delta_vs_grid": float(difference.mean()),
            "paired_map_bootstrap_95": np.quantile(difference[bootstrap].mean(axis=1),
                                                   [.025, .975]).tolist(),
        }
    return results


def compare(dataset, output, folds, seed):
    _, rows = _dataset(dataset)
    development, test, partitions = training_splits(rows, folds, seed)
    paths = {name: output / name / "predictions.npz" for name in BASE_MODELS}
    dev_predictions = {name: _aligned(path, "dev", development) for name, path in paths.items()}
    test_predictions = {name: _aligned(path, "test", test) for name, path in paths.items()}
    counts = _targets(development)
    index = {row.family: i for i, row in enumerate(development)}
    postprocessed = {}
    source_selection = []
    for fitting, validation in partitions:
        train_index = [index[row.family] for row in fitting]
        valid_index = [index[row.family] for row in validation]
        left = {name: values[train_index] for name, values in dev_predictions.items()}
        right = {name: values[valid_index] for name, values in dev_predictions.items()}
        sources = _choose_sources(counts[train_index], left)
        source_selection.append(sources)
        parameters = _postprocess_fit(counts[train_index], left, *sources)
        for name, probabilities in _postprocess_predict(right, parameters).items():
            destination = postprocessed.setdefault(name, np.full_like(counts, np.nan))
            destination[valid_index] = probabilities
    sources = _choose_sources(counts, dev_predictions)
    parameters = _postprocess_fit(counts, dev_predictions, *sources)
    dev_predictions.update(postprocessed)
    cv = {name: _diagnostics(counts, values) for name, values in dev_predictions.items()}
    selected = min(cv, key=lambda name: cv[name]["log_loss"])
    test_predictions.update(_postprocess_predict(test_predictions, parameters))
    report = {
        "dataset": str(dataset.resolve()), "seed": seed, "folds": folds,
        "selection": selected, "postprocessing": parameters,
        "postprocessing_crossfit_sources": source_selection,
        "development_note": "Base model tuning and blend cross-fitting reuse this development set.",
        "development_oof": cv, "historical_holdout": _evaluate(test, test_predictions),
    }
    write_json(output / "comparison.json", report)
    print(f"Development selection: {selected}; parameters: {parameters}", flush=True)
    for name, result in cv.items():
        cv_loss = result["log_loss"]
        test_loss = report["historical_holdout"][name]["log_loss"]
        print(f"{name}: OOF {cv_loss:.6f}, historical holdout {test_loss:.6f}", flush=True)


def confirm(dataset, confirmation, output, device, batch_size):
    import torch

    from .model import PolytopiaFairnessCNN
    from .plato_logistic_experiments import logistic_designs
    from .train import _batches, _log_probabilities

    original, original_rows = _dataset(dataset)
    with np.load(confirmation, allow_pickle=False) as archive:
        metadata, rows = _prepared_examples(archive)
        designs = logistic_designs(archive, metadata["logistic_feature_names"])
    if any(metadata[key] != original[key] for key in ("config", "logistic_feature_names")):
        raise ValueError("The confirmation dataset must use the same rules and input features")
    if len(set(_family_names(rows))) != len(rows) or set(_family_names(rows)) & set(
        _family_names(original_rows)
    ):
        raise ValueError("Confirmation families must be unique and absent from the original maps")
    if not rows:
        raise ValueError("No confirmation layouts")
    report = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    if report["dataset"] != str(dataset.resolve()):
        raise ValueError("The saved selection used a different original dataset")
    predictions = {}
    for name in BASE_MODELS:
        if name.startswith("cnn-"):
            checkpoint = torch.load(output / name / "model.pt", map_location="cpu")
            model = PolytopiaFairnessCNN(**checkpoint["model_config"]).to(device)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            with torch.inference_mode():
                probabilities = np.concatenate([
                    _log_probabilities(model, board.to(device), players.to(device),
                                       mover.to(device)).exp().cpu().numpy()
                    for board, players, mover, _ in _batches(rows, batch_size)
                ])
        else:
            model = json.loads((output / name / "model.json").read_text(encoding="utf-8"))
            probabilities = designs[name].predict_rows(model, np.arange(len(rows)))
        predictions[name] = _validate_probabilities(probabilities, len(rows))
    predictions.update(_postprocess_predict(predictions, report["postprocessing"]))
    scores = _evaluate(rows, predictions)
    write_json(output / "confirmation.json", {
        "dataset": str(confirmation.resolve()), "selection": report["selection"], "models": scores,
    })
    for name, result in scores.items():
        print(f"{name}: fresh holdout {result['log_loss']:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("logistic", "cnn", "compare", "confirm"))
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=BASE_MODELS[:2], default=BASELINE)
    parser.add_argument("--logistic-model", choices=BASE_MODELS[2:])
    parser.add_argument("--l2", nargs="+", type=float, default=L2_GRID)
    parser.add_argument("--confirmation", type=Path)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--model-seed", type=int)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.stage == "logistic":
        fit_logistics(
            args.dataset, args.output, args.folds, args.seed, args.l2, args.logistic_model
        )
    elif args.stage == "cnn":
        fit(args.dataset, args.output / args.model, "win-only", folds=args.folds, seed=args.seed,
            model_seed=args.model_seed, epochs=args.epochs, batch_size=args.batch_size,
            learning_rate=args.learning_rate, device=args.device, export_predictions=True,
            residual_blocks=args.model == "cnn-residual")
    elif args.stage == "compare":
        compare(args.dataset, args.output, args.folds, args.seed)
    else:
        if args.confirmation is None:
            parser.error("confirm requires --confirmation")
        confirm(args.dataset, args.confirmation, args.output, args.device, args.batch_size)


if __name__ == "__main__":
    main()
