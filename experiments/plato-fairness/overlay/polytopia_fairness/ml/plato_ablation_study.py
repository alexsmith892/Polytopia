"""Fit and evaluate feature and architecture ablations for Plato map screening."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..config import Config
from ..storage import json_digest, write_json
from .data import EXPANSION_FEATURE_SCHEMA, FEATURE_NAMES, RAW_FEATURE_SCHEMA, training_splits
from .model import PolytopiaFairnessCNN, _orient_board
from .plato_cnn import _prepared_examples, fit
from .plato_model_experiments import (
    BASELINE,
    _aligned,
    _blend,
    _dataset,
    _diagnostics,
    _evaluate,
    _family_names,
    _json_arrays,
    _map_log_loss,
    _targets,
    _validate_probabilities,
)
from .train import _SquareSymmetries, _batches, _log_probabilities, train

CNN_OPTIONS = {"cnn-linear-head": {"linear_head": True},
               "cnn-deeper": {"extra_residual_convs": 2}, "cnn-raw": {}}
MLP_WIDTHS = {"mlp-one-layer": (32,), "mlp-two-layer": (32, 16)}
RICH = "logistic-rich"
BLEND = "previous-cnn-logistic-blend"
SWAP = [1, 0, 2]
HYBRID = "residual-cnn-logistic"


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _designs(dataset, *, additions=False):
    from .plato_feature_experiments import additive_feature_designs, feature_designs

    with np.load(dataset, allow_pickle=False) as archive:
        metadata, rows = _prepared_examples(archive)
        designs = feature_designs(archive, metadata["logistic_feature_names"])
        if additions:
            designs.update(additive_feature_designs(archive, designs[RICH]))
    return metadata, rows, designs


def _indices(rows, folds, seed):
    index = {row.family: i for i, row in enumerate(rows)}

    def positions(examples):
        return np.asarray([index[row.family] for row in examples], dtype=int)

    development, test, partitions = training_splits(rows, folds, seed)
    if not test or not partitions:
        raise ValueError("Need training folds and a map-family test split")
    return positions(development), positions(test), [(positions(a), positions(b))
                                                      for a, b in partitions]


def _write_tabular(directory, rows, dev, test, dev_probabilities, test_probabilities, report):
    names = _family_names(rows)
    np.savez(directory / "predictions.npz", dev_families=names[dev],
             dev_probabilities=dev_probabilities, test_families=names[test],
             test_probabilities=test_probabilities)
    write_json(directory / "metrics.json", report)


def fit_ridge(dataset, output, folds, seed, selected):
    additions = any(name.startswith(f"{RICH}-plus-") for name in selected or ())
    _, rows, designs = _designs(dataset, additions=additions)
    development, test, partitions = _indices(rows, folds, seed)
    counts = _targets(rows)
    for name in selected or designs:
        design = designs[name]
        directory = output / name
        if directory.exists():
            raise FileExistsError(directory)
        best = (float("inf"), None, None)
        results = []
        for penalty in (.0001, .001, .01):
            probabilities = np.full_like(counts, np.nan)
            for fitting, validation in partitions:
                fit_ = design.fit_rows(fitting, counts, penalty)
                probabilities[validation] = design.predict_rows(fit_, validation)
            loss = float(_map_log_loss(counts[development], probabilities[development]).mean())
            results.append({"l2": penalty, "cv_log_loss": loss})
            print(f"{name} L2={penalty:g} CV log loss {loss:.6f}", flush=True)
            if loss < best[0]:
                best = (loss, penalty, probabilities[development])
        loss, penalty, probabilities = best
        model = design.fit_rows(development, counts, penalty)
        directory.mkdir(parents=True)
        write_json(directory / "model.json", _json_arrays(model))
        _write_tabular(directory, rows, development, test, probabilities,
                       design.predict_rows(model, test), {
                           "l2": penalty, "cv_log_loss": loss, "tuning": results,
                           "features": list(design.feature_names),
                           "parameters": int(model["weights"].size + model["intercept"].size),
                       })


def _network(features, widths):
    layers = []
    for hidden in widths:
        layers.extend((nn.Linear(features, hidden), nn.ReLU()))
        features = hidden
    return nn.Sequential(*layers, nn.Linear(features, 3))


class _MLPFit:
    def __init__(self, design, counts, fitting, widths, penalty, model_seed):
        features = torch.from_numpy(design.features[fitting]).float()
        self.signs = torch.from_numpy(design.signs).float()
        doubled = torch.cat((features, features * self.signs))
        self.mean = doubled.mean(0)
        self.scale = doubled.std(0, correction=0)
        self.scale[self.scale < 1e-7] = 1
        self.inputs = (doubled - self.mean) / self.scale
        counts = torch.from_numpy(counts[fitting]).float()
        rates = counts / counts.sum(1, keepdim=True)
        self.targets = torch.cat((rates, rates[:, SWAP]))
        torch.manual_seed(model_seed)
        self.generator = torch.Generator().manual_seed(model_seed)
        self.model = _network(features.shape[1], widths)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=.003, weight_decay=penalty)

    def step(self):
        for sample in torch.randperm(len(self.inputs), generator=self.generator).split(256):
            self.optimizer.zero_grad()
            logits = self.model(self.inputs[sample]).log_softmax(1)
            loss = -(self.targets[sample] * logits).sum(1).mean()
            loss.backward()
            self.optimizer.step()

    def predict(self, design, indices):
        return _mlp_probabilities(self.model, design.features[indices], self.signs,
                                  self.mean, self.scale)


@torch.inference_mode()
def _mlp_probabilities(model, features, signs, mean, scale):
    features = torch.from_numpy(features).float()
    native = model((features - mean) / scale).softmax(1)
    swapped = model((features * signs - mean) / scale).softmax(1)[:, SWAP]
    return ((native + swapped) / 2).numpy()


def fit_mlp(dataset, output, folds, seed, name, model_seed, epochs):
    _, rows, designs = _designs(dataset)
    development, test, partitions = _indices(rows, folds, seed)
    counts, design, widths = _targets(rows), designs[RICH], MLP_WIDTHS[name]
    directory = output / name
    if directory.exists():
        raise FileExistsError(directory)
    best = (float("inf"), None, None, None)
    sweep = []
    for penalty in (.001, .05):
        fits = [_MLPFit(design, counts, fitting, widths, penalty, model_seed)
                for fitting, _ in partitions]
        history = []
        for epoch in range(1, epochs + 1):
            probabilities = np.full_like(counts, np.nan)
            for run, (_, validation) in zip(fits, partitions, strict=True):
                run.step()
                probabilities[validation] = run.predict(design, validation)
            loss = float(_map_log_loss(counts[development], probabilities[development]).mean())
            history.append(loss)
            if loss < best[0]:
                best = loss, penalty, epoch, probabilities[development]
        sweep.append({"weight_decay": penalty, "cv_log_loss_by_epoch": history})
        print(f"{name} weight decay {penalty:g}, best CV loss {min(history):.6f}", flush=True)
    loss, penalty, epoch, probabilities = best
    run = _MLPFit(design, counts, development, widths, penalty, model_seed)
    for _ in range(epoch):
        run.step()
    directory.mkdir(parents=True)
    torch.save({"widths": widths, "mean": run.mean, "scale": run.scale,
                "signs": run.signs, "state_dict": run.model.state_dict()}, directory / "model.pt")
    _write_tabular(directory, rows, development, test, probabilities, run.predict(design, test), {
        "epoch": epoch, "weight_decay": penalty, "cv_log_loss": loss, "tuning": sweep,
        "model_seed": model_seed, "widths": widths, "features": list(design.feature_names),
        "parameters": sum(parameter.numel() for parameter in run.model.parameters()),
    })


def _select_inputs(rows, board_names, player_names):
    boards, players = FEATURE_NAMES[EXPANSION_FEATURE_SCHEMA]
    if tuple(board_names) == boards and tuple(player_names) == players:
        return rows
    board_index = [boards.index(name) for name in board_names]
    player_index = [players.index(name) for name in player_names]
    return [replace(row, board=row.board[board_index], players=row.players[:, player_index])
            for row in rows]


def fit_cnn(dataset, output, name, *, folds, seed, model_seed, epochs, batch_size, device):
    settings = dict(folds=folds, seed=seed, model_seed=model_seed, epochs=epochs,
                    batch_size=batch_size, device=device, export_predictions=True)
    if name == "cnn-raw":
        metadata, rows = _dataset(dataset)
        config = Config(**metadata["config"])
        rows = _select_inputs(rows, *FEATURE_NAMES[RAW_FEATURE_SCHEMA])
        train(dataset, output / name, prepared=(json_digest(config.as_dict()), config, rows),
              feature_schema=RAW_FEATURE_SCHEMA, conv_channels=(16, 32, 64, 64),
              swap_seats=True, augment=True, equal_map_weight=True, average_orientations=True,
              factorized_outcomes=True, patience=4, **settings)
    else:
        fit(dataset, output / name, "win-only", **CNN_OPTIONS[name], **settings)


def _load_cnn(path):
    data = torch.load(path / "model.pt", map_location="cpu")
    model = PolytopiaFairnessCNN(**data["model_config"])
    model.load_state_dict(data["model_state_dict"])
    return model.eval(), data


@torch.inference_mode()
def _predict_cnn(model, data, rows, batch_size):
    inputs = _select_inputs(rows, data["board_channels"], data["player_features"])
    return np.concatenate([_log_probabilities(model, board, players, mover).exp().numpy()
                           for board, players, mover, _ in _batches(inputs, batch_size)])


def _paired(rows, predictions, pairs):
    counts = _targets(rows)
    per_map = {model: _map_log_loss(counts, values) for model, values in predictions.items()}
    bootstrap = np.random.default_rng(20261205).integers(0, len(rows), (5000, len(rows)))
    contrasts = {}
    for left, right in pairs:
        delta = per_map[left] - per_map[right]
        contrasts[f"{left} vs {right}"] = {
            "delta": float(delta.mean()),
            "paired_map_bootstrap_95": np.quantile(delta[bootstrap].mean(axis=1),
                                                   [.025, .975]).tolist(),
        }
    return contrasts


def _holdout(dataset, original, original_families, *, additions=False):
    metadata, rows, designs = _designs(dataset, additions=additions)
    if any(original[key] != metadata[key] for key in ("config", "logistic_feature_names")):
        raise ValueError("Holdout uses a different game or input configuration")
    families = set(_family_names(rows))
    if not families or len(families) != len(rows) or families & original_families:
        raise ValueError("Holdout families must be distinct and absent from the training archive")
    return rows, designs, families


def _cnn_complexity(model, data):
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "head_parameters": sum(p.numel() for p in model.prediction_head.parameters()),
        "convolutions": sum(isinstance(layer, nn.Conv2d) for layer in model.modules()),
        "receptive_field": model.receptive_field,
        "board_channels": len(data["board_channels"]), "player_features_per_seat": len(
            data["player_features"]
        ),
    }


def evaluate(args):
    original, rows = _dataset(args.dataset)
    development, historical, _ = training_splits(rows, args.folds, args.seed)
    original_families = set(_family_names(rows))
    holdouts = {}
    if args.previous_fresh is not None:
        previous_rows, designs, families = _holdout(
            args.previous_fresh, original, original_families
        )
        holdouts["previous_holdout"] = (previous_rows, designs)
        original_families.update(families)
    if args.fresh is not None:
        fresh_rows, designs, _ = _holdout(args.fresh, original, original_families)
        holdouts["fresh_holdout"] = (fresh_rows, designs)

    cnn_paths = {BASELINE: args.reference / BASELINE}
    cnn_paths.update({name: args.output / name for name in args.cnn_models})
    ridge_models = sorted(path.parent.name for path in args.tabular.glob("logistic-*/metrics.json"))
    mlp_models = sorted(path.parent.name for path in args.tabular.glob("mlp-*/metrics.json"))
    tabular_paths = {name: args.tabular / name for name in (*ridge_models, *mlp_models)}
    paths = cnn_paths | tabular_paths
    dev = {name: _aligned(path / "predictions.npz", "dev", development)
           for name, path in paths.items()}
    old = {name: _aligned(path / "predictions.npz", "test", historical)
           for name, path in paths.items()}
    reference_rich = args.reference / RICH
    combination = _json(args.reference / "comparison.json")["postprocessing"]
    if (combination["cnn"], combination["logistic"]) != (BASELINE, RICH):
        raise ValueError("This study expects the previous grid and rich-logistic blend")
    weight = combination["cnn_weight"]
    old[BLEND] = _blend(old[BASELINE], _aligned(
        reference_rich / "predictions.npz", "test", historical
    ), weight)

    loaded_cnns = {name: _load_cnn(path) for name, path in cnn_paths.items()}
    complexity = {name: _cnn_complexity(*loaded) for name, loaded in loaded_cnns.items()}
    frozen_logistic = _json(reference_rich / "model.json")
    blend_parameters = np.size(frozen_logistic["weights"]) + len(frozen_logistic["intercept"]) + 1
    complexity[BLEND] = {"parameters": complexity[BASELINE]["parameters"] + blend_parameters,
                         "cnn_weight": weight}
    for name, path in tabular_paths.items():
        metrics = _json(path / "metrics.json")
        complexity[name] = {"parameters": metrics["parameters"],
                            "features": len(metrics["features"])}

    comparisons = {"development": {
        name: _diagnostics(_targets(development), values) for name, values in dev.items()
    }}
    pairs = [(name, BASELINE) for name in (*args.cnn_models, BLEND)]
    pairs.extend((name, RICH) for name in (*ridge_models, *mlp_models) if name != RICH)
    pairs.extend((name, BLEND) for name in (*args.cnn_models, *mlp_models))
    pairs.extend((("logistic-compact-routes", "logistic-compact"),
                  ("mlp-two-layer", "mlp-one-layer"), (BLEND, RICH), (BASELINE, RICH)))
    pairs = [(left, right) for left, right in pairs if left in old and right in old]

    def evaluate_split(split, examples, predictions):
        comparisons[split] = _evaluate(examples, predictions)
        comparisons[f"{split}_paired_differences"] = _paired(examples, predictions, pairs)
        for name, result in comparisons[split].items():
            print(f"{split} {name}: loss {result['log_loss']:.6f}", flush=True)

    evaluate_split("historical_holdout", historical, old)
    for split, (examples, designs) in holdouts.items():
        predictions = {name: _predict_cnn(*loaded, examples, args.batch_size)
                       for name, loaded in loaded_cnns.items()}
        indices = np.arange(len(examples))
        for name in ridge_models:
            predictions[name] = designs[name].predict_rows(
                _json(tabular_paths[name] / "model.json"), indices
            )
        for name in mlp_models:
            data = torch.load(tabular_paths[name] / "model.pt", map_location="cpu")
            features = designs[RICH].features
            model = _network(features.shape[1], data["widths"])
            model.load_state_dict(data["state_dict"])
            predictions[name] = _mlp_probabilities(
                model.eval(), features, data["signs"], data["mean"], data["scale"]
            )
        frozen_rich = designs[RICH].predict_rows(frozen_logistic, indices)
        predictions[BLEND] = _blend(predictions[BASELINE], frozen_rich, weight)
        for probabilities in predictions.values():
            _validate_probabilities(probabilities, len(examples))
        evaluate_split(split, examples, predictions)

    write_json(args.output / "ablation-report.json", {
        "folds": args.folds, "split_seed": args.seed,
        "model_seed": loaded_cnns[BASELINE][1]["report"]["training"]["model_seed"],
        "complexity": complexity, "scores": comparisons,
    })


def evaluate_additions(args):
    """Compare additive ridge fits to the same previously tuned rich baseline."""
    original, rows = _dataset(args.dataset)
    development, historical, _ = training_splits(rows, args.folds, args.seed)
    original_families = set(_family_names(rows))
    candidates = sorted(args.tabular.glob(f"{RICH}-plus-*/metrics.json"))
    groups = ("routes", "chains", "race-pressure", "tech-unlock", "all")
    if {path.parent.name for path in candidates} != {f"{RICH}-plus-{group}" for group in groups}:
        raise ValueError("Missing a fitted feature-addition candidate")
    paths = {RICH: args.reference / RICH}
    paths.update({path.parent.name: path.parent for path in candidates})
    metrics = {name: _json(path / "metrics.json") for name, path in paths.items()}
    pairs = [(name, RICH) for name in paths if name != RICH]
    pairs.append((f"{RICH}-plus-all", f"{RICH}-plus-chains"))
    results = {}

    def score(split, examples, predictions):
        outcome_counts = _targets(examples)
        results[split] = {name: _diagnostics(outcome_counts, values)
                          for name, values in predictions.items()}
        results[f"{split}_paired_differences"] = _paired(examples, predictions, pairs)
        for name, result in results[split].items():
            print(f"{split} {name}: log loss {result['log_loss']:.6f}", flush=True)

    for split, key, examples in (("development", "dev", development),
                                  ("historical_holdout", "test", historical)):
        score(split, examples, {name: _aligned(path / "predictions.npz", key, examples)
                                for name, path in paths.items()})

    for split, dataset in (("previous_holdout", args.previous_fresh),
                            ("fresh_holdout", args.fresh)):
        if dataset is None:
            continue
        examples, designs, families = _holdout(dataset, original, original_families, additions=True)
        original_families.update(families)
        indices = np.arange(len(examples))
        predictions = {name: designs[name].predict_rows(_json(path / "model.json"), indices)
                       for name, path in paths.items()}
        for probabilities in predictions.values():
            _validate_probabilities(probabilities, len(examples))
        score(split, examples, predictions)

    selected = min(results["development"], key=lambda n: results["development"][n]["log_loss"])
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "feature-additions-report.json", {
        "development_selection": selected, "split_seed": args.seed, "folds": args.folds,
        "features": {name: {"total": len(row["features"]), "l2": row["l2"],
                            "additions": row["features"][len(metrics[RICH]["features"]):]}
                     for name, row in metrics.items()},
        "scores": results,
    })


def evaluate_feature_blend(args):
    """Isolate village-chain features with the existing CNN and fixed blend weight."""
    original, rows = _dataset(args.dataset)
    development, historical, _ = training_splits(rows, args.folds, args.seed)
    original_families = set(_family_names(rows))
    chain_name = f"{RICH}-plus-chains"
    ridge = {RICH: args.tabular / RICH, chain_name: args.additions / chain_name}
    grid_path = args.reference / BASELINE
    configuration = _json(args.reference / "comparison.json")["postprocessing"]
    if (configuration["cnn"], configuration["logistic"]) != (BASELINE, RICH):
        raise ValueError("This study expects the previous grid and rich-logistic blend")
    weight = configuration["cnn_weight"]
    comparisons = {}
    base_blend, chain_blend = "grid-plus-rich", "grid-plus-rich-with-chains"

    def score(split, examples, grid, logistic):
        predicted = {base_blend: _blend(grid, logistic[RICH], weight),
                     chain_blend: _blend(grid, logistic[chain_name], weight)}
        counts = _targets(examples)
        comparisons[split] = {
            "models": {name: _diagnostics(counts, values) for name, values in predicted.items()},
            "paired": _paired(examples, predicted, [(chain_blend, base_blend)]),
        }
        before, after = (comparisons[split]["models"][name]["log_loss"] for name in predicted)
        print(f"{split}: fixed-weight blend log loss {before:.6f} -> {after:.6f}", flush=True)

    for split, key, examples in (("development", "dev", development),
                                  ("historical_holdout", "test", historical)):
        grid = _aligned(grid_path / "predictions.npz", key, examples)
        logistic = {name: _aligned(path / "predictions.npz", key, examples)
                    for name, path in ridge.items()}
        score(split, examples, grid, logistic)

    loaded = _load_cnn(grid_path)
    fitted = {name: _json(path / "model.json") for name, path in ridge.items()}
    for split, dataset in (("previous_holdout", args.previous_fresh),
                            ("fresh_holdout", args.fresh)):
        if dataset is None:
            continue
        examples, designs, families = _holdout(dataset, original, original_families, additions=True)
        original_families.update(families)
        grid = _predict_cnn(*loaded, examples, args.batch_size)
        logistic = {name: designs[name].predict_rows(model, np.arange(len(examples)))
                    for name, model in fitted.items()}
        score(split, examples, grid, logistic)

    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "feature-blend-report.json", {
        "cnn_weight": weight, "scores": comparisons,
        "note": "Exploratory follow-up using the same holdouts as the feature-addition study.",
    })


def _offset_data(path, logistic):
    from .plato_logistic_experiments import logistic_designs

    with np.load(path, allow_pickle=False) as archive:
        metadata, rows = _prepared_examples(archive)
        design = logistic_designs(archive, metadata["logistic_feature_names"])[RICH]
    probs = _validate_probabilities(design.predict_rows(logistic, np.arange(len(rows))), len(rows))
    return metadata, rows, probs


def _offset_holdout(path, logistic, expected, seen):
    metadata, rows, baseline = _offset_data(path, logistic)
    if any(metadata[key] != expected[key] for key in ("config", "logistic_feature_names")):
        raise ValueError(f"Incompatible game or feature schema in {path}")
    families = set(_family_names(rows))
    if not families or len(families) != len(rows) or families & seen:
        raise ValueError(f"Invalid or overlapping holdout families in {path}")
    seen.update(families)
    return rows, baseline


def _offset_batches(rows, probabilities, batch_size, generator=None):
    offsets = torch.from_numpy(np.log(np.clip(probabilities, 1e-15, 1))).float()
    maps = TensorDataset(*_batches(rows, batch_size).dataset.tensors, offsets)
    dataset = _SquareSymmetries(maps) if generator is not None else maps
    return DataLoader(dataset, batch_size=batch_size, shuffle=generator is not None,
                      generator=generator)


def _offset_log_probs(model, board, players, mover, offset):
    def score(view):
        advantage, draw = model.starting_logits(view, players, mover).unbind(dim=1)
        correction = torch.stack((advantage / 2, -advantage / 2, draw), dim=1)
        return (offset + correction).log_softmax(dim=1)

    if model.training or not model.average_orientations:
        return score(board)
    views = torch.stack([score(_orient_board(board, turns, reflect))
                         for turns in range(4) for reflect in (False, True)])
    return views.logsumexp(dim=0) - np.log(len(views))


@torch.inference_mode()
def _offset_predictions(model, batches, device):
    model.eval()
    return np.concatenate([
        _offset_log_probs(model, board.to(device), players.to(device), mover.to(device),
                          offset.to(device)).exp().cpu().numpy()
        for board, players, mover, _, offset in batches
    ])


def _training_families_match(checkpoint, development, historical):
    splits = checkpoint["report"]["splits"]
    for key, rows in (("train", development), ("test", historical)):
        if set(splits[key]["layout_families"]) != set(_family_names(rows)):
            raise ValueError(f"CNN reference uses a different {key} family split")


def fit_residual_hybrid(args):
    if not args.validation:
        raise ValueError("Residual fitting requires disjoint validation archives")
    if args.output.exists():
        raise FileExistsError(args.output)
    reference = args.reference / BASELINE / "model.pt"
    source = torch.load(reference, map_location="cpu")
    logistic = _json(args.reference / RICH / "model.json")
    metadata, rows, probabilities = _offset_data(args.dataset, logistic)
    dev, historical, _ = training_splits(rows, args.folds, args.seed)
    _training_families_match(source, dev, historical)
    index = {row.family: i for i, row in enumerate(rows)}
    train_probs = probabilities[[index[row.family] for row in dev]]
    seen = set(index)
    validated = [_offset_holdout(path, logistic, metadata, seen) for path in args.validation]
    validation = [row for part, _ in validated for row in part]
    validation_probs = np.concatenate([probs for _, probs in validated])

    cnn_config = {**source["model_config"], "linear_head": True}
    model = PolytopiaFairnessCNN(**cnn_config)
    encoder = {key: value for key, value in source["model_state_dict"].items()
               if not key.startswith("prediction_head.")}
    missing, unexpected = model.load_state_dict(encoder, strict=False)
    if set(missing) != {"prediction_head.0.weight", "prediction_head.0.bias"} or unexpected:
        raise ValueError("Unable to initialize the residual CNN from the original CNN checkpoint")
    nn.init.zeros_(model.prediction_head[0].weight)
    nn.init.zeros_(model.prediction_head[0].bias)
    device = args.device
    model.to(device)
    counts = _targets(validation)
    val_batches = _offset_batches(validation, validation_probs, args.batch_size)
    initial_probs = _offset_predictions(model, val_batches, device)
    if not np.allclose(initial_probs, validation_probs, atol=1e-6):
        raise RuntimeError("The zero residual should reproduce the fitted logistic probabilities")
    seed = source["report"]["training"]["model_seed"]
    generator = torch.Generator().manual_seed(seed)
    train_batches = _offset_batches(dev, train_probs, args.batch_size, generator)
    encoder_params = [value for name, value in model.named_parameters()
                      if not name.startswith("prediction_head.")]
    optimizer = torch.optim.AdamW([
        {"params": encoder_params, "lr": args.encoder_lr},
        {"params": model.prediction_head.parameters(), "lr": .001},
    ])
    best_loss = float(_map_log_loss(counts, initial_probs).mean())
    best_epoch = 0

    def weights():
        return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    best_weights = weights()
    history = [{"epoch": 0, "validation_log_loss": best_loss}]
    print(f"Initial frozen logistic validation log loss {best_loss:.6f}", flush=True)
    for epoch in range(1, (args.epochs or 20) + 1):
        model.train()
        total_loss = torch.zeros((), device=device)
        for batch in train_batches:
            board, players, mover, games, offset = (item.to(device) for item in batch)
            fractions = games / games.sum(dim=1, keepdim=True)
            optimizer.zero_grad(set_to_none=True)
            logits = _offset_log_probs(model, board, players, mover, offset)
            loss_sum = -(fractions * logits).sum()
            (loss_sum / len(board)).backward()
            optimizer.step()
            total_loss += loss_sum.detach()
        validation_predictions = _offset_predictions(model, val_batches, device)
        val_loss = float(_map_log_loss(counts, validation_predictions).mean())
        train_loss = total_loss.item() / len(train_batches.dataset)
        if not np.isfinite(val_loss) or not np.isfinite(train_loss):
            raise ValueError("Nonfinite hybrid loss")
        print(f"Epoch {epoch:2d} train {train_loss:.6f}, validation {val_loss:.6f}", flush=True)
        history.append({"epoch": epoch, "training_log_loss": train_loss,
                        "validation_log_loss": val_loss})
        if val_loss < best_loss:
            best_loss, best_epoch, best_weights = val_loss, epoch, weights()
        if epoch - best_epoch >= 5:
            break

    args.output.mkdir(parents=True)
    torch.save({"model_config": cnn_config, "model_state_dict": best_weights,
                "logistic_model": logistic, "model_seed": seed,
                "validation_paths": [str(path.resolve()) for path in args.validation],
                "board_channels": source["board_channels"],
                "player_features": source["player_features"]}, args.output / "model.pt")
    write_json(args.output / "training-report.json", {
        "training_archive": str(args.dataset.resolve()), "cnn_checkpoint": str(reference.resolve()),
        "logistic_checkpoint": str((args.reference / RICH / "model.json").resolve()),
        "split_seed": args.seed, "model_seed": seed, "selected_epoch": best_epoch,
        "encoder_learning_rate": args.encoder_lr,
        "training_maps": len(dev), "training_games": int(_targets(dev).sum()),
        "validation_maps": len(validation), "validation_games": int(counts.sum()),
        "history": history,
    })
    print(f"Selected epoch {best_epoch}, validation log loss {best_loss:.6f}", flush=True)


def evaluate_residual_hybrid(args):
    if args.fresh is None:
        raise ValueError("Residual evaluation requires a new confirmation archive")
    fitting = args.output
    report = _json(fitting / "training-report.json")
    candidates = {fitting: report}
    if args.alternative_fit is not None:
        alternative = _json(args.alternative_fit / "training-report.json")
        checks = ("training_archive", "cnn_checkpoint", "logistic_checkpoint", "split_seed",
                  "model_seed")
        if any(alternative[key] != report[key] for key in checks):
            raise ValueError("Both optimizer settings must use the same data and checkpoint")
        candidates[args.alternative_fit] = alternative
        fitting = min(candidates, key=lambda path: _selected_validation_loss(candidates[path]))
        report = candidates[fitting]
    device = args.device
    model, checkpoint = _load_cnn(fitting)
    model.to(device)
    logistic = checkpoint["logistic_model"]
    if logistic != _json(args.reference / RICH / "model.json"):
        raise ValueError("The reference must use the exact logistic model embedded in the hybrid")
    if report["training_archive"] != str(args.dataset.resolve()) or report["split_seed"] != args.seed:
        raise ValueError("The evaluation needs the original training archive and family split")
    frozen = _json(args.reference / "comparison.json")["postprocessing"]
    if (frozen["cnn"], frozen["logistic"]) != (BASELINE, RICH):
        raise ValueError("This study expects the original grid and rich-logistic blend")
    weight = frozen["cnn_weight"]
    grid, grid_checkpoint = _load_cnn(args.reference / BASELINE)
    if grid_checkpoint["report"]["training"]["model_seed"] != checkpoint["model_seed"]:
        raise ValueError("The reference CNN and hybrid must share their initializing checkpoint")
    original, rows, probs = _offset_data(args.dataset, logistic)
    dev, historical, _ = training_splits(rows, args.folds, args.seed)
    _training_families_match(grid_checkpoint, dev, historical)
    index = {row.family: i for i, row in enumerate(rows)}
    seen = set(index)
    for path in checkpoint["validation_paths"]:
        _offset_holdout(Path(path), logistic, original, seen)
    fresh, fresh_probs = _offset_holdout(args.fresh, logistic, original, seen)
    historical_probs = probs[[index[row.family] for row in historical]]

    def score(examples, baseline, grid_probs):
        residual = _offset_predictions(model, _offset_batches(examples, baseline, args.batch_size),
                                       device)
        predicted = {RICH: baseline, BASELINE: grid_probs,
                     BLEND: _blend(grid_probs, baseline, weight), HYBRID: residual}
        for p in predicted.values():
            _validate_probabilities(p, len(examples))
        counts = _targets(examples)
        pairs = [(HYBRID, name) for name in (BLEND, BASELINE, RICH)]
        return {"models": {name: _diagnostics(counts, p) for name, p in predicted.items()},
                "paired": _paired(examples, predicted, pairs)}

    grid_predictions = _aligned(args.reference / BASELINE / "predictions.npz", "test", historical)
    scores = {
        "historical_holdout": score(historical, historical_probs, grid_predictions),
        "fresh_holdout": score(fresh, fresh_probs, _predict_cnn(grid, grid_checkpoint, fresh,
                                                               args.batch_size)),
    }
    output = args.score_output or args.output
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "residual-hybrid-report.json", {
        "fresh_archive": str(args.fresh.resolve()), "training": report,
        "fixed_blend_cnn_weight": weight, "selected_fit": str(fitting.resolve()),
        "validation_choices": [{"directory": str(path.resolve()),
                                 "encoder_learning_rate": fit.get("encoder_learning_rate", .0003),
                                 "log_loss": _selected_validation_loss(fit)}
                                for path, fit in candidates.items()],
        **scores,
    })
    for split, result in scores.items():
        for name, metrics in result["models"].items():
            print(f"{split} {name}: log loss {metrics['log_loss']:.6f}", flush=True)


def _selected_validation_loss(report):
    return report["history"][report["selected_epoch"]]["validation_log_loss"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("ridge", "mlp", "cnn", "evaluate", "evaluate-additions",
                                           "evaluate-feature-blend", "residual-fit", "residual-score"))
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=(*CNN_OPTIONS, *MLP_WIDTHS))
    parser.add_argument("--ridge-models", nargs="+")
    parser.add_argument("--cnn-models", nargs="+", choices=CNN_OPTIONS, default=tuple(CNN_OPTIONS))
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--tabular", type=Path)
    parser.add_argument("--additions", type=Path)
    parser.add_argument("--fresh", type=Path)
    parser.add_argument("--validation", type=Path, nargs="+")
    parser.add_argument("--encoder-lr", type=float, default=.0003)
    parser.add_argument("--alternative-fit", type=Path)
    parser.add_argument("--score-output", type=Path)
    parser.add_argument("--previous-fresh", type=Path)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--model-seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model_seed = args.seed if args.model_seed is None else args.model_seed
    if args.epochs is not None and args.epochs < 1:
        parser.error("Use a positive epoch limit")
    if args.action == "ridge":
        fit_ridge(args.dataset, args.output, args.folds, args.seed, args.ridge_models)
    elif args.action == "mlp":
        if args.model not in MLP_WIDTHS:
            parser.error("Choose an MLP with --model")
        fit_mlp(args.dataset, args.output, args.folds, args.seed, args.model, model_seed,
                args.epochs or 45)
    elif args.action == "cnn":
        if args.model not in CNN_OPTIONS:
            parser.error("Choose a CNN with --model")
        fit_cnn(args.dataset, args.output, args.model, folds=args.folds, seed=args.seed,
                model_seed=model_seed, epochs=args.epochs or 20, batch_size=args.batch_size,
                device=args.device)
    elif args.action in {"residual-fit", "residual-score"}:
        if args.reference is None:
            parser.error("The residual study requires --reference")
        if args.action == "residual-fit":
            if not np.isfinite(args.encoder_lr) or args.encoder_lr <= 0:
                parser.error("Use a positive, finite encoder learning rate")
            fit_residual_hybrid(args)
        else:
            evaluate_residual_hybrid(args)
    else:
        if args.reference is None or args.tabular is None:
            parser.error("Evaluation requires --reference and --tabular")
        if args.action == "evaluate-additions":
            evaluate_additions(args)
        elif args.action == "evaluate-feature-blend":
            if args.additions is None:
                parser.error("Blend evaluation requires --additions")
            evaluate_feature_blend(args)
        else:
            evaluate(args)


if __name__ == "__main__":
    main()
