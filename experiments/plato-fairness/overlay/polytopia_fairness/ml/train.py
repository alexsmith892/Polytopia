"""Fit the fairness CNN to outcome counts from verified self-play matches."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

from ..config import Config
from ..storage import write_json
from .data import (
    FEATURE_NAMES,
    FEATURE_SCHEMA,
    MapExample,
    describe_split,
    load_examples,
    seat_swap_transform,
    training_splits,
)
from .model import OUTCOMES, PolytopiaFairnessCNN, _orient_board
from .reporting import write_loss_csv, write_loss_plot, write_model_report


class _SquareSymmetries(Dataset):
    """Present each board in all eight orientations without caching copies."""

    views_per_map = 8

    def __init__(self, maps: TensorDataset, *, orient_villages: bool = False):
        self.maps = maps
        self.orient_villages = orient_villages

    def __len__(self):
        return len(self.maps) * self.views_per_map

    def __getitem__(self, index):
        map_index, orientation = divmod(index, self.views_per_map)
        board, *labels = self.maps[map_index]
        quarter_turns, reflect = divmod(orientation, 2)
        if self.orient_villages:
            labels[-1] = _orient_board(labels[-1], quarter_turns, bool(reflect))
        return _orient_board(board, quarter_turns, bool(reflect)), *labels


def _batches(
    examples: list[MapExample], batch_size: int, generator=None, *, augment: bool = False,
    include_income: bool = False, include_villages: bool = False,
) -> DataLoader:
    targets = (
        (torch.tensor([row.income_gap for row in examples], dtype=torch.float32),)
        if include_income else ()
    )
    if include_villages:
        targets += (torch.from_numpy(np.stack([row.village_counts for row in examples])),)
    maps = TensorDataset(
        torch.from_numpy(np.stack([example.board for example in examples])),
        torch.from_numpy(np.stack([example.players for example in examples])),
        torch.tensor([[example.first_mover] for example in examples], dtype=torch.float32),
        torch.tensor([example.outcome_counts for example in examples], dtype=torch.int64),
        *targets,
    )
    data = _SquareSymmetries(maps, orient_villages=include_villages) if augment else maps
    return DataLoader(
        data, batch_size=batch_size, shuffle=generator is not None, generator=generator
    )


def _log_probabilities(model, board, players, mover):
    # Both seats use the same bot and policy, so the Elo difference is zero.
    elo = players.new_zeros((players.shape[0], 2))
    return model(board, players, elo, mover).log_softmax(dim=1)


def _batch_predictions(model, board, players, mover, targets, *, villages=False):
    if not targets:
        return _log_probabilities(model, board, players, mover), None
    elo = players.new_zeros((players.shape[0], 2))
    logits, auxiliary = model(board, players, elo, mover, return_income=not villages,
                              return_villages=villages)
    return logits.log_softmax(dim=1), auxiliary


def _village_log_loss(logits, counts):
    """Average outcome log loss over labeled villages and then over maps."""
    game_counts = counts.sum(dim=1)
    valid_tiles = game_counts > 0
    tile_loss = -(counts * logits.float().log_softmax(dim=1)).sum(dim=1) / game_counts.clamp_min(1)
    per_map = tile_loss.sum(dim=(1, 2)) / valid_tiles.sum(dim=(1, 2)).clamp_min(1)
    return per_map.sum(), valid_tiles.flatten(1).any(dim=1).sum()


def _classification_scores(confusion: list[list[int]]) -> dict:
    support = [sum(row) for row in confusion]
    predicted = [sum(column) for column in zip(*confusion, strict=True)]
    per_outcome = {}
    correct = 0
    for index, name in enumerate(OUTCOMES):
        tp = confusion[index][index]
        actual_count, predicted_count = support[index], predicted[index]
        per_outcome[name] = {
            "precision": tp / predicted_count if predicted_count else 0.0,
            "recall": tp / actual_count if actual_count else 0.0,
            "f1": 2 * tp / (actual_count + predicted_count)
            if actual_count + predicted_count
            else 0.0,
            "support": actual_count,
        }
        correct += tp
    return {
        "accuracy": correct / sum(support),
        **{
            f"macro_{metric}": sum(scores[metric] for scores in per_outcome.values())
            / len(OUTCOMES)
            for metric in ("precision", "recall", "f1")
        },
        "per_outcome": per_outcome,
        "confusion_matrix": confusion,
    }


@torch.no_grad()
def _evaluate(model, batches, device, baseline, predictions=None):
    model.eval()
    totals = torch.zeros(3, device=device)
    income_totals = torch.zeros(2, device=device)
    village_totals = torch.zeros(2, device=device)
    confusion = torch.zeros((len(OUTCOMES), len(OUTCOMES)), dtype=torch.int64, device=device)
    for batch in batches:
        board, players, mover, counts, *targets = (tensor.to(device) for tensor in batch)
        villages = model.village_head is not None
        log_probs, auxiliary = _batch_predictions(model, board, players, mover, targets,
                                                   villages=villages)
        if auxiliary is not None and villages:
            loss, labeled = _village_log_loss(auxiliary, targets[0])
            village_totals[0] += loss
            village_totals[1] += labeled
        elif auxiliary is not None:
            target = targets[0]
            valid = torch.isfinite(target)
            income_totals[0] += (auxiliary - target).abs().masked_fill(~valid, 0).sum()
            income_totals[1] += valid.sum()
        observed = counts / counts.sum(dim=1, keepdim=True)
        probabilities = log_probs.exp()
        if predictions is not None:
            predictions.append(probabilities)
        # Average across games within each map, then give each map equal weight.
        totals[0] -= (observed * log_probs).sum()
        totals[1] += (probabilities.square() - 2 * observed * probabilities).sum() + len(counts)
        totals[2] -= (observed * baseline.log()).sum()
        # Each map prediction applies to all observed games on that map.
        confusion.index_add_(1, log_probs.argmax(dim=1), counts.T.contiguous())
    log_loss, brier, baseline_loss = (totals / len(batches.dataset)).tolist()
    scores = {
        "log_loss": log_loss,
        "brier_score": brier,
        "base_rate_log_loss": baseline_loss,
        **_classification_scores(confusion.tolist()),
    }
    absolute_error, labeled_maps = income_totals.tolist()
    if labeled_maps:
        scores.update(
            income_mae=absolute_error / labeled_maps, income_labeled_maps=int(labeled_maps)
        )
    village_loss, labeled_maps = village_totals.tolist()
    if labeled_maps:
        scores.update(village_log_loss=village_loss / labeled_maps,
                      village_labeled_maps=int(labeled_maps))
    return scores


@dataclass
class _Fit:
    model: PolytopiaFairnessCNN
    optimizer: torch.optim.Optimizer
    batches: DataLoader
    baseline: torch.Tensor
    outcome_weight: int
    income_weight: float
    income_scale: float
    equal_map_weight: bool
    village_weight: float | None

    def train_epoch(self, device: str) -> float:
        self.model.train()
        accumulated_loss = torch.zeros((), device=device)
        for batch in self.batches:
            board, players, mover, counts, *targets = (tensor.to(device) for tensor in batch)
            self.optimizer.zero_grad()
            villages = self.village_weight is not None
            log_probs, auxiliary = _batch_predictions(self.model, board, players, mover, targets,
                                                       villages=villages)
            weights = counts / counts.sum(dim=1, keepdim=True) if self.equal_map_weight else counts
            loss_sum = -(weights * log_probs).sum()
            objective = loss_sum / weights.sum()
            if auxiliary is not None and villages:
                loss, labeled = _village_log_loss(auxiliary, targets[0])
                objective = objective + self.village_weight * loss / labeled.clamp_min(1)
            elif auxiliary is not None:
                target = targets[0]
                valid = torch.isfinite(target)
                clean_target = torch.where(valid, target, auxiliary.detach())
                auxiliary_loss = torch.nn.functional.smooth_l1_loss(
                    auxiliary / self.income_scale, clean_target / self.income_scale, reduction="sum"
                ) / valid.sum().clamp_min(1)
                objective = objective + self.income_weight * auxiliary_loss
            objective.backward()
            self.optimizer.step()
            accumulated_loss += loss_sum.detach()
        loss = accumulated_loss.item() / self.outcome_weight
        if not math.isfinite(loss):
            raise ValueError("Training loss became non-finite")
        return loss


def _pool_validation(fold_scores: list[dict], sizes: list[int]) -> dict:
    confusion = np.sum([score["confusion_matrix"] for score in fold_scores], axis=0)
    return {
        key: sum(score[key] * size for score, size in zip(fold_scores, sizes, strict=True))
        / sum(sizes)
        for key in ("log_loss", "brier_score", "base_rate_log_loss")
    } | _classification_scores(confusion.tolist())


def train(
    database: Path,
    output: Path = Path("results"),
    *,
    config_id: str | None = None,
    epochs: int = 20,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    seed: int = 20261129,
    device: str = "cpu",
    augment: bool = False,
    conv_channels: tuple[int, ...] | None = None,
    patience: int | None = None,
    feature_schema: str = FEATURE_SCHEMA,
    capital_pooling: bool = False,
    travel_pooling: bool = False,
    average_orientations: bool = False,
    factorized_outcomes: bool = False,
    residual_blocks: bool = False,
    extra_residual_convs: int = 0,
    linear_head: bool = False,
    export_predictions: bool = False,
    model_seed: int | None = None,
    folds: int = 5,
    prepared: tuple[str, Config, list[MapExample]] | None = None,
    income_round: int | None = None,
    income_weight: float = 0.2,
    village_classes: int = 0,
    village_weight: float = 0.2,
    swap_seats: bool = False,
    equal_map_weight: bool = False,
) -> dict:
    """Select the epoch by grouped cross-validation, then refit for the held-out test."""
    if output.exists():
        raise FileExistsError(f"Training output already exists: {output}")
    if epochs < 1 or batch_size < 1 or not 0 <= seed < 2**63:
        raise ValueError("Use positive epochs and batch size, and a seed in [0, 2**63)")
    if patience is not None and patience < 1:
        raise ValueError("Early-stopping patience must be positive")
    if folds < 2:
        raise ValueError("Cross-validation requires at least two requested folds")
    if model_seed is not None and not 0 <= model_seed < 2**63:
        raise ValueError("Model seed must be in [0, 2**63)")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive")
    if capital_pooling and travel_pooling:
        raise ValueError("Choose either capital or travel-time pooling")
    if income_round is not None and (
        prepared is None or income_round < 1 or not 0 < income_weight < math.inf
    ):
        raise ValueError("Provide prepared income targets, a positive round, and a positive weight")
    if village_classes and (village_classes not in (3, 5) or prepared is None
                            or income_round is not None or not 0 < village_weight < math.inf):
        raise ValueError("Provide prepared village targets with three or five classes and a positive weight")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment")
    if prepared is None:
        prepared = load_examples(database, config_id, feature_schema=feature_schema)
    config_id, config, examples = prepared
    if village_classes and any(
        row.village_counts is None or row.village_counts.shape != (village_classes, *row.board.shape[-2:])
        for row in examples
    ):
        raise ValueError("Village targets must align with the examples' boards and class count")
    development, test_examples, fold_examples = training_splits(examples, folds, seed)
    split_details = {"train": describe_split(development), "test": describe_split(test_examples)}
    print(
        f"Layout families development={len(split_details['train']['layout_families'])}, "
        f"test={len(split_details['test']['layout_families'])}, "
        f"validation folds={len(fold_examples)}",
        flush=True,
    )
    model_seed = seed if model_seed is None else model_seed
    views_per_map = _SquareSymmetries.views_per_map if augment else 1
    include_income = income_round is not None
    include_villages = bool(village_classes)

    board_channels, player_names = FEATURE_NAMES[feature_schema]
    model_config = {"map_channels": len(board_channels), "player_dim": len(player_names)}
    pooling = "grid"
    if conv_channels is not None:
        model_config["conv_channels"] = conv_channels
    if capital_pooling:
        pooling = "capital"
        model_config["capital_channels"] = (
            board_channels.index("tiles.capital=1"), board_channels.index("tiles.capital=2")
        )
    if travel_pooling:
        pooling = "travel-time"
        travel_planes = (
            "capital_1_turns", "capital_2_turns", "tiles.structure=1", "contested_village",
        )
        if not all(name in board_channels for name in travel_planes):
            raise ValueError("Travel-time pooling requires the v3 feature schema")
        model_config["travel_channels"] = tuple(
            board_channels.index(name) for name in travel_planes
        )
    if average_orientations:
        model_config["average_orientations"] = True
    if factorized_outcomes:
        model_config["factorized_outcomes"] = True
    if residual_blocks:
        model_config["residual_blocks"] = True
    if extra_residual_convs:
        model_config["extra_residual_convs"] = extra_residual_convs
    if linear_head:
        model_config["linear_head"] = True
    if include_income:
        model_config["income_head"] = True
    if include_villages:
        model_config["village_classes"] = village_classes
    if swap_seats:
        model_config["seat_swap"] = seat_swap_transform(feature_schema)

    def initialize_fit(rows: list[MapExample], details: dict) -> _Fit:
        torch.manual_seed(model_seed)
        generator = torch.Generator().manual_seed(model_seed)
        batches = _batches(
            rows, batch_size, generator, augment=augment, include_income=include_income,
            include_villages=include_villages,
        )
        income_scale = 1.0
        if include_income:
            gaps = np.asarray([row.income_gap for row in rows if math.isfinite(row.income_gap)])
            if not len(gaps):
                raise ValueError("No maps with income labels in a training fold")
            income_scale = max(1.0, float(np.sqrt(np.mean(gaps**2))))
        counts = torch.tensor([details["outcomes"][name] + 1 for name in OUTCOMES], device=device)
        baseline = counts / counts.sum()
        model = PolytopiaFairnessCNN(**model_config).to(device)
        if factorized_outcomes:
            with torch.no_grad():
                seat_1, seat_2, draw = baseline
                model.prediction_head[-1].bias.copy_(
                    torch.stack((seat_1.log() - seat_2.log(), torch.logit(draw)))
                )
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        weight = len(rows) if equal_map_weight else details["games"]
        return _Fit(model, optimizer, batches, baseline, weight * views_per_map,
                    income_weight, income_scale, equal_map_weight,
                    village_weight if include_villages else None)

    fold_reports = [
        {"train": describe_split(fitting), "validation": describe_split(validation), "history": []}
        for fitting, validation in fold_examples
    ]
    fold_runs = [
        (initialize_fit(fitting, fold["train"]),
         _batches(validation, batch_size, include_income=include_income,
                  include_villages=include_villages))
        for (fitting, validation), fold in zip(fold_examples, fold_reports, strict=True)
    ]
    fold_sizes = [len(validation) for _, validation in fold_examples]
    training_weight = sum(fit.outcome_weight for fit, _ in fold_runs)
    best_score = math.inf
    best_epoch = epochs
    empty_predictions = np.empty((0, len(OUTCOMES)), dtype=np.float32)
    best_predictions = empty_predictions
    history = []
    cv_epochs = epochs if fold_runs else 0
    for epoch in range(1, cv_epochs + 1):
        scores = []
        epoch_predictions = [] if export_predictions else None
        total_train_loss = 0.0
        for (fit, batches), fold in zip(fold_runs, fold_reports, strict=True):
            train_loss = fit.train_epoch(device)
            validation = _evaluate(fit.model, batches, device, fit.baseline, epoch_predictions)
            scores.append(validation)
            total_train_loss += train_loss * fit.outcome_weight
            fold["history"].append({
                "epoch": epoch, "train_log_loss": train_loss, "validation": validation,
            })
        validation = _pool_validation(scores, fold_sizes)
        train_loss = total_train_loss / training_weight
        score = validation["log_loss"]
        if not math.isfinite(score):
            raise ValueError(f"Cross-validation loss became non-finite at epoch {epoch}")
        if score < best_score:
            best_score, best_epoch = score, epoch
            if epoch_predictions is not None:
                best_predictions = torch.cat(epoch_predictions).cpu().numpy()
        history.append({"epoch": epoch, "train_log_loss": train_loss, "validation": validation})
        print(
            f"CV epoch {epoch}/{epochs} train {train_loss:.4f} validation {score:.4f}",
            flush=True,
        )
        if patience is not None and epoch - best_epoch >= patience:
            print(f"Early stopping at epoch {epoch}; selected epoch {best_epoch}", flush=True)
            break

    fold_runs.clear()
    refit = initialize_fit(development, split_details["train"])
    refit_history = []
    for epoch in range(1, best_epoch + 1):
        loss = refit.train_epoch(device)
        refit_history.append({"epoch": epoch, "train_log_loss": loss, "validation": None})
        print(f"Final fit epoch {epoch}/{best_epoch} train log loss {loss:.4f}", flush=True)
    model = refit.model
    parameters = sum(parameter.numel() for parameter in model.parameters())
    test_predictions = [] if export_predictions else None
    test = (
        _evaluate(model, _batches(test_examples, batch_size, include_income=include_income,
                                  include_villages=include_villages),
                  device, refit.baseline, test_predictions)
        if test_examples
        else None
    )
    feature_metadata = {
        "feature_schema": feature_schema,
        "board_channels": list(board_channels),
        "player_features": list(player_names),
    }
    report = {
        **feature_metadata,
        "database": str(database.resolve()),
        "config_id": config_id,
        "game_config": config.as_dict(),
        "outcomes": list(OUTCOMES),
        "parameters": parameters,
        "receptive_field": model.receptive_field,
        "training": {
            "epochs": len(history) if history else len(refit_history),
            "epoch_limit": epochs,
            "requested_folds": folds,
            "folds": len(fold_reports),
            "patience": patience,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seed": seed,
            "model_seed": model_seed,
            "device": device,
            "torch_version": str(torch.__version__),
            "augmentation": "rotations_and_reflections" if augment else "none",
            "views_per_map": views_per_map,
            "average_orientations": average_orientations,
            "pooling": pooling,
            "factorized_outcomes": factorized_outcomes,
            **({"residual_blocks": True} if residual_blocks else {}),
            **({"extra_residual_convs": extra_residual_convs} if extra_residual_convs else {}),
            **({"linear_head": True} if linear_head else {}),
            "swap_seats": swap_seats,
            "equal_map_weight": equal_map_weight,
            "income_round": income_round,
            "income_weight": income_weight if include_income else None,
            **({"village_classes": village_classes, "village_weight": village_weight}
               if include_villages else {}),
        },
        "splits": split_details,
        "selected_epoch": best_epoch,
        "history": history or refit_history,
        "folds": fold_reports,
        "refit_history": refit_history,
        "test": test,
    }
    checkpoint = {
        **feature_metadata,
        "schema_version": 1,
        "model_config": model_config,
        "model_state_dict": model.cpu().state_dict(),
        "outcomes": list(OUTCOMES),
        "report": report,
    }
    output.mkdir(parents=True, exist_ok=False)
    checkpoint_path, report_path = output / "model.pt", output / "metrics.json"
    loss_csv_path = output / "log-loss.csv"
    plot_path, summary_path = output / "log-loss.png", output / "model-report.html"
    predictions_path = output / "predictions.npz"
    try:
        torch.save(checkpoint, checkpoint_path)
        write_json(report_path, report)
        write_loss_csv(loss_csv_path, report)
        write_loss_plot(plot_path, report)
        write_model_report(summary_path, report, parameters)
        if test_predictions is not None:
            test_probabilities = (
                torch.cat(test_predictions).cpu().numpy() if test_predictions else empty_predictions
            )
            np.savez_compressed(
                predictions_path,
                dev_families=np.asarray(
                    [row.family for _, validation in fold_examples for row in validation],
                    dtype=str,
                ),
                dev_probabilities=best_predictions,
                test_families=np.asarray([row.family for row in test_examples], dtype=str),
                test_probabilities=test_probabilities,
            )
    except BaseException:
        for path in (
            checkpoint_path,
            report_path,
            loss_csv_path,
            plot_path,
            summary_path,
            predictions_path,
            output / "metrics.json.tmp",
        ):
            path.unlink(missing_ok=True)
        output.rmdir()
        raise
    return report
