"""Fit the fairness CNN to outcome counts from verified self-play matches."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

from ..storage import write_json
from .data import (
    FEATURE_NAMES,
    FEATURE_SCHEMA,
    MapExample,
    describe_split,
    load_examples,
    long_game_threshold,
    seat_swap_channels,
    split_examples,
    validation_folds,
)
from .model import OUTCOMES, PolytopiaFairnessCNN, _orient_board
from .reporting import write_loss_csv, write_loss_plot, write_model_report

GAME_LENGTH_LOSS_WEIGHT = 0.25


class _SquareSymmetries(Dataset):
    """Present each board in all eight orientations without caching copies."""

    views_per_map = 8

    def __init__(self, maps: TensorDataset):
        self.maps = maps

    def __len__(self):
        return len(self.maps) * self.views_per_map

    def __getitem__(self, index):
        map_index, orientation = divmod(index, self.views_per_map)
        board, *targets = self.maps[map_index]
        quarter_turns, reflect = divmod(orientation, 2)
        return _orient_board(board, quarter_turns, bool(reflect)), *targets


def _batches(
    examples: list[MapExample], batch_size: int, generator=None, *, augment: bool = False,
    game_length_auxiliary: bool = False,
) -> DataLoader:
    long_games = ()
    if game_length_auxiliary:
        long_games = (torch.tensor([example.long_games for example in examples]),)
    maps = TensorDataset(
        torch.from_numpy(np.stack([example.board for example in examples])),
        torch.from_numpy(np.stack([example.players for example in examples])),
        torch.tensor([[example.first_mover] for example in examples], dtype=torch.float32),
        torch.tensor([example.outcome_counts for example in examples], dtype=torch.int64),
        *long_games,
    )
    data = _SquareSymmetries(maps) if augment else maps
    return DataLoader(
        data, batch_size=batch_size, shuffle=generator is not None, generator=generator
    )


def _log_probabilities(model, board, players, mover):
    # Both seats use the same bot and policy, so the Elo difference is zero.
    elo = players.new_zeros((players.shape[0], 2))
    return model(board, players, elo, mover).log_softmax(dim=1)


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


def _draw_scores(rows: np.ndarray) -> dict[str, float]:
    probability, actual_draws, games = rows.T
    by_score = np.argsort(-probability)
    ordered = probability[by_score]
    thresholds = np.r_[ordered[:-1] != ordered[1:], True]
    true_positives = actual_draws[by_score].cumsum()[thresholds]
    predicted = games[by_score].cumsum()[thresholds]
    total_draws = actual_draws.sum()
    precision = true_positives / predicted
    average_precision = (
        np.dot(precision, np.diff(true_positives, prepend=0)) / total_draws if total_draws else 0.0
    )
    return {
        "mean_probability": float(np.dot(probability, games) / games.sum()),
        "observed_rate": float(total_draws / games.sum()),
        "brier_score": float(np.sum(
            actual_draws * (1 - probability)**2 + (games - actual_draws) * probability**2
        ) / games.sum()),
        "average_precision": float(average_precision),
    }


@torch.no_grad()
def _evaluate(model, batches, device, baseline):
    model.eval()
    totals = torch.zeros(3, device=device)
    confusion = torch.zeros((len(OUTCOMES), len(OUTCOMES)), dtype=torch.int64, device=device)
    draw_rows = []
    for board, players, mover, counts in batches:
        board, players, mover, counts = (
            tensor.to(device) for tensor in (board, players, mover, counts)
        )
        log_probs = _log_probabilities(model, board, players, mover)
        observed = counts / counts.sum(dim=1, keepdim=True)
        probabilities = log_probs.exp()
        draw_rows.append(torch.stack((probabilities[:, 2], counts[:, 2], counts.sum(dim=1)), dim=1))
        # Average across games within each map, then give each map equal weight.
        totals[0] -= (observed * log_probs).sum()
        totals[1] += (probabilities.square() - 2 * observed * probabilities).sum() + len(counts)
        totals[2] -= (observed * baseline.log()).sum()
        # Each map prediction applies to all observed games on that map.
        confusion.index_add_(1, log_probs.argmax(dim=1), counts.T.contiguous())
    log_loss, brier, baseline_loss = (totals / len(batches.dataset)).tolist()
    draws = torch.cat(draw_rows).cpu().double().numpy()
    return {
        "log_loss": log_loss,
        "brier_score": brier,
        "base_rate_log_loss": baseline_loss,
        "draw_probabilities": _draw_scores(draws),
        **_classification_scores(confusion.tolist()),
    }, draws


@dataclass
class _Fit:
    model: PolytopiaFairnessCNN
    optimizer: torch.optim.Optimizer
    batches: DataLoader
    baseline: torch.Tensor
    game_views: int

    def train_epoch(self, device: str) -> tuple[float, float | None]:
        self.model.train()
        accumulated_loss = torch.zeros((), device=device)
        accumulated_auxiliary = torch.zeros((), device=device)
        for batch in self.batches:
            board, players, mover, counts, *auxiliary = (tensor.to(device) for tensor in batch)
            self.optimizer.zero_grad()
            # Each recorded game contributes a likelihood term.
            if auxiliary:
                logits, long_game_logits = self.model.training_logits_with_game_length(
                    board, players, mover
                )
                log_probs = logits.log_softmax(dim=1)
                games = counts.sum(dim=1)
                auxiliary_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    long_game_logits, auxiliary[0] / games, weight=games, reduction="sum"
                )
                accumulated_auxiliary += auxiliary_loss.detach()
            else:
                log_probs = _log_probabilities(self.model, board, players, mover)
                auxiliary_loss = 0.0
            loss_sum = -(counts * log_probs).sum()
            ((loss_sum + GAME_LENGTH_LOSS_WEIGHT * auxiliary_loss) / counts.sum()).backward()
            self.optimizer.step()
            accumulated_loss += loss_sum.detach()
        loss = accumulated_loss.item() / self.game_views
        length_loss = (
            accumulated_auxiliary.item() / self.game_views
            if self.model.game_length_auxiliary else None
        )
        if not math.isfinite(loss) or (length_loss is not None and not math.isfinite(length_loss)):
            raise ValueError("Training loss became non-finite")
        return loss, length_loss


def _pool_validation(fold_scores: list[dict], sizes: list[int], draws: list[np.ndarray]) -> dict:
    confusion = np.sum([score["confusion_matrix"] for score in fold_scores], axis=0)
    return {
        key: sum(score[key] * size for score, size in zip(fold_scores, sizes, strict=True))
        / sum(sizes)
        for key in ("log_loss", "brier_score", "base_rate_log_loss")
    } | _classification_scores(confusion.tolist()) | {
        "draw_probabilities": _draw_scores(np.concatenate(draws)),
    }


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
    average_orientations: bool = False,
    factorized_outcomes: bool = False,
    seat_symmetry: bool = False,
    village_pooling: bool = False,
    game_length_auxiliary: bool = False,
    model_seed: int | None = None,
    folds: int = 5,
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
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment")
    config_id, config, examples = load_examples(
        database, config_id, feature_schema=feature_schema,
        game_length_auxiliary=game_length_auxiliary,
    )
    test_examples = split_examples(examples, seed)["test"]
    test_families = {example.family for example in test_examples}
    development = [example for example in examples if example.family not in test_families]
    fold_examples = validation_folds(development, folds, seed)
    split_details = {"train": describe_split(development), "test": describe_split(test_examples)}
    print(
        f"Layout families development={len(split_details['train']['layout_families'])}, "
        f"test={len(test_families)}, validation folds={len(fold_examples)}",
        flush=True,
    )
    model_seed = seed if model_seed is None else model_seed
    views_per_map = _SquareSymmetries.views_per_map if augment else 1

    board_channels, player_names = FEATURE_NAMES[feature_schema]
    model_config = {"map_channels": len(board_channels), "player_dim": len(player_names)}
    if conv_channels is not None:
        model_config["conv_channels"] = conv_channels
    if capital_pooling:
        model_config["capital_channels"] = (
            board_channels.index("tiles.capital=1"), board_channels.index("tiles.capital=2")
        )
    if average_orientations:
        model_config["average_orientations"] = True
    if factorized_outcomes:
        model_config["factorized_outcomes"] = True
    if seat_symmetry:
        model_config["seat_permutation"], model_config["seat_signed_channels"] = seat_swap_channels(
            board_channels
        )
    if village_pooling:
        if "contested_village" not in board_channels:
            raise ValueError("Village pooling requires v3 expansion or v4 opening features")
        model_config["village_pool_channels"] = tuple(board_channels.index(name) for name in (
            "tiles.structure=1", "tiles.capital=1", "tiles.capital=2", "expansion_advantage",
            "contested_village",
        ))
    if game_length_auxiliary:
        model_config["game_length_auxiliary"] = True

    def initialize_fit(rows: list[MapExample], details: dict) -> _Fit:
        torch.manual_seed(model_seed)
        generator = torch.Generator().manual_seed(model_seed)
        batches = _batches(
            rows, batch_size, generator, augment=augment,
            game_length_auxiliary=game_length_auxiliary,
        )
        counts = torch.tensor([details["outcomes"][name] + 1 for name in OUTCOMES], device=device)
        baseline = counts / counts.sum()
        model = PolytopiaFairnessCNN(**model_config).to(device)
        with torch.no_grad():
            if factorized_outcomes:
                seat_1, seat_2, draw = baseline
                model.prediction_head[-1].bias[:2].copy_(
                    torch.stack((seat_1.log() - seat_2.log(), torch.logit(draw)))
                )
            if game_length_auxiliary:
                rate = (sum(row.long_games for row in rows) + 1) / (details["games"] + 2)
                model.prediction_head[-1].bias[2] = math.log(rate / (1 - rate))
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        return _Fit(model, optimizer, batches, baseline, details["games"] * views_per_map)

    fold_reports = [
        {"train": describe_split(fitting), "validation": describe_split(validation), "history": []}
        for fitting, validation in fold_examples
    ]
    fold_runs = [
        (initialize_fit(fitting, fold["train"]), _batches(validation, batch_size))
        for (fitting, validation), fold in zip(fold_examples, fold_reports, strict=True)
    ]
    fold_sizes = [len(validation) for _, validation in fold_examples]
    training_game_views = sum(fit.game_views for fit, _ in fold_runs)
    best_score = math.inf
    best_epoch = epochs
    history = []
    cv_epochs = epochs if fold_runs else 0
    for epoch in range(1, cv_epochs + 1):
        scores = []
        draw_rows = []
        total_train_loss = 0.0
        total_auxiliary_loss = 0.0
        for (fit, batches), fold in zip(fold_runs, fold_reports, strict=True):
            train_loss, length_loss = fit.train_epoch(device)
            validation, draws = _evaluate(fit.model, batches, device, fit.baseline)
            scores.append(validation)
            draw_rows.append(draws)
            total_train_loss += train_loss * fit.game_views
            if length_loss is not None:
                total_auxiliary_loss += length_loss * fit.game_views
            fold["history"].append({
                "epoch": epoch, "train_log_loss": train_loss, "validation": validation,
                "train_game_length_log_loss": length_loss,
            })
        validation = _pool_validation(scores, fold_sizes, draw_rows)
        train_loss = total_train_loss / training_game_views
        score = validation["log_loss"]
        if not math.isfinite(score):
            raise ValueError(f"Cross-validation loss became non-finite at epoch {epoch}")
        if score < best_score:
            best_score, best_epoch = score, epoch
        history.append({
            "epoch": epoch, "train_log_loss": train_loss, "validation": validation,
            "train_game_length_log_loss": (
                total_auxiliary_loss / training_game_views if game_length_auxiliary else None
            ),
        })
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
        loss, length_loss = refit.train_epoch(device)
        refit_history.append({
            "epoch": epoch, "train_log_loss": loss, "validation": None,
            "train_game_length_log_loss": length_loss,
        })
        print(f"Final fit epoch {epoch}/{best_epoch} train log loss {loss:.4f}", flush=True)
    model = refit.model
    test = (
        _evaluate(model, _batches(test_examples, batch_size), device, refit.baseline)[0]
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
            "factorized_outcomes": factorized_outcomes,
            "seat_symmetry": seat_symmetry,
            "village_pooling": village_pooling,
            "game_length_auxiliary": game_length_auxiliary,
            "long_game_threshold_rounds": (
                long_game_threshold(config.round_cap) if game_length_auxiliary else None
            ),
            "game_length_loss_weight": GAME_LENGTH_LOSS_WEIGHT if game_length_auxiliary else None,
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
    try:
        torch.save(checkpoint, checkpoint_path)
        write_json(report_path, report)
        write_loss_csv(loss_csv_path, report)
        write_loss_plot(plot_path, report)
        write_model_report(summary_path, report, sum(p.numel() for p in model.parameters()))
    except BaseException:
        for path in (
            checkpoint_path,
            report_path,
            loss_csv_path,
            plot_path,
            summary_path,
            output / "metrics.json.tmp",
        ):
            path.unlink(missing_ok=True)
        output.rmdir()
        raise
    return report
