"""Fit the fairness CNN to outcome counts from verified self-play matches."""

import math
from copy import deepcopy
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
    split_examples,
)
from .model import OUTCOMES, PolytopiaFairnessCNN, _orient_board
from .reporting import write_loss_csv, write_loss_plot, write_model_report


class _SquareSymmetries(Dataset):
    """Present each board in all eight orientations without caching copies."""

    views_per_map = 8

    def __init__(self, maps: TensorDataset):
        self.maps = maps

    def __len__(self):
        return len(self.maps) * self.views_per_map

    def __getitem__(self, index):
        map_index, orientation = divmod(index, self.views_per_map)
        board, players, mover, counts = self.maps[map_index]
        quarter_turns, reflect = divmod(orientation, 2)
        return _orient_board(board, quarter_turns, bool(reflect)), players, mover, counts


def _batches(
    examples: list[MapExample], batch_size: int, generator=None, *, augment: bool = False
) -> DataLoader:
    maps = TensorDataset(
        torch.from_numpy(np.stack([example.board for example in examples])),
        torch.from_numpy(np.stack([example.players for example in examples])),
        torch.tensor([[example.first_mover] for example in examples], dtype=torch.float32),
        torch.tensor([example.outcome_counts for example in examples], dtype=torch.int64),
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


@torch.no_grad()
def _evaluate(model, batches, device, baseline):
    model.eval()
    totals = torch.zeros(3, device=device)
    confusion = torch.zeros((len(OUTCOMES), len(OUTCOMES)), dtype=torch.int64, device=device)
    for board, players, mover, counts in batches:
        board, players, mover, counts = (
            tensor.to(device) for tensor in (board, players, mover, counts)
        )
        log_probs = _log_probabilities(model, board, players, mover)
        observed = counts / counts.sum(dim=1, keepdim=True)
        probabilities = log_probs.exp()
        # Average across games within each map, then give each map equal weight.
        totals[0] -= (observed * log_probs).sum()
        totals[1] += (probabilities.square() - 2 * observed * probabilities).sum() + len(counts)
        totals[2] -= (observed * baseline.log()).sum()
        # Each map prediction applies to all observed games on that map.
        confusion.index_add_(1, log_probs.argmax(dim=1), counts.T.contiguous())
    log_loss, brier, baseline_loss = (totals / len(batches.dataset)).tolist()
    return {
        "log_loss": log_loss,
        "brier_score": brier,
        "base_rate_log_loss": baseline_loss,
        **_classification_scores(confusion.tolist()),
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
    model_seed: int | None = None,
) -> dict:
    """Fit with AdamW, choose an epoch by validation log loss, and save the result."""
    if output.exists():
        raise FileExistsError(f"Training output already exists: {output}")
    if epochs < 1 or batch_size < 1 or not 0 <= seed < 2**63:
        raise ValueError("Use positive epochs and batch size, and a seed in [0, 2**63)")
    if patience is not None and patience < 1:
        raise ValueError("Early-stopping patience must be positive")
    if model_seed is not None and not 0 <= model_seed < 2**63:
        raise ValueError("Model seed must be in [0, 2**63)")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment")
    config_id, config, examples = load_examples(database, config_id, feature_schema=feature_schema)
    splits = split_examples(examples, seed)
    split_details = {name: describe_split(rows) for name, rows in splits.items()}
    print(
        "Layout families "
        + ", ".join(
            f"{name}={len(split['layout_families'])}" for name, split in split_details.items()
        ),
        flush=True,
    )
    model_seed = seed if model_seed is None else model_seed
    torch.manual_seed(model_seed)
    generator = torch.Generator().manual_seed(model_seed)
    train_batches = _batches(splits["train"], batch_size, generator, augment=augment)
    views_per_map = _SquareSymmetries.views_per_map if augment else 1
    game_views_per_epoch = split_details["train"]["games"] * views_per_map
    validation_batches = (
        _batches(splits["validation"], batch_size) if splits["validation"] else None
    )
    train_counts = split_details["train"]["outcomes"]
    baseline = torch.tensor([train_counts[name] + 1 for name in OUTCOMES], device=device)
    baseline = baseline / baseline.sum()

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
    model = PolytopiaFairnessCNN(**model_config).to(device)
    if factorized_outcomes:
        with torch.no_grad():
            seat_1, seat_2, draw = baseline
            model.prediction_head[-1].bias.copy_(
                torch.stack((seat_1.log() - seat_2.log(), torch.logit(draw)))
            )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    best_score = math.inf
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        accumulated_loss = torch.zeros((), device=device)
        for board, players, mover, counts in train_batches:
            board, players, mover, counts = (
                tensor.to(device) for tensor in (board, players, mover, counts)
            )
            optimizer.zero_grad()
            # Weight by games so replicates contribute individual likelihood terms.
            loss_sum = -(counts * _log_probabilities(model, board, players, mover)).sum()
            (loss_sum / counts.sum()).backward()
            optimizer.step()
            accumulated_loss += loss_sum.detach()
        train_loss = accumulated_loss.item() / game_views_per_epoch
        validation = (
            _evaluate(model, validation_batches, device, baseline)
            if validation_batches is not None
            else None
        )
        score = validation["log_loss"] if validation is not None else train_loss
        if not math.isfinite(train_loss) or not math.isfinite(score):
            raise ValueError(f"Training loss became non-finite at epoch {epoch}")
        if validation is None or score < best_score:
            best_score, best_epoch = score, epoch
            best_weights = deepcopy(model.state_dict())
        history.append({"epoch": epoch, "train_log_loss": train_loss, "validation": validation})
        progress = f"Epoch {epoch}/{epochs} train log loss {train_loss:.4f}"
        if validation is not None:
            progress += f" validation log loss {score:.4f}"
        print(progress, flush=True)
        if patience is not None and validation is not None and epoch - best_epoch >= patience:
            print(f"Early stopping at epoch {epoch}; selected epoch {best_epoch}", flush=True)
            break

    model.load_state_dict(best_weights)
    test = (
        _evaluate(model, _batches(splits["test"], batch_size), device, baseline)
        if splits["test"]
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
            "epochs": len(history),
            "epoch_limit": epochs,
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
        },
        "splits": split_details,
        "selected_epoch": best_epoch,
        "history": history,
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
