"""Fit the same predictor to matched labels and evaluate it under each policy."""

from collections import Counter
from pathlib import Path

import numpy as np
import torch

from ..paired import OUTCOMES, check_run, load_plan, read_artifact, read_result, result_path
from ..storage import write_json
from .data import EXPANSION_FEATURE_SCHEMA, MapExample, _cached_encoding, split_examples
from .model import PolytopiaFairnessCNN
from .train import _batches, _log_probabilities, train


def _paired_examples(db, run: Path):
    plan, hero, plato, matches = load_plan(db)
    check_run(run, plan)
    missing = [match for match in matches if not result_path(run, match).is_file()]
    if missing:
        raise ValueError(f"Plato run is incomplete: {len(missing)}/{len(matches)} games missing")
    hero_counts, plato_counts, maps = {}, {}, {}
    for match in matches:
        record = read_result(result_path(run, match), match, plan)
        hero_counts.setdefault(match.map_id, Counter())[match.hero_outcome] += 1
        plato_counts.setdefault(match.map_id, Counter())[record["result"]["outcome"]] += 1
        maps[match.map_id] = match
    if len({match.family for match in maps.values()}) < 3:
        raise ValueError("The paired comparison requires at least three layout families")

    hero_rows, plato_rows = [], []
    for map_id, match in sorted(maps.items(), key=lambda item: (item[1].family, item[0])):
        board, players, mover = _cached_encoding(
            read_artifact(db, match.observable_sha256),
            match.observable_sha256,
            hero.board_size,
            EXPANSION_FEATURE_SCHEMA,
        )
        for counts, rows in ((hero_counts, hero_rows), (plato_counts, plato_rows)):
            rows.append(
                MapExample(
                    match.family,
                    board,
                    players,
                    mover,
                    tuple(counts[map_id][outcome] for outcome in OUTCOMES),
                )
            )
    return plan, {
        "hero": (plan["hero_config_id"], hero, hero_rows),
        "plato": (plan["plato_config_id"], plato, plato_rows),
    }


@torch.no_grad()
def _predict(checkpoint: Path, maps: list[MapExample], device: str) -> np.ndarray:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = PolytopiaFairnessCNN(**saved["model_config"]).to(device)
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    return np.concatenate(
        [
            _log_probabilities(model, board.to(device), players.to(device), mover.to(device))
            .cpu()
            .numpy()
            for board, players, mover, _ in _batches(maps, 16)
        ]
    )


def _paired_interval(deltas: np.ndarray, families: list[str], seed: int) -> list[float]:
    _, family_index = np.unique(families, return_inverse=True)
    counts = np.bincount(family_index)
    totals = np.bincount(family_index, weights=deltas)
    draws = np.random.default_rng(seed).integers(len(counts), size=(2000, len(counts)))
    estimates = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def compare(
    db, database: Path, run: Path, output: Path, *, epochs: int, folds: int, seed: int, device: str
) -> dict:
    plan, pair = _paired_examples(db, run)
    output.mkdir(parents=True, exist_ok=False)
    held_out = {}
    fits = {}
    for name, prepared in pair.items():
        fits[name] = train(
            database,
            output / name,
            epochs=epochs,
            folds=folds,
            seed=seed,
            device=device,
            augment=True,
            patience=4,
            conv_channels=(16, 32, 64, 64),
            feature_schema=EXPANSION_FEATURE_SCHEMA,
            average_orientations=True,
            factorized_outcomes=True,
            prepared=prepared,
        )
        held_out[name] = split_examples(prepared[2], seed)["test"]

    predictions = {
        name: _predict(output / name / "model.pt", held_out["hero"], device) for name in fits
    }
    scores = {}
    for labels, examples in held_out.items():
        counts = np.array([row.outcome_counts for row in examples], dtype=np.float64)
        observed = counts / counts.sum(axis=1, keepdims=True)
        losses = {name: -(observed * logs).sum(axis=1) for name, logs in predictions.items()}
        delta = losses["plato"] - losses["hero"]
        scores[labels] = {
            "outcomes": dict(zip(OUTCOMES, counts.sum(axis=0).astype(int).tolist(), strict=True)),
            "predictors": {
                name: {
                    "log_loss": float(losses[name].mean()),
                    "brier_score": float(
                        (np.exp(2 * logs) - 2 * observed * np.exp(logs)).sum(axis=1).mean() + 1
                    ),
                }
                for name, logs in predictions.items()
            },
            "plato_minus_hero_log_loss": float(delta.mean()),
            "paired_95pct_interval": _paired_interval(
                delta, [row.family for row in examples], seed
            ),
        }
    report = {
        "plan": plan,
        "test_layout_families": fits["hero"]["splits"]["test"]["layout_families"],
        "test_maps": len(held_out["hero"]),
        "selected_epochs": {name: fit["selected_epoch"] for name, fit in fits.items()},
        "scores_by_test_policy": scores,
    }
    write_json(output / "comparison.json", report)
    return report
