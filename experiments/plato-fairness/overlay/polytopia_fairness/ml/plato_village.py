"""Train and compare village capture heads on the archived Plato campaigns."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..config import Config
from ..fresh import _load_plan, _read_result, _result_path, _state
from ..storage import json_digest, write_json
from .data import training_splits
from .model import OUTCOMES, PolytopiaFairnessCNN
from .plato_cnn import _check_comparison_split, _prepared_examples, fit_prepared
from .plato_model_experiments import _aligned, _diagnostics, _map_log_loss
from .train import _batches, _log_probabilities

VARIANTS = {"win-only": 0, "village-7": 3, "village-15": 5}
CLASSES = ("seat_1_by_7", "seat_2_by_7", "seat_1_round_8_to_15", "seat_2_round_8_to_15",
           "uncaptured_by_15")


def first_capture_classes(trace, villages):
    """Read successful capture actions on originally neutral village tiles."""
    first = {}
    for seat, round_index, family, source, target in trace:
        if round_index >= 15:
            break
        # The pinned action ABI uses family 8 for capture, including ruins and starfish.
        if family == 8 and source in villages and source not in first:
            if target != 0 or seat not in (1, 2):
                raise ValueError("Invalid capture action in the archived trace")
            first[source] = seat - 1 + 2 * (round_index >= 7)
    return [first.get(tile, 4) for tile in villages]


def prepare(dataset, output, campaigns):
    """Reuse the encoded maps and derive new outcome and capture counts from verified games."""
    if output.exists():
        raise FileExistsError(output)
    with np.load(dataset, allow_pickle=False) as archive:
        base = json.loads(archive["metadata"].item())
        families = archive["families"]
        expected_counts = archive["counts"]
    positions = {family: i for i, family in enumerate(families)}
    if len(positions) != len(families):
        raise ValueError("Expected unique layout families in the prepared dataset")
    base_plans = {source["plan_sha256"] for source in base["sources"]}
    used_plans = set()
    size = base["config"]["board_size"]
    capture = np.zeros((len(families), len(CLASSES), size * size), dtype=np.int32)
    counts = np.zeros_like(expected_counts)
    baseline_counts = np.zeros_like(expected_counts)
    starts, village_tiles, policy_seeds = {}, {}, {}
    sources = []
    for campaign in campaigns:
        plan = _load_plan(campaign)
        plan_sha = json_digest(plan)
        repeats = plan["replicates"]
        receipt = json.loads((campaign / "verification.json").read_text(encoding="utf-8"))
        if (plan["config"] != base["config"] or plan_sha in used_plans
                or receipt["incomplete_shards"]
                or receipt["completed_games"] != len(plan["maps"]) * repeats):
            raise ValueError(f"Expected a distinct, complete campaign with matching rules: {campaign}")
        sources.append({"campaign": str(campaign.resolve()), "plan_sha256": plan_sha,
                        "maps": len(plan["maps"]), "games_per_map": repeats})
        used_plans.add(plan_sha)
        for number, entry in enumerate(plan["maps"], 1):
            position = positions[entry["layout_family_id"]]
            map_id = entry["ordered_map_id"]
            if position not in starts:
                state = _state(campaign, entry)
                villages = ((state["tiles.structure"][0] == 1) & (state["tiles.capital"][0] == 0)
                            & (state["cities.owner"][0] == 0))
                starts[position] = entry
                village_tiles[position] = dict.fromkeys(np.flatnonzero(villages))
                policy_seeds[position] = set()
            elif entry != starts[position]:
                raise ValueError(f"Repeated layout has a different starting snapshot: {map_id}")
            villages = village_tiles[position]
            tiles = list(villages)
            for replicate in range(repeats):
                path = _result_path(campaign, map_id, replicate)
                game = _read_result(path, plan_sha, map_id, replicate)
                seeds = tuple(game["policy_seeds"])
                if seeds in policy_seeds[position]:
                    raise ValueError(f"Duplicate policy seeds: {path}")
                policy_seeds[position].add(seeds)
                outcome = OUTCOMES.index(game["outcome"])
                counts[position, outcome] += 1
                if plan_sha in base_plans:
                    baseline_counts[position, outcome] += 1
                capture[position, first_capture_classes(game["trace"], villages), tiles] += 1
            if number % 250 == 0:
                print(f"{campaign}: {number}/{len(plan['maps'])} layouts prepared", flush=True)
    if not base_plans <= used_plans or not np.array_equal(baseline_counts, expected_counts):
        raise ValueError("The archived base outcomes disagree with the prepared dataset")
    metadata = {"sources": sources, "maps": len(families), "games": int(counts.sum()),
                "config": base["config"], "classes": CLASSES,
                "capture_target_events": capture.sum(axis=(0, 2)).tolist()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        scratch = Path(temp) / "labels.npz"
        np.savez_compressed(scratch, families=families, counts=counts,
                            capture=capture.reshape(len(families), len(CLASSES), size, size),
                            metadata=json.dumps(metadata))
        scratch.replace(output)
    return metadata


def load_rows(dataset, labels):
    with np.load(dataset, allow_pickle=False) as archive:
        base, rows = _prepared_examples(archive)
    with np.load(labels, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        if (metadata["config"] != base["config"] or tuple(metadata["classes"]) != CLASSES
                or archive["families"].tolist() != [row.family for row in rows]):
            raise ValueError("The labels do not match the prepared layouts")
        rows = [replace(row, outcome_counts=tuple(counts.tolist()), village_counts=capture)
                for row, counts, capture in zip(rows, archive["counts"], archive["capture"], strict=True)]
    return metadata, rows


def fit(dataset, labels, output, variant, **options):
    metadata, rows = load_rows(dataset, labels)
    classes = VARIANTS[variant]
    if classes == 3:
        rows = [replace(row, village_counts=np.concatenate((
            row.village_counts[:2], row.village_counts[2:].sum(axis=0, keepdims=True),
        ))) for row in rows]
    return fit_prepared(labels, output, Config(**metadata["config"]), rows,
                        village_classes=classes, export_predictions=True, **options)


def _predict_fresh(path, rows):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = PolytopiaFairnessCNN(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.inference_mode():
        return np.concatenate([
            _log_probabilities(model, board, players, mover).exp().numpy()
            for board, players, mover, _ in _batches(rows, 32)
        ])


def _compare(rows, predictions):
    counts = np.array([row.outcome_counts for row in rows])
    bootstrap = np.random.default_rng(20261205).integers(0, len(rows), (5000, len(rows)))
    losses = {name: _map_log_loss(counts, p) for name, p in predictions.items()}
    scores = {}
    for name, probabilities in predictions.items():
        delta = losses[name] - losses["win-only"]
        scores[name] = dict(_diagnostics(counts, probabilities),
                            delta_vs_win_only=float(delta.mean()),
                            paired_95_interval=np.quantile(delta[bootstrap].mean(axis=1), [.025, .975]).tolist())
    delta = losses["village-15"] - losses["village-7"]
    return {"maps": len(rows), "games": int(counts.sum()), "scores": scores,
            "village_15_minus_7": float(delta.mean()),
            "village_15_minus_7_paired_95": np.quantile(delta[bootstrap].mean(axis=1), [.025, .975]).tolist()}


def summarize(dataset, labels, output, fresh_paths, model_seeds, *, folds, seed):
    metadata, rows = load_rows(dataset, labels)
    _, test, _ = training_splits(rows, folds, seed)
    occupied = {row.family for row in rows}
    fresh = []
    for path in fresh_paths:
        with np.load(path, allow_pickle=False) as archive:
            config, examples = _prepared_examples(archive)
        families = {row.family for row in examples}
        if config["config"] != metadata["config"] or families & occupied or len(families) != len(examples):
            raise ValueError(f"Confirmation layouts must be independent with matching rules: {path}")
        fresh.extend(examples)
        occupied.update(families)
    results = {}
    for model_seed in model_seeds:
        paths = {name: output / str(model_seed) / name for name in VARIANTS}
        reports = {name: json.loads((path / "metrics.json").read_text(encoding="utf-8"))
                   for name, path in paths.items()}
        for name, report in reports.items():
            _check_comparison_split(report, reports["win-only"])
            settings = report["training"]
            if settings["model_seed"] != model_seed or settings.get("village_classes", 0) != VARIANTS[name]:
                raise ValueError(f"Unexpected model settings: {paths[name]}")
        test_predictions = {name: _aligned(path / "predictions.npz", "test", test)
                            for name, path in paths.items()}
        scores = {"test": _compare(test, test_predictions), "cv": {}}
        for name, report in reports.items():
            epoch = report["selected_epoch"]
            scores["cv"][name] = {"selected_epoch": epoch,
                                  "log_loss": report["history"][epoch - 1]["validation"]["log_loss"]}
            if "village_log_loss" in report["test"]:
                scores["test"]["scores"][name]["village_log_loss"] = report["test"]["village_log_loss"]
        if fresh:
            scores["fresh"] = _compare(fresh, {name: _predict_fresh(path / "model.pt", fresh)
                                               for name, path in paths.items()})
        results[str(model_seed)] = scores
    report = {"data": metadata, "fresh_sources": [str(path.resolve()) for path in fresh_paths],
              "seeds": results}
    write_json(output / "comparison.json", report)
    print(f"Wrote {output / 'comparison.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("dataset", type=Path)
    prep.add_argument("output", type=Path)
    prep.add_argument("campaigns", type=Path, nargs="+")
    fit_parser = commands.add_parser("fit")
    summary = commands.add_parser("summarize")
    for command in (fit_parser, summary):
        command.add_argument("dataset", type=Path)
        command.add_argument("labels", type=Path)
        command.add_argument("output", type=Path)
        command.add_argument("--folds", type=int, default=5)
        command.add_argument("--seed", type=int, default=20261204)
    fit_parser.add_argument("variant", choices=VARIANTS)
    fit_parser.add_argument("--model-seed", type=int, required=True)
    fit_parser.add_argument("--epochs", type=int, default=20)
    fit_parser.add_argument("--batch-size", type=int, default=32)
    fit_parser.add_argument("--device", default="cpu")
    summary.add_argument("--fresh", type=Path, action="append", default=[])
    summary.add_argument("--model-seed", type=int, action="append", required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "prepare":
        print(json.dumps(prepare(**args), indent=2))
    elif command == "fit":
        fit(**args)
    else:
        args["fresh_paths"] = args.pop("fresh")
        args["model_seeds"] = args.pop("model_seed")
        summarize(**args)


if __name__ == "__main__":
    main()
