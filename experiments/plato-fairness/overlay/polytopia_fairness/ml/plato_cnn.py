"""Prepare Plato labels and compare logistic regression with three CNNs."""

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from ..config import Config
from ..fresh import _load_plan, _read_result, _result_path, _state
from ..simulation import make_engine
from ..storage import family_id, file_digest, json_digest, write_json
from .data import (
    EXPANSION_FEATURE_SCHEMA,
    UPSTREAM_COMMIT,
    MapExample,
    describe_split,
    encode_observable,
    training_splits,
)
from .logistic import L2_GRID, _metrics, _predict_matrix, extract_features, fit_multinomial
from .model import OUTCOMES
from .train import train

ROUNDS = (5, 7)
VARIANTS = {"win-only": None, "round-5": 5, "round-7": 7}
LOGISTIC = "logistic"
POOLING = ("grid", "capital", "travel-time")


@dataclass
class _MapLabels:
    entry: dict
    board: np.ndarray
    players: np.ndarray
    mover: float
    logistic_features: np.ndarray
    counts: np.ndarray = field(default_factory=lambda: np.zeros(len(OUTCOMES), dtype=int))
    sums: np.ndarray = field(default_factory=lambda: np.zeros(len(ROUNDS)))
    coverage: np.ndarray = field(default_factory=lambda: np.zeros(len(ROUNDS), dtype=int))
    seeds: set[tuple[int, int]] = field(default_factory=set)


def replay_income(engine, initial: dict, trace: list) -> np.ndarray:
    """Read both recurring incomes from the same state after each full round."""
    engine.import_(initial)
    remaining = iter(enumerate(ROUNDS))
    index, target_round = next(remaining)
    gaps = np.full(len(ROUNDS), np.nan)
    for seat, round_number, *move in trace:
        state = engine.scalars()
        if (seat, round_number) != (state["current_player"][0], state["turn"][0]):
            raise ValueError("Archived trace seat or round diverged")
        if round_number == target_round:
            gaps[index] = int(engine.income(1)[0]) - int(engine.income(2)[0])
            snapshot = next(remaining, None)
            if snapshot is None:
                return gaps
            index, target_round = snapshot
        if engine.step(*np.asarray(move, dtype=np.int32).reshape(3, 1))[0]:
            raise ValueError("Archived trace contains a rejected action")
    if engine.scalars()["turn"][0] == target_round:
        gaps[index] = int(engine.income(1)[0]) - int(engine.income(2)[0])
    return gaps


def prepare(campaigns: list[Path], output: Path, max_maps: int | None = None) -> dict:
    """Encode starts once and derive outcome counts and both income means by replay."""
    if output.exists():
        raise FileExistsError(output)
    if max_maps is not None and max_maps < 1:
        raise ValueError("Map limit must be positive")

    sources = []
    maps: dict[str, _MapLabels] = {}
    config = None
    feature_names = None
    for run in campaigns:
        plan = _load_plan(run)
        rules = Config(**plan["config"])
        rules.validate()
        if rules.upstream_commit != UPSTREAM_COMMIT or (config is not None and rules != config):
            raise ValueError("Campaigns must share the pinned rules and Plato policy")
        if config is None:
            config = rules
            engine = make_engine(config, 1)
        plan_sha = json_digest(plan)
        entries = plan["maps"][:max_maps]
        sources.append({"campaign": str(run.resolve()), "plan_sha256": plan_sha,
                        "maps": len(entries), "games_per_map": plan["replicates"]})
        for number, entry in enumerate(entries, 1):
            map_id = entry["ordered_map_id"]
            family = entry["layout_family_id"]
            initial = _state(run, entry)
            observable = run / "maps" / map_id / "observable.npz"
            if file_digest(observable) != entry["observable_sha256"]:
                raise ValueError(f"Observable snapshot hash mismatch: {map_id}")
            labels = maps.get(family)
            if labels is None:
                with np.load(observable, allow_pickle=False) as state:
                    board, player, mover = encode_observable(
                        state, config.board_size, feature_schema=EXPANSION_FEATURE_SCHEMA
                    )
                layout_path = observable.with_name("layout.npz")
                with np.load(layout_path, allow_pickle=False) as layout_archive:
                    layout = dict(layout_archive)
                starting_capitals = initial["tiles.capital"][0]
                if family_id(SimpleNamespace(**layout), config.board_size) != family or any(
                    starting_capitals[tile] != seat
                    for seat, tile in enumerate(layout["capitals"], 1)
                ):
                    raise ValueError(f"Layout does not match the saved start: {map_id}")
                features, names = extract_features(layout)
                names.append("first_mover")
                if feature_names is not None and names != feature_names:
                    raise ValueError(f"Logistic feature schema changed for map {map_id}")
                feature_names = names
                labels = maps[family] = _MapLabels(
                    entry, board, player, mover, np.append(features, mover)
                )
            elif any(labels.entry[key] != entry[key] for key in (
                "ordered_map_id", "initial_state_sha256", "observable_sha256",
            )):
                raise ValueError(f"Mismatched starting position for repeated map family {family}")
            for replicate in range(plan["replicates"]):
                path = _result_path(run, map_id, replicate)
                record = _read_result(path, plan_sha, map_id, replicate)
                policy_seeds = tuple(record["policy_seeds"])
                if policy_seeds in labels.seeds:
                    raise ValueError(f"Duplicate game seeds for map family {family}: {path}")
                labels.seeds.add(policy_seeds)
                labels.counts[OUTCOMES.index(record["outcome"])] += 1
                try:
                    gaps = replay_income(engine, initial, record["trace"])
                except ValueError as exc:
                    raise ValueError(f"{path}: {exc}") from exc
                present = np.isfinite(gaps)
                labels.coverage += present
                labels.sums[present] += gaps[present]
            if number % 100 == 0 or number == len(entries):
                print(f"{run}: prepared {number}/{len(entries)} maps", flush=True)
    if config is None or len(maps) < 3:
        raise ValueError("The CNN comparison needs at least three completed map families")
    rows = list(maps.values())
    counts = np.stack([row.counts for row in rows])
    coverage = np.stack([row.coverage for row in rows])
    gaps = np.divide(np.stack([row.sums for row in rows]), coverage, where=coverage > 0,
                     out=np.full(coverage.shape, np.nan))
    metadata = {
        "schema_version": 1, "config": config.as_dict(), "sources": sources,
        "feature_schema": EXPANSION_FEATURE_SCHEMA, "rounds": ROUNDS,
        "logistic_feature_names": feature_names,
        "maps": len(maps), "games": int(counts.sum()),
        "games_with_income": dict(
            zip(map(str, ROUNDS), coverage.sum(axis=0).tolist(), strict=True)
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as temporary:
        scratch = Path(temporary.name)
        try:
            np.savez(
                temporary, metadata=json.dumps(metadata), families=list(maps),
                boards=[row.board for row in rows], players=[row.players for row in rows],
                movers=[row.mover for row in rows], counts=counts, gaps=gaps, coverage=coverage,
                logistic_features=np.stack([row.logistic_features for row in rows]),
            )
            temporary.close()
            scratch.replace(output)
        finally:
            scratch.unlink(missing_ok=True)
    return metadata


def _prepared_examples(archive, income_round: int | None = None):
    metadata = json.loads(archive["metadata"].item())
    if (metadata["schema_version"], metadata["feature_schema"], tuple(metadata["rounds"])) != (
        1, EXPANSION_FEATURE_SCHEMA, ROUNDS
    ):
        raise ValueError("Unexpected prepared Plato dataset schema")
    rows = [
        MapExample(str(family), board, players, float(mover), tuple(counts.tolist()),
                   float(gaps[ROUNDS.index(income_round)]) if income_round else math.nan)
        for family, board, players, mover, counts, gaps in zip(
            archive["families"], archive["boards"], archive["players"], archive["movers"],
            archive["counts"], archive["gaps"], strict=True,
        )
    ]
    return metadata, rows


def fit(dataset: Path, output: Path, variant: str, *, pooling: str = "grid", **options) -> dict:
    income_round = VARIANTS[variant]
    with np.load(dataset, allow_pickle=False) as archive:
        metadata, rows = _prepared_examples(archive, income_round)
    return fit_prepared(dataset, output, Config(**metadata["config"]), rows,
                        pooling=pooling, income_round=income_round, **options)


def fit_prepared(dataset, output, config, rows, *, pooling="grid", **options):
    if pooling not in POOLING:
        raise ValueError(f"Unknown pooling method: {pooling}")
    return train(
        dataset, output, prepared=(json_digest(config.as_dict()), config, rows),
        swap_seats=True, augment=True, equal_map_weight=True,
        conv_channels=(16, 32, 64, 64), feature_schema=EXPANSION_FEATURE_SCHEMA,
        capital_pooling=pooling == "capital", travel_pooling=pooling == "travel-time",
        average_orientations=True, factorized_outcomes=True, patience=4, **options,
    )


def fit_logistic(dataset: Path, output: Path, *, folds: int, seed: int) -> dict:
    if output.exists():
        raise FileExistsError(output)
    with np.load(dataset, allow_pickle=False) as archive:
        metadata, rows = _prepared_examples(archive)
        if "logistic_features" not in archive:
            raise ValueError("Prepare this dataset again to include logistic features")
        features = archive["logistic_features"]
    names = metadata["logistic_feature_names"]
    counts = np.asarray([row.outcome_counts for row in rows], dtype=float)
    indices = {row.family: i for i, row in enumerate(rows)}
    development, test, partitions = training_splits(rows, folds, seed)
    if not partitions or not test:
        raise ValueError("Need validation folds and a layout-family test split")
    signs = np.array([
        -1 if name.endswith("_seat1_minus_seat2") or name in {
            "village_access_difference_x_opponent_proximity", "first_mover",
        } else 1 for name in names
    ])
    outcome_order = [1, 0, 2]

    def positions(examples):
        return np.array([indices[row.family] for row in examples])

    def fit_rows(index, penalty):
        x, y = features[index], counts[index]
        return fit_multinomial(
            np.concatenate((x, x * signs)), np.concatenate((y, y[:, outcome_order])), penalty
        )

    def predict_rows(model, index):
        x = features[index]
        return (_predict_matrix(model, x) + _predict_matrix(model, x * signs)[:, outcome_order]) / 2

    dev_index = positions(development)
    fold_indices = [
        (positions(fitting), positions(validation)) for fitting, validation in partitions
    ]
    candidates = []
    for penalty in L2_GRID:
        predictions = np.full(counts.shape, np.nan)
        for fitting, validation in fold_indices:
            predictions[validation] = predict_rows(fit_rows(fitting, penalty), validation)
        score = _metrics(counts[dev_index], predictions[dev_index])["log_loss"]
        candidates.append({"l2": penalty, "cv_log_loss": score})
        print(f"Logistic L2={penalty:g}, validation log loss={score:.4f}", flush=True)
    selected = min(candidates, key=lambda candidate: candidate["cv_log_loss"])
    model = fit_rows(dev_index, selected["l2"])
    test_index = positions(test)
    metrics = _metrics(counts[test_index], predict_rows(model, test_index))
    report = {
        "database": str(dataset.resolve()), "outcomes": list(OUTCOMES), "feature_names": names,
        "splits": {"train": describe_split(development), "test": describe_split(test)},
        "folds": [{"train": describe_split(a), "validation": describe_split(b)}
                  for a, b in partitions],
        "training": {"seed": seed, "equal_map_weight": True},
        "selected_l2": selected["l2"], "cv_log_loss": selected["cv_log_loss"],
        "regularization_grid": candidates,
        "test": {**metrics, "brier_score": metrics["multiclass_brier"]},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".logistic-") as temporary:
        artifacts = Path(temporary) / "artifacts"
        artifacts.mkdir()
        write_json(artifacts / "model.json", {
            "feature_names": names, "seat_swap_signs": signs.tolist(), "outcomes": list(OUTCOMES),
            **{key: model[key].tolist() for key in ("mean", "scale", "weights", "intercept")},
        })
        write_json(artifacts / "metrics.json", report)
        artifacts.rename(output)
    return report


def _check_comparison_split(report: dict, baseline: dict) -> None:
    if (report["splits"] != baseline["splits"] or report["database"] != baseline["database"]
            or [fold["validation"] for fold in report["folds"]]
            != [fold["validation"] for fold in baseline["folds"]]):
        raise ValueError("Models must share the same dataset, validation folds, and test maps")


def summarize(output: Path, *, with_logistic: bool = False) -> dict:
    names = [*VARIANTS, LOGISTIC] if with_logistic else VARIANTS
    reports = {
        variant: json.loads((output / variant / "metrics.json").read_text(encoding="utf-8"))
        for variant in names
    }
    baseline = reports["win-only"]
    results = {}
    for variant, report in reports.items():
        _check_comparison_split(report, baseline)
        if variant == LOGISTIC:
            selection = {"selected_l2": report["selected_l2"], "cv_log_loss": report["cv_log_loss"]}
        else:
            selected = report["history"][report["selected_epoch"] - 1]
            selection = {"selected_epoch": report["selected_epoch"],
                         "cv_log_loss": selected["validation"]["log_loss"]}
        results[variant] = {
            **selection,
            "test": report["test"],
            "test_log_loss_vs_win_only": report["test"]["log_loss"] - baseline["test"]["log_loss"],
        }
        if with_logistic:
            results[variant]["test_log_loss_vs_logistic"] = (
                report["test"]["log_loss"] - reports[LOGISTIC]["test"]["log_loss"]
            )
    comparison = {
        "selected_by_cv_log_loss": min(results, key=lambda name: results[name]["cv_log_loss"]),
        "held_out_maps": baseline["splits"]["test"]["maps"],
        "held_out_games": baseline["splits"]["test"]["games"],
        "variants": results,
    }
    write_json(output / "comparison.json", comparison)
    return comparison


def summarize_pooling(output: Path, baseline_path: Path) -> dict:
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    reports = {"grid": baseline}
    reports.update({
        name: json.loads((output / name / "metrics.json").read_text(encoding="utf-8"))
        for name in POOLING[1:]
    })

    def settings(report):
        return {key: value for key, value in report["training"].items()
                if key not in {"epochs", "pooling"}}

    results = {}
    for name, report in reports.items():
        _check_comparison_split(report, baseline)
        if (report["training"].get("pooling", "grid") != name
                or report["training"]["income_round"] is not None
                or report["feature_schema"] != baseline["feature_schema"]
                or settings(report) != settings(baseline)):
            raise ValueError(f"Pooling variant {name} must use the grid model's settings")
        epoch = report["selected_epoch"]
        results[name] = {
            "selected_epoch": epoch,
            "cv_log_loss": report["history"][epoch - 1]["validation"]["log_loss"],
            "test": report["test"],
            "test_log_loss_vs_grid": report["test"]["log_loss"] - baseline["test"]["log_loss"],
        }
    comparison = {
        "baseline": str(baseline_path.resolve()),
        "selected_by_cv_log_loss": min(results, key=lambda name: results[name]["cv_log_loss"]),
        "held_out_maps": baseline["splits"]["test"]["maps"],
        "held_out_games": baseline["splits"]["test"]["games"],
        "pooling": results,
    }
    write_json(output / "comparison.json", comparison)
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("output", type=Path)
    prepare_parser.add_argument("campaigns", type=Path, nargs="+")
    prepare_parser.add_argument("--max-maps", type=int, help="Limit each campaign for a canary")
    fit_parser = commands.add_parser("fit")
    fit_parser.add_argument("dataset", type=Path)
    fit_parser.add_argument("output", type=Path)
    fit_parser.add_argument("variant", choices=VARIANTS)
    fit_parser.add_argument("--epochs", type=int, default=20)
    fit_parser.add_argument("--folds", type=int, default=5)
    fit_parser.add_argument("--batch-size", type=int, default=32)
    fit_parser.add_argument("--seed", type=int, default=20261204)
    fit_parser.add_argument("--device", default="cpu")
    fit_parser.add_argument("--pooling", choices=POOLING, default="grid")
    logistic_parser = commands.add_parser("fit-logistic")
    logistic_parser.add_argument("dataset", type=Path)
    logistic_parser.add_argument("output", type=Path)
    logistic_parser.add_argument("--folds", type=int, default=5)
    logistic_parser.add_argument("--seed", type=int, default=20261204)
    compare_parser = commands.add_parser("summarize")
    compare_parser.add_argument("output", type=Path)
    compare_parser.add_argument("--with-logistic", action="store_true")
    pooling_parser = commands.add_parser("summarize-pooling")
    pooling_parser.add_argument("output", type=Path)
    pooling_parser.add_argument("--baseline", type=Path, required=True, help="Grid CNN metrics")
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.campaigns, args.output, args.max_maps)
    elif args.command == "fit":
        result = fit(args.dataset, args.output, args.variant, epochs=args.epochs, folds=args.folds,
                     batch_size=args.batch_size, seed=args.seed, device=args.device,
                     pooling=args.pooling)
        result = {"selected_epoch": result["selected_epoch"], "test": result["test"]}
    elif args.command == "fit-logistic":
        result = fit_logistic(args.dataset, args.output, folds=args.folds, seed=args.seed)
        result = {"selected_l2": result["selected_l2"], "test": result["test"]}
    elif args.command == "summarize":
        result = summarize(args.output, with_logistic=args.with_logistic)
    else:
        result = summarize_pooling(args.output, args.baseline)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
