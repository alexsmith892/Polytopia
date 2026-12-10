"""Fit or rescore the village-aware CNN on the recorded Plato splits."""

import argparse
import json
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch

from polytopia_fairness.config import Config
from polytopia_fairness.ml.data import (
    MULTINOMIAL_FEATURE_SCHEMA,
    MapExample,
    describe_split,
    encode_observable,
    split_examples,
    validation_folds,
)
from polytopia_fairness.ml.model import OUTCOMES, PolytopiaFairnessCNN
from polytopia_fairness.ml.train import _batches, _evaluate, train
from polytopia_fairness.storage import file_digest, json_digest, write_json

COMMIT = "543164e6d4add13402bcca95478275d47c6ff5fd"
SPLIT_SEED = 20261204
MODEL_SEEDS = (20261204, 20261205)
FOLDS = 5
HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "map-screening/plato-training-and-evaluation.zip"
BASELINE = HERE.parent / "plato-fairness/results/120k-refit-comparison.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(root, source, output, labels=None, limit=None):
    with np.load(source, allow_pickle=False) as data:
        metadata = json.loads(data["metadata"].item())
        families = data["families"]
        old_boards, old_players, movers = (data[key] for key in ("boards", "players", "movers"))
        counts = data["counts"]
    if labels is not None:
        with np.load(labels, allow_pickle=False) as data:
            label_metadata = json.loads(data["metadata"].item())
            if (
                not np.array_equal(families, data["families"])
                or metadata["config"] != label_metadata["config"]
            ):
                raise ValueError("The 120k outcome counts do not match the original layout order")
            counts = data["counts"]
            if (
                len(families) != 4000
                or counts.shape != (4000, 3)
                or not np.all(counts.sum(1) == 30)
            ):
                raise ValueError("Expected 4,000 training families with 30 games each")
    elif len(families) not in (200, 250, 360) or not np.all(counts.sum(1) == 12):
        raise ValueError("Expected one of the verified external test sets with 12 games per map")

    snapshots = {}
    for receipt in metadata["sources"]:
        source_path = PurePosixPath(receipt["campaign"])
        if "polytopia-plato-20261204" not in source_path.parts:
            raise ValueError("Unexpected campaign path in the archived receipt")
        prefix = source_path.parts.index("polytopia-plato-20261204")
        campaign = root.resolve().joinpath(*source_path.parts[prefix + 1 :]).resolve()
        if not campaign.is_relative_to(root.resolve()):
            raise ValueError(f"Campaign path is outside the archive: {campaign}")
        plan = read_json(campaign / "plan.json")
        if (
            json_digest(plan) != receipt["plan_sha256"]
            or plan["config"] != metadata["config"]
            or len(plan["maps"]) != receipt["maps"]
        ):
            raise ValueError(f"Campaign plan differs from the verified dataset: {campaign}")
        for entry in plan["maps"]:
            family = entry["layout_family_id"]
            snapshot = campaign / "maps" / entry["ordered_map_id"] / "observable.npz"
            if family in snapshots:
                raise ValueError(f"Duplicate layout family in the source campaigns: {family}")
            snapshots[family] = (snapshot, entry["observable_sha256"])
    if len(families) != len(snapshots) or set(families) != snapshots.keys():
        raise ValueError("The archived snapshot and outcome files cover different families")

    boards, players = [], []
    for index, family in enumerate(families[:limit]):
        snapshot, digest = snapshots[family]
        if file_digest(snapshot) != digest:
            raise ValueError(f"Archived snapshot checksum mismatch: {snapshot}")
        board, player, mover = encode_observable(
            snapshot, metadata["config"]["board_size"], feature_schema=MULTINOMIAL_FEATURE_SCHEMA
        )
        if (
            board.shape != (49, 14, 14)
            or player.shape != (2, 68)
            or not np.isfinite(board).all()
            or not np.isfinite(player).all()
            or mover != movers[index]
            or not np.array_equal(board[:47], old_boards[index])
            or not np.array_equal(player[:, :28], old_players[index])
        ):
            raise ValueError(f"v5 did not preserve the verified v3 inputs for {family}")
        boards.append(board)
        players.append(player)
        if (index + 1) % 250 == 0:
            print(f"Encoded {index + 1}/{len(families)} verified map starts", flush=True)
    n = len(boards)
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".partial.npz")
    np.savez(
        pending,
        config=json.dumps(metadata["config"]),
        families=families[:n],
        counts=counts[:n],
        movers=movers[:n],
        boards=np.stack(boards),
        players=np.stack(players),
        source_commit=COMMIT,
        feature_schema=MULTINOMIAL_FEATURE_SCHEMA,
    )
    pending.replace(output)
    print(f"{output}: {n} map starts, {int(counts[:n].sum())} games", flush=True)


def load_dataset(path):
    with np.load(path, allow_pickle=False) as data:
        if (
            data["source_commit"].item() != COMMIT
            or data["feature_schema"].item() != MULTINOMIAL_FEATURE_SCHEMA
        ):
            raise ValueError(f"Unexpected encoding in {path}")
        config = Config(**json.loads(data["config"].item()))
        examples = [
            MapExample(str(family), board, player, float(mover), tuple(counts.tolist()))
            for family, board, player, mover, counts in zip(
                data["families"],
                data["boards"],
                data["players"],
                data["movers"],
                data["counts"],
                strict=True,
            )
        ]
    return config, examples


def fit(stage, seed, device, smoke=False):
    archive = stage / "prepared" / ("smoke.npz" if smoke else "training.npz")
    config, rows = load_dataset(archive)
    prepared = (json_digest(config.as_dict()), config, rows)
    settings = dict(
        seed=SPLIT_SEED,
        folds=FOLDS,
        batch_size=32,
        learning_rate=0.001,
        patience=4,
        model_seed=seed,
        device=device,
        augment=True,
        conv_channels=(16, 32, 64, 64),
        average_orientations=True,
        factorized_outcomes=True,
        seat_symmetry=True,
        village_pooling=True,
        feature_schema=MULTINOMIAL_FEATURE_SCHEMA,
        prepared=prepared,
    )
    output = stage / "results" / ("smoke" if smoke else str(seed))
    if not smoke:
        with ZipFile(REFERENCE) as archive:
            receipt = json.loads(archive.read(f"reference/{seed}/win-only/metrics.json"))
        test = split_examples(rows, SPLIT_SEED)["test"]
        holdout = {row.family for row in test}
        development = [row for row in rows if row.family not in holdout]
        splits = {"train": describe_split(development), "test": describe_split(test)}
        folds = validation_folds(development, FOLDS, SPLIT_SEED)
        fold_receipts = [
            (describe_split(fitting), describe_split(validation)) for fitting, validation in folds
        ]
        if splits != receipt["splits"] or fold_receipts != [
            (f["train"], f["validation"]) for f in receipt["folds"]
        ]:
            raise ValueError("v5 does not reproduce the reference model's holdout and five folds")
        if splits["train"]["games"] != 102000 or splits["test"]["games"] != 18000:
            raise ValueError("Unexpected matched train/test game counts")
    matched_path = output / "matched"
    matched = (
        read_json(matched_path / "metrics.json")
        if (matched_path / "model.pt").is_file()
        else train(archive, matched_path, epochs=1 if smoke else 20, **settings)
    )
    if not smoke and matched["splits"] != splits:
        raise ValueError("The saved v5 matched fit used different splits")
    full_path = output / "full"
    full = (
        read_json(full_path / "metrics.json")
        if (full_path / "model.pt").is_file()
        else train(
            archive, full_path, epochs=matched["selected_epoch"], full_refit=True, **settings
        )
    )
    if (
        full["splits"]["train"] != describe_split(rows)
        or full["selected_epoch"] != matched["selected_epoch"]
    ):
        raise ValueError("The v5 refit receipt has a different archive or epoch count")
    if smoke:
        return

    external = []
    seen = {row.family for row in rows}
    datasets = {}
    for size in (200, 250, 360):
        external_config, batch = load_dataset(stage / "prepared" / f"external-{size}.npz")
        families = {row.family for row in batch}
        if (
            len(batch) != size
            or len(families) != size
            or seen & families
            or external_config != config
            or any(sum(row.outcome_counts) != 12 for row in batch)
        ):
            raise ValueError(
                f"External set {size} does not match the disjoint verified test layouts"
            )
        seen.update(families)
        external.extend(batch)
        datasets[str(size)] = batch
    datasets["all"] = external

    result = {
        "source_commit": COMMIT,
        "feature_schema": MULTINOMIAL_FEATURE_SCHEMA,
        "model_seed": seed,
        "selected_epoch": matched["selected_epoch"],
        "matched_internal": score(matched_path, matched, {"test": test}, device)["test"],
        "matched_external": score(matched_path, matched, datasets, device),
        "full_external": score(full_path, full, datasets, device),
    }
    write_json(output / "scores.json", result)
    print(
        json.dumps(
            {
                key: {metric: values["all"][metric] for metric in ("log_loss", "accuracy")}
                for key, values in result.items()
                if key.endswith("_external")
            }
        ),
        flush=True,
    )


def score(path, receipt, datasets, device):
    checkpoint = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    model = PolytopiaFairnessCNN(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    outcomes = receipt["splits"]["train"]["outcomes"]
    counts = torch.tensor([outcomes[outcome] + 1 for outcome in OUTCOMES], device=device)
    return {
        name: _evaluate(model, _batches(rows, 32), device, counts / counts.sum())[0]
        | {"maps": len(rows), "games": sum(sum(row.outcome_counts) for row in rows)}
        for name, rows in datasets.items()
    }


def summarize(stage):
    reference = read_json(BASELINE)
    results = {}
    for seed in MODEL_SEEDS:
        candidate = read_json(stage / "results" / str(seed) / "scores.json")
        groups = {}
        for group in ("matched_internal", "matched_external", "full_external"):
            metric = candidate[group] if group == "matched_internal" else candidate[group]["all"]
            baseline = reference["seeds"][str(seed)][group]
            pair = {
                name: {
                    "log_loss": baseline["scores"][name]["log_loss"],
                    "accuracy": baseline["scores"][name]["game_weighted_accuracy"],
                }
                for name in ("cnn-grid", "blend-chains")
            }
            pair["cnn-v5"] = {key: metric[key] for key in ("log_loss", "accuracy")}
            groups[group] = {"maps": baseline["maps"], "games": baseline["games"], "scores": pair}
        results[str(seed)] = {"selected_epoch": candidate["selected_epoch"], **groups}
    comparison = {
        "source_commit": COMMIT,
        "feature_schema": MULTINOMIAL_FEATURE_SCHEMA,
        "training_games": 120000,
        "training_maps": 4000,
        "split_seed": SPLIT_SEED,
        "seeds": results,
    }
    write_json(stage / "comparison.json", comparison)
    return comparison


def reproduce(device: str):
    with TemporaryDirectory(prefix="polytopia-cnn-comparison-") as directory:
        stage = Path(directory)
        (stage / "prepared").mkdir()
        with tarfile.open(HERE / "prepared-inputs.tar.gz") as archive:
            archive.extractall(stage / "prepared", filter="data")
        with tarfile.open(HERE / "recorded-results.tar.gz") as archive:
            archive.extractall(stage, filter="data")
        for seed in MODEL_SEEDS:
            for phase in ("matched", "full"):
                path = stage / "results" / str(seed) / phase / "model.pt"
                if not path.is_file():
                    raise FileNotFoundError(path)
            fit(stage, seed, device)
        comparison = summarize(stage)
        recorded = read_json(HERE / "comparison.json")
        for seed, result in comparison["seeds"].items():
            for group in ("matched_internal", "matched_external", "full_external"):
                for model, metrics in result[group]["scores"].items():
                    tolerances = {"log_loss": 1e-4, "accuracy": 1 / result[group]["games"]}
                    for metric, tolerance in tolerances.items():
                        expected = recorded["seeds"][seed][group]["scores"][model][metric]
                        actual = metrics[metric]
                        if not np.isclose(actual, expected, rtol=0, atol=tolerance + 1e-12):
                            raise ValueError(
                                f"{seed} {group} {model} {metric}: {actual:.8f} "
                                f"differs from {expected:.8f} by more than {tolerance:.8f}"
                            )
        print(json.dumps(comparison, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("root", type=Path)
    prep.add_argument("source", type=Path)
    prep.add_argument("output", type=Path)
    prep.add_argument("--labels", type=Path)
    prep.add_argument("--limit", type=int)
    fitter = sub.add_parser("fit")
    fitter.add_argument("stage", type=Path)
    fitter.add_argument("seed", type=int, choices=MODEL_SEEDS)
    fitter.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    fitter.add_argument("--smoke", action="store_true")
    summary = sub.add_parser("summarize")
    summary.add_argument("stage", type=Path)
    recheck = sub.add_parser("reproduce")
    recheck.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.root, args.source, args.output, args.labels, args.limit)
    elif args.command == "fit":
        fit(args.stage, args.seed, args.device, args.smoke)
    elif args.command == "summarize":
        summarize(args.stage)
    else:
        torch.set_num_threads(min(4, torch.get_num_threads()))
        reproduce(args.device)


if __name__ == "__main__":
    main()
