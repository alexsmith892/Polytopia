"""CPU inference for the fitted Polytopia fairness models."""

import json
import math
from pathlib import Path

import numpy as np
import torch

from ..config import ROOT
from ..model import extract_features
from ..storage import file_digest
from .data import EXPANSION_FEATURE_SCHEMA, FEATURE_NAMES, encode_observable
from .logistic_design import village_chain_design
from .model import OUTCOMES, PolytopiaFairnessCNN

DEFAULT_MODELS = ROOT / "models"
BOARD_SIZE = 14


def decisive_win_probability(probabilities):
    player_1, player_2, _ = probabilities
    decisive = player_1 + player_2
    return float(player_1 / decisive) if decisive > 0 else None


class FairnessPredictor:
    """Load one released blend and reuse its models across maps."""

    def __init__(self, directory: Path = DEFAULT_MODELS):
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if (
            manifest["schema"] != "polytopia-fairness-model-v1"
            or manifest["feature_schema"] != EXPANSION_FEATURE_SCHEMA
            or tuple(manifest["outcomes"]) != OUTCOMES
        ):
            raise ValueError("This model bundle uses a different feature or outcome schema")
        self.cnn_weight = float(manifest["cnn_weight"])
        if not math.isfinite(self.cnn_weight) or not 0 <= self.cnn_weight <= 1:
            raise ValueError("The model bundle has an invalid blend weight")
        for name in ("cnn.pt", "logistic.json"):
            if file_digest(directory / name) != manifest["sha256"][name]:
                raise ValueError(f"Model checksum mismatch: {name}")
        self.manifest = manifest
        self.model_id = file_digest(directory / "manifest.json")
        self.logistic = json.loads((directory / "logistic.json").read_text(encoding="utf-8"))
        saved = torch.load(directory / "cnn.pt", map_location="cpu", weights_only=True)
        if (
            saved["feature_schema"] != EXPANSION_FEATURE_SCHEMA
            or tuple(saved["outcomes"]) != OUTCOMES
            or (tuple(saved["board_channels"]), tuple(saved["player_features"]))
            != FEATURE_NAMES[EXPANSION_FEATURE_SCHEMA]
        ):
            raise ValueError("The CNN weights and the installed encoder use different inputs")
        config = dict(saved["model_config"])
        if "seat_swap" in config:
            permutation, signs = config.pop("seat_swap")
            config["seat_permutation"] = permutation
            config["seat_signed_channels"] = tuple(i for i, sign in enumerate(signs) if sign < 0)
        self.cnn = PolytopiaFairnessCNN(**config).eval()
        self.cnn.load_state_dict(saved["model_state_dict"])

    def predict_arrays(self, boards, players, movers, logistic_features, feature_names):
        """Score compatible encoded maps in the order provided."""
        design = village_chain_design(
            {"boards": boards, "players": players, "logistic_features": logistic_features},
            feature_names,
        )
        if tuple(design.feature_names) != tuple(self.logistic["features"]):
            raise ValueError("The logistic weights and the installed encoder use different inputs")
        logistic = design.predict_rows(self.logistic["fit"], np.arange(len(boards)))
        cnn = np.concatenate(
            [
                self.cnn.predict_fairness(
                    torch.as_tensor(boards[i : i + 32], dtype=torch.float32),
                    torch.as_tensor(players[i : i + 32], dtype=torch.float32),
                    torch.as_tensor(movers[i : i + 32], dtype=torch.float32).reshape(-1, 1),
                ).numpy()
                for i in range(0, len(boards), 32)
            ]
        ).astype(np.float64)
        blend = self.cnn_weight * cnn + (1 - self.cnn_weight) * logistic
        return {"cnn": cnn, "logistic": logistic, "blend": blend}

    def score(self, directory: Path) -> dict:
        """Score the paired layout and observable files for one saved turn-zero map."""
        with (
            np.load(directory / "observable.npz", allow_pickle=False) as snapshot,
            np.load(directory / "layout.npz", allow_pickle=False) as layout,
        ):
            for field in ("terrain", "structure", "resource"):
                if not np.array_equal(layout[field].ravel(), snapshot[f"tiles.{field}"].ravel()):
                    raise ValueError(f"The layout and observable files disagree on {field}")
            capitals = snapshot["tiles.capital"].ravel()
            locations = np.r_[np.flatnonzero(capitals == 1), np.flatnonzero(capitals == 2)]
            if not np.array_equal(layout["capitals"].ravel(), locations):
                raise ValueError("The layout and observable files disagree on the starting seats")
            board, players, mover = encode_observable(
                snapshot, BOARD_SIZE, feature_schema=EXPANSION_FEATURE_SCHEMA
            )
            features, names = extract_features(dict(layout))
        probabilities = self.predict_arrays(
            board[None],
            players[None],
            np.array([mover]),
            np.append(features, mover)[None],
            (*names, "first_mover"),
        )
        blend = probabilities["blend"][0]
        return {
            "model_id": self.model_id,
            "predictions": {
                name: dict(zip(OUTCOMES, map(float, values[0]), strict=True))
                for name, values in probabilities.items()
            },
            "decisive_player_1_win": decisive_win_probability(blend),
            "expected_player_1_score": float(blend[0] + 0.5 * blend[2]),
        }
