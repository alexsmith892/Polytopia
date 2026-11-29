"""Configurable starting-position CNN for two-player Polytopia games."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn

TECHNOLOGIES = (
    "climbing",
    "organization",
    "hunting",
    "riding",
    "fishing",
    "archery",
    "smithery",
    "farming",
    "philosophy",
    "strategy",
    "roads",
)
PLAYER_FEATURES = (*TECHNOLOGIES, "stars", "capital_level", "capital_population", "income")
OUTCOMES = ("seat_1_win", "seat_2_win", "draw")


class PolytopiaFairnessCNN(nn.Module):
    """Predict three outcome logits from pre-action, organizer-visible features.

    Channel semantics and player ordering are defined by the caller. All board
    tensors in a batch must share spatial dimensions. Different batches may use
    different dimensions (without padding), but must share the channel schema.
    """

    def __init__(
        self,
        map_channels: int,
        player_dim: int = len(PLAYER_FEATURES),
        map_embedding_dim: int = 128,
        player_embedding_dim: int = 16,
        *,
        conv_channels: Sequence[int] = (32, 64, 128, 128),
        kernel_sizes: Sequence[int] = (5, 3, 3, 3),
        dilations: Sequence[int] = (1, 1, 2, 2),
        pool_size: tuple[int, int] = (4, 4),
        dropout: float = 0.1,
        elo_scale: float = 400.0,
    ) -> None:
        super().__init__()
        if min(map_channels, player_dim, map_embedding_dim, player_embedding_dim) < 1:
            raise ValueError("Input and embedding dimensions must be positive")
        if not conv_channels or not (
            len(conv_channels) == len(kernel_sizes) == len(dilations)
        ):
            raise ValueError("Provide matching nonempty convolution configurations")
        if any(c < 1 for c in conv_channels) or any(d < 1 for d in dilations):
            raise ValueError("Convolution widths and dilations must be positive")
        if any(k < 1 or k % 2 == 0 for k in kernel_sizes):
            raise ValueError("Kernel sizes must be positive odd integers")
        if len(pool_size) != 2 or min(pool_size) < 1:
            raise ValueError("pool_size must contain two positive dimensions")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if not math.isfinite(elo_scale) or elo_scale <= 0:
            raise ValueError("elo_scale must be finite and positive")

        self.map_channels = map_channels
        self.player_dim = player_dim
        self.pool_size = tuple(pool_size)
        self.elo_scale = elo_scale
        self.receptive_field = 1 + sum(
            (k - 1) * d for k, d in zip(kernel_sizes, dilations, strict=True)
        )

        layers: list[nn.Module] = []
        in_channels = map_channels
        for width, kernel, dilation in zip(
            conv_channels, kernel_sizes, dilations, strict=True
        ):
            layers.extend([
                nn.Conv2d(
                    in_channels,
                    width,
                    kernel_size=kernel,
                    stride=1,
                    padding=dilation * (kernel - 1) // 2,
                    dilation=dilation,
                    bias=False,
                ),
                nn.BatchNorm2d(width),
                nn.ReLU(),
            ])
            in_channels = width
        layers.extend([
            nn.AdaptiveAvgPool2d(self.pool_size),
            nn.Flatten(),
            nn.Linear(in_channels * math.prod(self.pool_size), map_embedding_dim),
            nn.ReLU(),
        ])
        self.map_encoder = nn.Sequential(*layers)
        self.player_encoder = nn.Sequential(
            nn.Linear(player_dim, 32),
            nn.ReLU(),
            nn.Linear(32, player_embedding_dim),
            nn.ReLU(),
        )
        self.prediction_head = nn.Sequential(
            nn.Linear(map_embedding_dim + 2 * player_embedding_dim + 1, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def starting_logits(
        self, board: Tensor, player_features: Tensor, first_mover: Tensor
    ) -> Tensor:
        """Return [B, 2]: signed seat-1 log-odds advantage and draw logit."""
        if board.ndim != 4 or board.shape[1] != self.map_channels:
            raise ValueError(f"board must have shape [B, {self.map_channels}, H, W]")
        batch = board.shape[0]
        if batch == 0 or min(board.shape[-2:]) < 1:
            raise ValueError("board must contain a nonempty batch and spatial grid")
        if player_features.shape != (batch, 2, self.player_dim):
            raise ValueError(f"player_features must have shape [B, 2, {self.player_dim}]")
        if first_mover.shape != (batch, 1):
            raise ValueError("first_mover must have shape [B, 1]")
        if not board.is_floating_point():
            raise TypeError("board must be floating point")
        if player_features.device != board.device or first_mover.device != board.device:
            raise ValueError("All inputs must be on the same device")
        map_embedding = self.map_encoder(board)
        players = self.player_encoder(player_features.to(dtype=board.dtype))
        combined = torch.cat(
            (map_embedding, players.flatten(1), first_mover.to(dtype=map_embedding.dtype)),
            dim=1,
        )
        return self.prediction_head(combined)

    def forward(
        self,
        board: Tensor,
        player_features: Tensor,
        elo: Tensor,
        first_mover: Tensor,
    ) -> Tensor:
        """Return [B, 3] logits in OUTCOMES order, suitable for cross-entropy.

        elo: [B, 2], pre-match ratings; equal ratings for identical bots.
        first_mover: [B, 1], +1 for seat 1 or -1 for seat 2.
        player_features: [B, 2, player_dim], normalized pre-action features.
        """
        if board.ndim != 4:
            raise ValueError("board must have shape [B, C, H, W]")
        if elo.shape != (board.shape[0], 2):
            raise ValueError("elo must have shape [B, 2]")
        if elo.device != board.device:
            raise ValueError("All inputs must be on the same device")
        advantage, draw = self.starting_logits(board, player_features, first_mover).unbind(1)
        # Difference before conversion to half precision avoids rounding absolute Elo.
        ratings = elo.to(dtype=torch.float64 if elo.dtype == torch.float64 else torch.float32)
        skill = (math.log(10) / self.elo_scale) * (ratings[:, 0] - ratings[:, 1])
        total = advantage + skill.to(dtype=advantage.dtype)
        return torch.stack((total / 2, -total / 2, draw), dim=1)

    @torch.no_grad()
    def predict_fairness(
        self, board: Tensor, player_features: Tensor, first_mover: Tensor
    ) -> Tensor:
        """Return [B, 3] equal-Elo probabilities. Call eval() before inference."""
        if self.training:
            raise RuntimeError("Call model.eval() before predict_fairness()")
        advantage, draw = self.starting_logits(board, player_features, first_mover).unbind(1)
        logits = torch.stack((advantage / 2, -advantage / 2, draw), dim=1)
        return logits.softmax(dim=1)


def signed_imbalance(probabilities: Tensor) -> Tensor:
    """Seat-1 win probability minus seat-2 win probability (draws retained)."""
    if probabilities.ndim != 2 or probabilities.shape[1] != len(OUTCOMES):
        raise ValueError("probabilities must have shape [B, 3]")
    return probabilities[:, 0] - probabilities[:, 1]
