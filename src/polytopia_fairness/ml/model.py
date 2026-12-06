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


def _orient_board(board: Tensor, quarter_turns: int, reflect: bool) -> Tensor:
    if quarter_turns:
        board = board.rot90(quarter_turns, (-2, -1))
    return board.flip((-1,)) if reflect else board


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
        capital_channels: tuple[int, int] | None = None,
        average_orientations: bool = False,
        factorized_outcomes: bool = False,
        seat_permutation: tuple[int, ...] | None = None,
        seat_signed_channels: tuple[int, ...] = (),
        village_pool_channels: tuple[int, int, int, int, int] | None = None,
        game_length_auxiliary: bool = False,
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
        if capital_channels is not None and (
            len(capital_channels) != 2 or len(set(capital_channels)) != 2
            or any(not 0 <= channel < map_channels for channel in capital_channels)
        ):
            raise ValueError("capital_channels must identify two distinct board channels")
        if village_pool_channels is not None and (
            len(village_pool_channels) != 5 or len(set(village_pool_channels)) != 5
            or any(not 0 <= channel < map_channels for channel in village_pool_channels)
        ):
            raise ValueError("Village pooling requires five distinct board channels")
        if seat_permutation is not None and (
            sorted(seat_permutation) != list(range(map_channels))
            or any(seat_permutation[other] != index for index, other in enumerate(seat_permutation))
        ):
            raise ValueError("Seat relabeling must permute channels and undo itself")
        if seat_signed_channels and (
            seat_permutation is None or any(
                not 0 <= index < map_channels or seat_permutation[index] != index
                for index in seat_signed_channels
            )
        ):
            raise ValueError("Seat-signed channels must stay in place when relabeled")

        self.map_channels = map_channels
        self.player_dim = player_dim
        self.pool_size = tuple(pool_size)
        self.elo_scale = elo_scale
        self.capital_channels = capital_channels
        self.average_orientations = average_orientations
        self.factorized_outcomes = factorized_outcomes
        self.village_pool_channels = village_pool_channels
        self.seat_symmetric = seat_permutation is not None
        self.game_length_auxiliary = game_length_auxiliary
        if seat_permutation is not None:
            signs = torch.ones(map_channels)
            signs[list(seat_signed_channels)] = -1
            self.register_buffer(
                "seat_permutation", torch.tensor(seat_permutation), persistent=False
            )
            self.register_buffer("seat_signs", signs.view(1, -1, 1, 1), persistent=False)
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
        if capital_channels is None:
            grid_projection = [
                nn.AdaptiveAvgPool2d(self.pool_size),
                nn.Flatten(),
                nn.Linear(in_channels * math.prod(self.pool_size), map_embedding_dim),
                nn.ReLU(),
            ]
            if village_pool_channels is None:
                layers.extend(grid_projection)
            else:
                self.map_projection = nn.Sequential(*grid_projection)
        else:
            self.map_projection = nn.Sequential(
                nn.Linear(3 * in_channels, map_embedding_dim), nn.ReLU()
            )
        self.map_encoder = nn.Sequential(*layers)
        pooled_villages_dim = 0
        if village_pool_channels is not None:
            pooled_villages_dim = 32
            self.village_projection = nn.Sequential(
                nn.Linear(3 * (in_channels + 1), pooled_villages_dim), nn.ReLU()
            )
        self.player_encoder = nn.Sequential(
            nn.Linear(player_dim, 32),
            nn.ReLU(),
            nn.Linear(32, player_embedding_dim),
            nn.ReLU(),
        )
        self.prediction_head = nn.Sequential(
            nn.Linear(map_embedding_dim + pooled_villages_dim + 2 * player_embedding_dim + 1, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 3 if game_length_auxiliary else 2),
        )

    def starting_logits(
        self, board: Tensor, player_features: Tensor, first_mover: Tensor
    ) -> Tensor:
        """Return [B, 2]: signed seat-1 log-odds advantage and draw logit."""
        return self._starting_scores(board, player_features, first_mover)[:, :2]

    def _starting_scores(self, board, player_features, first_mover):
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
        if not self.seat_symmetric:
            return self._encode_scores(board, player_features, first_mover)
        swapped = board.index_select(1, self.seat_permutation) * self.seat_signs.to(board.dtype)
        given, relabeled = self._encode_scores(
            torch.cat((board, swapped)),
            torch.cat((player_features, player_features.flip((1,)))),
            torch.cat((first_mover, -first_mover)),
        ).chunk(2)
        decisive = (given[:, :1] - relabeled[:, :1]) / 2
        symmetric = (given[:, 1:] + relabeled[:, 1:]) / 2
        return torch.cat((decisive, symmetric), dim=1)

    def _encode_scores(self, board, player_features, first_mover):
        map_embedding = self.map_encoder(board)
        tile_embeddings = map_embedding
        if self.capital_channels is not None:
            tiles = map_embedding.flatten(2)
            masks = board[:, self.capital_channels, :, :].flatten(2).to(dtype=tiles.dtype)
            capitals = torch.bmm(masks, tiles.transpose(1, 2)).flatten(1)
            map_embedding = self.map_projection(torch.cat((tiles.mean(dim=2), capitals), dim=1))
        elif self.village_pool_channels is not None:
            map_embedding = self.map_projection(tile_embeddings)
        embeddings = [map_embedding]
        if self.village_pool_channels is not None:
            village, capital_1, capital_2, advantage, contested = (
                board[:, self.village_pool_channels].unbind(1)
            )
            neutral = (village > 0) & (capital_1 == 0) & (capital_2 == 0)
            contested = contested > 0
            masks = torch.stack((
                neutral & ~contested & (advantage > 0),
                neutral & ~contested & (advantage < 0),
                neutral & contested,
            ), dim=1).flatten(2).to(tile_embeddings.dtype)
            counts = masks.sum(dim=2, keepdim=True)
            pooled = torch.bmm(masks, tile_embeddings.flatten(2).transpose(1, 2))
            pooled = torch.cat((pooled / counts.clamp_min(1), counts.log1p()), dim=2)
            embeddings.append(self.village_projection(pooled.flatten(1)))
        players = self.player_encoder(player_features.to(dtype=board.dtype))
        combined = torch.cat(
            (*embeddings, players.flatten(1), first_mover.to(dtype=map_embedding.dtype)),
            dim=1,
        )
        return self.prediction_head(combined)

    def _outcome_logits(self, total: Tensor, draw: Tensor) -> Tensor:
        if self.factorized_outcomes:
            decisive = nn.functional.logsigmoid(-draw)
            return torch.stack((
                decisive + nn.functional.logsigmoid(total),
                decisive + nn.functional.logsigmoid(-total),
                nn.functional.logsigmoid(draw),
            ), dim=1)
        return torch.stack((total / 2, -total / 2, draw), dim=1)

    def training_logits_with_game_length(self, board, player_features, first_mover):
        """Return outcome logits at equal Elo and auxiliary logits during training."""
        if not self.training or not self.game_length_auxiliary:
            raise RuntimeError("Game-length logits require an enabled model in training mode")
        scores = self._starting_scores(board, player_features, first_mover)
        decisive, draw, long_game = scores.unbind(1)
        return self._outcome_logits(decisive, draw), long_game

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
        # Difference before conversion to half precision avoids rounding absolute Elo.
        ratings = elo.to(dtype=torch.float64 if elo.dtype == torch.float64 else torch.float32)
        skill = (math.log(10) / self.elo_scale) * (ratings[:, 0] - ratings[:, 1])

        def outcome_logits(view: Tensor) -> Tensor:
            advantage, draw = self.starting_logits(view, player_features, first_mover).unbind(1)
            total = advantage + skill.to(dtype=advantage.dtype)
            return self._outcome_logits(total, draw)

        if self.average_orientations and not self.training:
            views = [
                outcome_logits(_orient_board(board, turns, reflect)).log_softmax(dim=1)
                for turns in range(4) for reflect in (False, True)
            ]
            return torch.logsumexp(torch.stack(views), dim=0) - math.log(len(views))
        return outcome_logits(board)

    @torch.no_grad()
    def predict_fairness(
        self, board: Tensor, player_features: Tensor, first_mover: Tensor
    ) -> Tensor:
        """Return [B, 3] equal-Elo probabilities. Call eval() before inference."""
        if self.training:
            raise RuntimeError("Call model.eval() before predict_fairness()")
        if (self.average_orientations or self.factorized_outcomes) and board.ndim == 4:
            elo = board.new_zeros((board.shape[0], 2))
            return self(board, player_features, elo, first_mover).softmax(1)
        advantage, draw = self.starting_logits(board, player_features, first_mover).unbind(1)
        logits = torch.stack((advantage / 2, -advantage / 2, draw), dim=1)
        return logits.softmax(dim=1)


def signed_imbalance(probabilities: Tensor) -> Tensor:
    """Seat-1 win probability minus seat-2 win probability (draws retained)."""
    if probabilities.ndim != 2 or probabilities.shape[1] != len(OUTCOMES):
        raise ValueError("probabilities must have shape [B, 3]")
    return probabilities[:, 0] - probabilities[:, 1]
