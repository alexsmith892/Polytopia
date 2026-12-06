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


class _ResidualReLU(nn.Sequential):
    def forward(self, board: Tensor) -> Tensor:
        return torch.relu(board + super().forward(board))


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
        travel_channels: tuple[int, int, int, int] | None = None,
        average_orientations: bool = False,
        factorized_outcomes: bool = False,
        residual_blocks: bool = False,
        extra_residual_convs: int = 0,
        linear_head: bool = False,
        income_head: bool = False,
        seat_swap: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
        village_classes: int = 0,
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
        if travel_channels is not None and (
            len(travel_channels) != 4 or len(set(travel_channels)) != 4
            or any(not 0 <= channel < map_channels for channel in travel_channels)
        ):
            raise ValueError("Expected two travel distance planes and two village planes")
        if capital_channels is not None and travel_channels is not None:
            raise ValueError("Choose either capital or travel-time pooling")
        if village_classes not in (0, 3, 5):
            raise ValueError("Village capture needs three or five classes")
        if not isinstance(extra_residual_convs, int) or extra_residual_convs < 0:
            raise ValueError("The number of extra residual convolutions must be nonnegative")
        if residual_blocks and not any(
            before == after for before, after in zip(
                (map_channels, *conv_channels[:-1]), conv_channels, strict=True,
            )
        ):
            raise ValueError("Residual blocks require a convolution that preserves channel width")

        self.map_channels = map_channels
        self.player_dim = player_dim
        self.pool_size = tuple(pool_size)
        self.elo_scale = elo_scale
        self.capital_channels = capital_channels
        self.travel_channels = travel_channels
        self.average_orientations = average_orientations
        self.factorized_outcomes = factorized_outcomes
        if seat_swap is not None:
            order, signs = seat_swap
            self.register_buffer("swap_order", torch.tensor(order), persistent=False)
            self.register_buffer(
                "swap_signs", torch.tensor(signs).view(1, -1, 1, 1), persistent=False
            )
        self.seat_swap = seat_swap is not None
        convolutions = list(zip(conv_channels, kernel_sizes, dilations, strict=True))
        convolutions.extend([(conv_channels[-1], 3, 1)] * extra_residual_convs)
        self.receptive_field = 1 + sum((k - 1) * d for _, k, d in convolutions)

        layers: list[nn.Module] = []
        in_channels = map_channels
        for index, (width, kernel, dilation) in enumerate(convolutions):
            conv = nn.Conv2d(
                in_channels,
                width,
                kernel_size=kernel,
                stride=1,
                padding=dilation * (kernel - 1) // 2,
                dilation=dilation,
                bias=False,
            )
            norm = nn.BatchNorm2d(width)
            if index >= len(conv_channels) or (residual_blocks and in_channels == width):
                layers.append(_ResidualReLU(conv, norm))
            else:
                layers.extend((conv, norm, nn.ReLU()))
            in_channels = width
        self.spatial_layers = len(layers)
        if travel_channels is not None:
            self.map_projection = nn.Sequential(
                nn.Linear(6 * in_channels + 5, map_embedding_dim), nn.ReLU()
            )
        elif capital_channels is None:
            layers.extend([
                nn.AdaptiveAvgPool2d(self.pool_size),
                nn.Flatten(),
                nn.Linear(in_channels * math.prod(self.pool_size), map_embedding_dim),
                nn.ReLU(),
            ])
        else:
            self.map_projection = nn.Sequential(
                nn.Linear(3 * in_channels, map_embedding_dim), nn.ReLU()
            )
        self.map_encoder = nn.Sequential(*layers)
        self.player_encoder = nn.Sequential(
            nn.Linear(player_dim, 32),
            nn.ReLU(),
            nn.Linear(32, player_embedding_dim),
            nn.ReLU(),
        )
        combined_dim = map_embedding_dim + 2 * player_embedding_dim + 1
        if linear_head:
            self.prediction_head = nn.Sequential(nn.Linear(combined_dim, 2))
        else:
            self.prediction_head = nn.Sequential(
                nn.Linear(combined_dim, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 2),
            )
        self.income_head = (
            nn.Sequential(nn.Linear(combined_dim, 32), nn.ReLU(), nn.Linear(32, 1))
            if income_head else None
        )
        self.village_head = nn.Conv2d(in_channels + 1, village_classes, 1) if village_classes else None

    def starting_logits(
        self, board: Tensor, player_features: Tensor, first_mover: Tensor
    ) -> Tensor:
        """Return [B, 2]: signed seat-1 log-odds advantage and draw logit."""
        outputs, _ = self._starting_outputs(board, player_features, first_mover)
        return outputs[:, :2]

    def _travel_summary(self, board: Tensor, tiles: Tensor) -> Tensor:
        width = board.shape[-1]
        if width < 2 or board.shape[-2] != width:
            raise ValueError("Travel-time pooling expects a square board of side at least two")
        seat_1, seat_2, village, contested = self.travel_channels
        # The encoder divides static travel turns by board width minus one.
        turns = board[:, (seat_1, seat_2)].flatten(2) * (width - 1)
        # Distances are integer-valued and -1 before scaling when unreachable.
        near = (turns >= 0) & (turns < 2.5)
        farther = (turns >= 2.5) & (turns < 5.5)
        contested_tiles = board[:, contested : contested + 1].flatten(2) > 0
        masks = torch.cat((near, farther, contested_tiles), dim=1).to(dtype=tiles.dtype)
        area = masks.sum(dim=2, keepdim=True).clamp_min(1)
        pooled = torch.bmm(masks, tiles.transpose(1, 2)) / area
        villages = board[:, village : village + 1].flatten(2).to(dtype=tiles.dtype)
        counts = (masks * villages).sum(dim=2) / 10
        return torch.cat((tiles.mean(dim=2), pooled.flatten(1), counts), dim=1)

    def _starting_outputs(
        self, board: Tensor, player_features: Tensor, first_mover: Tensor, *,
        income: bool = False, villages: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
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
        if self.seat_swap:
            swapped = board.index_select(1, self.swap_order) * self.swap_signs
            board = torch.cat((board, swapped))
            player_features = torch.cat((player_features, player_features.flip((1,))))
            first_mover = torch.cat((first_mover, -first_mover))
        village_logits = None
        if villages:
            if self.village_head is None:
                raise ValueError("This CNN has no village capture head")
            map_embedding = board
            for index, layer in enumerate(self.map_encoder, 1):
                map_embedding = layer(map_embedding)
                if index == self.spatial_layers:
                    mover_plane = first_mover.to(map_embedding)[:, :, None, None].expand(
                        -1, -1, *map_embedding.shape[-2:]
                    )
                    village_logits = self.village_head(torch.cat((map_embedding, mover_plane), 1))
        else:
            map_embedding = self.map_encoder(board)
        if self.travel_channels is not None:
            summary = self._travel_summary(board, map_embedding.flatten(2))
            map_embedding = self.map_projection(summary)
        elif self.capital_channels is not None:
            tiles = map_embedding.flatten(2)
            masks = board[:, self.capital_channels, :, :].flatten(2).to(dtype=tiles.dtype)
            capitals = torch.bmm(masks, tiles.transpose(1, 2)).flatten(1)
            map_embedding = self.map_projection(torch.cat((tiles.mean(dim=2), capitals), dim=1))
        players = self.player_encoder(player_features.to(dtype=board.dtype))
        combined = torch.cat(
            (map_embedding, players.flatten(1), first_mover.to(dtype=map_embedding.dtype)),
            dim=1,
        )
        outputs = self.prediction_head(combined)
        if income:
            if self.income_head is None:
                raise ValueError("This CNN has no income head")
            outputs = torch.cat((outputs, self.income_head(combined)), dim=1)
        if self.seat_swap:
            original, swapped = outputs.chunk(2)
            signs = outputs.new_tensor((-1, 1, -1) if income else (-1, 1))
            outputs = (original + signs * swapped) / 2
            if village_logits is not None:
                original, swapped = village_logits.chunk(2)
                order = (1, 0, 2) if swapped.shape[1] == 3 else (1, 0, 3, 2, 4)
                village_logits = (original + swapped[:, order]) / 2
        return outputs, village_logits

    def forward(
        self,
        board: Tensor,
        player_features: Tensor,
        elo: Tensor,
        first_mover: Tensor,
        *,
        return_income: bool = False,
        return_villages: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Return [B, 3] logits in OUTCOMES order, suitable for cross-entropy.

        elo: [B, 2], pre-match ratings; equal ratings for identical bots.
        first_mover: [B, 1], +1 for seat 1 or -1 for seat 2.
        player_features: [B, 2, player_dim], normalized pre-action features.
        return_income: also return the [B] signed income prediction.
        return_villages: also return [B, classes, H, W] village capture logits.
        """
        if return_income and return_villages:
            raise ValueError("Request one auxiliary head at a time")
        if board.ndim != 4:
            raise ValueError("board must have shape [B, C, H, W]")
        if elo.shape != (board.shape[0], 2):
            raise ValueError("elo must have shape [B, 2]")
        if elo.device != board.device:
            raise ValueError("All inputs must be on the same device")
        # Difference before conversion to half precision avoids rounding absolute Elo.
        ratings = elo.to(dtype=torch.float64 if elo.dtype == torch.float64 else torch.float32)
        skill = (math.log(10) / self.elo_scale) * (ratings[:, 0] - ratings[:, 1])

        def predict_view(view: Tensor) -> tuple[Tensor, Tensor]:
            outputs, village_logits = self._starting_outputs(
                view, player_features, first_mover, income=return_income, villages=return_villages
            )
            advantage, draw = outputs[:, :2].unbind(1)
            total = advantage + skill.to(dtype=advantage.dtype)
            if self.factorized_outcomes:
                decisive = nn.functional.logsigmoid(-draw)
                logits = torch.stack((
                    decisive + nn.functional.logsigmoid(total),
                    decisive + nn.functional.logsigmoid(-total),
                    nn.functional.logsigmoid(draw),
                ), dim=1)
            else:
                logits = torch.stack((total / 2, -total / 2, draw), dim=1)
            return logits, outputs[:, 2:] if village_logits is None else village_logits

        if self.average_orientations and not self.training:
            views = []
            for turns in range(4):
                for reflect in (False, True):
                    scores, auxiliary = predict_view(_orient_board(board, turns, reflect))
                    if return_villages:
                        # Undo the reflection before undoing rotation.
                        auxiliary = _orient_board(auxiliary, 0, reflect).rot90(-turns, (-2, -1))
                    views.append((scores, auxiliary))
            logits = torch.logsumexp(
                torch.stack([scores.log_softmax(dim=1) for scores, _ in views]), dim=0
            ) - math.log(len(views))
            if return_villages:
                auxiliary = torch.logsumexp(
                    torch.stack([scores.log_softmax(dim=1) for _, scores in views]), dim=0
                ) - math.log(len(views))
            else:
                auxiliary = torch.stack([values for _, values in views]).mean(dim=0)
        else:
            logits, auxiliary = predict_view(board)
        if return_villages:
            return logits, auxiliary
        return (logits, auxiliary.squeeze(1)) if return_income else logits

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
