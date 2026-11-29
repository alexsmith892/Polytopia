# Generalized fairness CNN

This module predicts three outcomes for a two-seat initial position. It is an
optional PyTorch component and does not change the frozen simulator, policy,
configuration, dependencies, or existing lockfile. The defaults correspond to
our proposed hybrid CNN; the other kernel configurations are ablation options.

## Installation and tests

From the repository root, with the existing simulator environment bootstrapped:

```sh
uv run --locked --with torch pytest -q tests/test_fairness_model.py
```

Alternatively, in a standalone environment with PyTorch and pytest installed,
run `PYTHONPATH=src python -m pytest -q tests/test_fairness_model.py`. No engine
or checkpoint is needed for these tests. PyTorch is not yet pinned in the
project lock; pin and lock a suitable CPU/GPU build before collecting results.
The optional tests skip when PyTorch is unavailable.

## Tensor interface

| Argument | Shape | Meaning |
| --- | --- | --- |
| board | B,C,H,W | Float spatial feature planes, consistent schema |
| player_features | B,2,15 | Physical seat order, starting tech and economy |
| elo | B,2 | Pre-match Elo ratings; equal ratings for identical bots |
| first_mover | B,1 | +1 if physical seat 1 starts; -1 if seat 2 starts |
| returned logits | B,3 | seat_1_win, seat_2_win, draw |

All inputs must be on the same device. The board dtype should match the model
(e.g. float32). Each batch must have a common spatial size; adaptive pooling
supports different sizes across batches. The default player vector follows
`PLAYER_FEATURES`: eleven binary flags in this order (climbing, organization,
hunting, riding, fishing, archery, smithery, farming, philosophy, strategy,
roads), then stars/10, capital_level/5, capital_population/10, income/10.
Those economic scales are proposed conventions, not game limits. Resolve
technology IDs against the exact game version instead of assuming the first
11 slots of the simulator's 128-slot array. Do not use post-action tech.

## Architecture

```mermaid
flowchart TD
    M[Board B,C,H,W] --> CNN[5x5 then three 3x3 convs; dilations 1,1,2,2]
    CNN --> P[Adaptive average pool 4x4; flatten; linear to 128]
    T[Players B,2,15] --> E[Shared MLP 15 to 32 to 16]
    P --> F[Concatenate 161 features]
    E --> F
    O[First mover B,1] --> F
    F --> H[MLP 161 to 64 to 32 to 2]
    H --> L[Starting advantage a and draw logit d]
    R[Elo B,2] --> S[Skill log-odds s]
    L --> Z[Three logits]
    S --> Z
    Z --> Q[Softmax: seat 1, seat 2, draw]
```

The CNN uses stride 1, same-size zero padding, BatchNorm and ReLU; its default
convolutional receptive field is 15x15. The MLP head outputs (a,d), with final
logits [(a+s)/2, -(a+s)/2, d], where s = ln(10)*(E1-E2)/elo_scale. The default
elo_scale is 400. The implied decisive-result log odds are a+s. Equal ratings
remove s. Draw probability can also change as the Elo gap changes because the
three logits share a softmax denominator. The starting advantage includes
tribe and turn order; it is not a causal estimate of map-only advantage.

```python
import torch
from polytopia_fairness.ml import PolytopiaFairnessCNN, signed_imbalance

# Example tensors only; replace with encoded initial-state data.
model = PolytopiaFairnessCNN(map_channels=8)
board = torch.randn(4, 8, 14, 14)
players = torch.zeros(4, 2, 15)
elo = torch.tensor([[1600, 1700]] * 4)
first_mover = torch.ones(4, 1)
labels = torch.tensor([0, 1, 2, 0])

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
optimizer.zero_grad()
loss = torch.nn.functional.cross_entropy(
    model(board, players, elo, first_mover), labels
)
loss.backward()
optimizer.step()

model.eval()
probabilities = model.predict_fairness(board, players, first_mover)
imbalance = signed_imbalance(probabilities)
fairness = 100 * (1 - imbalance.abs())
```

Compare different kernels with the same dataset split and training budget:

```python
baseline = PolytopiaFairnessCNN(8, kernel_sizes=(3, 3, 3, 3), dilations=(1, 1, 1, 1))
large = PolytopiaFairnessCNN(8, kernel_sizes=(5, 5, 5, 5), dilations=(1, 1, 1, 1))
hybrid = PolytopiaFairnessCNN(8)
```

Convolution widths, pool size, embedding sizes, player dimension, dropout and
Elo scale are also configurable. Save the configuration alongside the state
_dict_ for reproducible checkpoints.

## Data integration and limitations

- Encode organizer-visible pre-action `observable.npz` fields (terrain,
  resources, structures, capitals, ownership, units, etc.) into a fixed
  spatial schema. Never use `initial-state.npz`, RNG, or identifiers as inputs.
- Join successful non-replay attempts from `games.jsonl` to their starting
  map; encode `seat_1_win`, `seat_2_win`, and `draw` as 0, 1 and 2 respectively.
  Use the layout-family identifier only for grouping dataset splits.
- Convert engine seat conventions to the signed `first_mover` input explicitly.
  Keep physical seat ordering consistent across channels, features and labels.
- The compact tech vocabulary assumes the selected modern regular-tribe
  ruleset. Current synthetic data are Bardur-only; broader tribe generation
  and exact technology-ID mapping are not implemented here.
- Shared player weights do not guarantee seat-swap equivariance. Use consistent
  player-label augmentation, including board channels, ratings, turn order and
  outcome labels; consider explicit equivariance in a later model.
- Bot draws at the round cap and human draws may be different endpoints. Equal
  Elo inference is conditional on the training population and assumptions of
  the additive skill model. No trained model or human calibration is supplied.

This change supplies the model and unit tests, not the raw NPZ encoder,
training dataset, full trainer, or fitted checkpoint.
