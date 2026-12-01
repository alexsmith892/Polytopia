# Generalized fairness CNN

This module predicts three outcomes for a two-seat initial position. It is an
optional PyTorch component for the frozen simulator and playing policy. The
default architecture is the proposed hybrid CNN.

## Train on existing matches

From a bootstrapped checkout, run:

```sh
uv run --locked --with torch --with matplotlib polytopia-fairness train \
  --db data/fairness.sqlite3
```

In a standalone NumPy, PyTorch, and Matplotlib environment, use
`PYTHONPATH=src python -m polytopia_fairness.cli train` with the same arguments.
The handoff includes 556 audited games on 139 layout families, with four games
per map. Omit `--db` to look for `data/fairness.sqlite3` and then
`data/datasets/fairness.sqlite3`. Choose `--config-id` when a database contains
multiple frozen configurations.

By default the trainer uses 20 epochs, CPU, and a seeded 70/15/15 split by
layout family. It selects the checkpoint with the lowest validation log loss.
Two families allow a training and validation split. A single family uses all
games for training and saves the final epoch. Pass `--device cuda` to use a
CUDA-enabled PyTorch environment.

The trainer uses `bardur-observable-v2`, combining 27 raw planes and 17 engineered
planes with 24 features per seat. It saves each encoded map to
`data/feature-cache/<feature-schema>/<observable-sha256>.npz` and reuses the
tensors on later runs. Each load verifies the source snapshot against the SQLite
artifact checksum. Missing or invalid cache files are rebuilt. The
[feature definitions](../src/polytopia_fairness/ml/engineered-features.md) cover
travel, reachability, expansion, and starting economy estimates.

Each run writes a new `results/` directory by default. Use `--out PATH` for
another run or a custom destination.

Pass `--augment` to train on all eight square-board orientations, including
the original. The trainer rotates or reflects all spatial planes together and
keeps the physical seats, player features, first mover, and outcome counts for
each view. It assigns layout families to splits before augmentation and uses
the recorded orientation for validation and test. This option assumes the
outcome probabilities are invariant to board orientation. It yields eight
times as many training views per epoch at the same batch size.

```sh
uv run --locked --with torch --with matplotlib polytopia-fairness train \
  --augment --out results/augmented
```

- `model.pt` stores the selected weights, architecture arguments, and feature schema.
- `log-loss.png` shows the learning curves and the saved epoch.
- `model-report.html` summarizes the model, dataset split, and held-out results.
- `metrics.json` records the feature schema, split membership, epoch losses, and evaluation metrics.
  Log loss and Brier score give each map equal weight. Accuracy and the confusion
  matrix count every game using its map's highest-probability outcome. Confusion
  matrix rows are actual outcomes and columns are predicted outcomes, in `outcomes`
  order. The report includes per-outcome and macro precision, recall, and F1.

Read the checkpoint with `torch.load(path, map_location="cpu", weights_only=True)`
and construct `PolytopiaFairnessCNN(**checkpoint["model_config"])`. Then call
`model.load_state_dict(checkpoint["model_state_dict"])` and `model.eval()`.
Pass `checkpoint["feature_schema"]` to `encode_observable` to reproduce the input
encoding for that checkpoint. Pass the `observable.npz` path to reuse the cache.
The encoder also supports raw-only v1 checkpoints.

## Installation and tests

From the repository root, with the existing simulator environment bootstrapped:

```sh
uv run --locked --with torch pytest -q tests/test_fairness_model.py tests/test_engineered_features.py
uv run --locked --with torch --with matplotlib pytest -q tests/test_fairness_training.py
```

Alternatively, in a standalone environment with PyTorch and pytest installed,
run `PYTHONPATH=src python -m pytest -q tests/test_fairness_model.py`. No engine
or checkpoint is needed for these tests. PyTorch is not yet pinned in the
project lock; pin and lock a suitable CPU/GPU build before collecting results.
The optional tests skip when PyTorch is unavailable.

## Tensor interface

| Argument | Shape | Meaning |
| --- | --- | --- |
| board | B,44,H,W | Raw and engineered spatial planes in checkpoint order |
| player_features | B,2,24 | Starting tech, economy, and engineered features for each physical seat |
| elo | B,2 | Pre-match Elo ratings; equal ratings for identical bots |
| first_mover | B,1 | +1 if physical seat 1 starts; -1 if seat 2 starts |
| returned logits | B,3 | seat_1_win, seat_2_win, draw |

All inputs must be on the same device. The board dtype should match the model
(e.g. float32). Each batch must have a common spatial size; adaptive pooling
supports different sizes across batches. The first 15 player features follow
`PLAYER_FEATURES` in this order (climbing, organization,
hunting, riding, fishing, archery, smithery, farming, philosophy, strategy,
roads), then stars/10, capital_level/5, capital_population/10, and income/10.
Nine engineered scalars describe access to villages, reachable land, usable
resources, capital upgrade cost, and capital separation.

## Architecture

```mermaid
flowchart TD
    M[Board B,C,H,W] --> CNN[5x5 then three 3x3 convs; dilations 1,1,2,2]
    CNN --> P[Adaptive average pool 4x4; flatten; linear to 128]
    T[Players B,2,24] --> E[Shared MLP 24 to 32 to 16]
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

# Example tensors. Use encode_observable for initial-state data.
model = PolytopiaFairnessCNN(map_channels=44, player_dim=24)
board = torch.randn(4, 44, 14, 14)
players = torch.zeros(4, 2, 24)
elo = torch.tensor([[1600, 1700]] * 4)
first_mover = torch.ones(4, 1)
labels = torch.tensor([0, 1, 2, 0])

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
optimizer.zero_grad()
loss = torch.nn.functional.cross_entropy(model(board, players, elo, first_mover), labels)
loss.backward()
optimizer.step()

model.eval()
probabilities = model.predict_fairness(board, players, first_mover)
imbalance = signed_imbalance(probabilities)
fairness = 100 * (1 - imbalance.abs())
```

Compare different kernels with the same dataset split and training budget:

```python
inputs = {"map_channels": 44, "player_dim": 24}
baseline = PolytopiaFairnessCNN(**inputs, kernel_sizes=(3, 3, 3, 3), dilations=(1, 1, 1, 1))
large = PolytopiaFairnessCNN(**inputs, kernel_sizes=(5, 5, 5, 5), dilations=(1, 1, 1, 1))
hybrid = PolytopiaFairnessCNN(**inputs)
```

Convolution widths, pool size, embedding sizes, player dimension, dropout and
Elo scale are also configurable. Save the configuration alongside the state
_dict_ for reproducible checkpoints.

## Data integration and limitations

- The encoder uses pre-action `observable.npz` fields from the handoff's
  generated Bardur starts. The checkpoint records the order of the raw and
  engineered planes and the player features.
- `map_labels` joins each starting map to the counts of `seat_1_win`,
  `seat_2_win`, and `draw`. Training uses the multinomial loss so that each game
  contributes one likelihood term. Layout-family IDs are used for splitting.
- The encoder maps engine mover seats 1 and 2 to `+1` and `-1` and keeps physical
  seat order in the board, player features, and outcomes. It uses the pinned
  rule table's technology IDs and the two generated Bardur capitals for income.
- Shared player weights do not guarantee seat-swap equivariance. Use consistent
  player-label augmentation, including board channels, ratings, turn order and
  outcome labels; consider explicit equivariance in a later model.
- Bot draws at the round cap and human draws may be different endpoints. Equal
  Elo inference is conditional on the training population and assumptions of
  the additive skill model. The handoff's results measure hero self-play on
  Lakes maps under the shared 100-round cap.
