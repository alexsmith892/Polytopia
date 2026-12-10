# Starting-map fairness model

The released predictor combines a **v3 grid CNN and a 143-feature multinomial
logistic regression**. It predicts `seat_1_win`, `seat_2_win`, and `draw` for
two identical Plato agents on 14×14 Bardur Lakes starts under the pinned
simulator, with fog, temperature-1 sampling, no search, and a 100-round cap.
Unresolved games at the cap count as draws. Native event randomness stays
conditional on the saved engine state.

The fitted bundle is tracked in [`models/`](../models/manifest.json). Its
manifest records feature schema `bardur-observable-v3`, model seed `20261205`,
training on **4,000 layouts and 120,000 games**, and both model checksums.
The v4/v5 encoders and village-aware architecture described later are
experimental options; `score` and `find` use the released v3 blend by default.

## Score a saved board

From the repository root:

```sh
uv run --frozen --extra inference --no-dev polytopia-fairness score examples/bardur-lakes
uv run --frozen --extra inference --no-dev polytopia-fairness score examples/bardur-lakes --json
```

Scoring requires matching `layout.npz` and turn-zero `observable.npz` files.
The loader checks agreement on terrain, structures, resources, and capital
locations, verifies model checksums, and checks the saved feature orders.
It runs on CPU without the simulator, training data, or downloaded weights.
The example blend predicts about **46.3% seat 1 win, 44.6% seat 2 win, and
9.2% draw**. Seat 1's conditional win probability among decisive games is
about **50.9%**.

For repeated scoring in Python, reuse one predictor:

```python
from pathlib import Path
from polytopia_fairness.ml.predict import FairnessPredictor

predictor = FairnessPredictor()
result = predictor.score(Path("examples/bardur-lakes"))
print(result["predictions"]["blend"])
print(result["decisive_player_1_win"])
```

`--json` includes the CNN, logistic, and blend predictions, the decisive win
probability, expected seat-1 score `p1 + 0.5 * p_draw`, and `model_id` (the
manifest's SHA-256). Use `--models PATH` to load another compatible bundle.
The release loader requires the v3 schema; selecting a newer encoder during
training does not replace the released models.

## Released architecture and inputs

| Component | Released configuration |
| --- | --- |
| CNN board input | `B,47,14,14`: 27 raw planes plus 20 engineered geometry, reachability, and expansion planes |
| CNN player input | `B,2,28`: 15 starting features, nine original engineered scalars, and four expansion scalars per physical seat |
| First mover | `B,1`: +1 for seat 1, −1 for seat 2 |
| Convolutions | Channels `47 → 16 → 32 → 64 → 64`; kernels `5,3,3,3`; dilations `1,1,2,2`; BatchNorm and ReLU |
| Board embedding | Adaptive 4×4 average pooling, then `1,024 → 128` |
| Player embedding | Shared `28 → 32 → 16` MLP per seat |
| Prediction head | `161 → 64 → 32 → 2`, with dropout 0.1 during training |
| Outcome head | Separate decisive advantage and draw logits at equal Elo |
| Symmetries | Eight training orientations; average eight probability vectors at inference; explicit seat relabeling symmetry |
| Logistic regression | 143 standardized features, L2 `0.0001`, seat-relabeled training examples and averaged predictions |

The CNN has a 15×15 receptive field and uses the pooled spatial grid with an
outcome-only head. For each orientation, with decisive logit `a` and draw logit `d`, its
probabilities are `(1 - sigmoid(d)) * sigmoid(a)`,
`(1 - sigmoid(d)) * (1 - sigmoid(a))`, and `sigmoid(d)`.

The logistic design combines the original 62 layout features, 19 additional
summaries and interactions, 56 difference/total features from the 28 per-seat
CNN inputs, and six village-chain features. Those last six summarize discounted onward
villages, the best follow-on hub, and early village chains for each seat as
differences and totals. The saved JSON includes feature order, means, scales,
coefficients, and intercepts. See the
[shared logistic design](../src/polytopia_fairness/ml/logistic_design.py) and
[spatial feature definitions](../src/polytopia_fairness/ml/engineered-features.md).

The blend is an arithmetic mean of the three outcome probabilities:

```text
p_blend = 0.803108084676649 * p_cnn + 0.196891915323351 * p_logistic
```

It combines probabilities before computing the decisive win ratio
`p1 / (p1 + p2)`. The signed imbalance `p1 - p2` and expected score
`p1 + 0.5 * p_draw` describe different quantities from that ratio.

## Training, evaluation, and screening

Five layout-family folds on **3,400 development layouts / 102,000 games**
selected the CNN epoch, logistic penalty, and blend weight. The remaining
600 layouts / 18,000 games formed the historical internal test set. Seed
`20261205` selected four CNN epochs. Both components were then refit on all
4,000 layouts / 120,000 games, keeping the development-selected settings
and blend weight. The full refit therefore includes the historical internal
test layouts in its training data.

The released models were evaluated on **810 separate layouts / 9,720 games**
(12 games per layout):

| Model | External log loss ↓ | Game accuracy ↑ |
| --- | ---: | ---: |
| Grid CNN | 0.7267 | 69.33% |
| Village-chain logistic regression | 0.7688 | 67.47% |
| Blend | **0.7194** | **70.06%** |

The external panel was also used in earlier model exploration. These results
measure performance on separate layout families, but a fresh untouched panel
would provide stronger evidence. See [evaluation](evaluation.md) for the
reproduction command, paired comparison, and subsequent v5 experiment, and the
[Plato experiment archive](../experiments/plato-fairness/README.md#reproduce)
for full training instructions. The SQLite `train` command below trains a
standalone CNN and does not reproduce the released blend.

`find` screens for a decisive seat-1 probability in **45–55%** and a predicted
draw rate at most **25%** by default. Fresh Plato playtests mark a board
`confirmed` only when its entire 95% Wilson interval for decisive seat-1 wins
is within **40–60%** and its draw-rate interval's upper bound is within the
draw limit. Insufficient evidence is `needs_more_games`; intervals wholly
outside a criterion yield `outside_fairness_rule`. These are fixed-budget
playtest intervals, not uncertainty intervals supplied by the predictor.

## Train on existing matches

The general SQLite trainer defaults to v2 and offers flags for v3–v5.
The following command selects the experimental v5 village-aware CNN. From
the repository root, run:

```sh
uv run --frozen --extra training polytopia-fairness train \
  --db data/datasets/fairness.sqlite3 --multinomial-features \
  --augment --average-orientations --conv-channels 16 32 64 64 \
  --factorized-outcomes --seat-symmetry --village-pooling \
  --out results/cnn-hybrid-v5
```

In a standalone NumPy, PyTorch, and Matplotlib environment, use
`PYTHONPATH=src python -m polytopia_fairness.cli train` with the same arguments.
The historical Hero handoff includes 556 audited games on 139 layout families,
with four games per map. It is separate from the released Plato training
archive. Omit `--db` to look for `data/fairness.sqlite3` and then
`data/datasets/fairness.sqlite3`. Choose `--config-id` when a database contains
multiple frozen configurations.

By default the trainer uses five layout-family folds and up to 20 epochs on CPU.
It reserves the same seeded 15% test holdout used by the earlier fixed split.
Each remaining family appears in validation once, with all its maps kept
together. The trainer selects the epoch with the lowest pooled out-of-fold log
loss, refits a fresh CNN on all development maps for that many epochs, then
evaluates the refit on the test holdout. Set `--folds K` to change the fold count.
The trainer caps K at the number of available development families. With one
family, it fits for the requested epochs without validation. With two families,
it uses two validation folds and has no separate test holdout. For GPU training,
use the standalone module command in a CUDA-enabled PyTorch environment and
pass `--device cuda`; the locked training extra installs CPU PyTorch on Linux
and Windows.

The example selects v5, combining 27 raw planes and 22 engineered planes with
68 features per seat. Feature flags are mutually exclusive; each newer schema
includes the earlier schema's inputs:

| Schema | Training flag | Board planes | Features per seat |
| --- | --- | ---: | ---: |
| `bardur-observable-v1` | Raw-only encoder; earlier checkpoints | 27 | 15 |
| `bardur-observable-v2` | Default (no feature flag) | 44 | 24 |
| `bardur-observable-v3` | `--expansion-features` | 47 | 28 |
| `bardur-observable-v4` | `--opening-features` | 49 | 37 |
| `bardur-observable-v5` | `--multinomial-features` | 49 | 68 |

The trainer saves each encoded map to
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
each view. It assigns layout families to splits before augmentation. By default
validation and test use the recorded orientation. This option assumes the
outcome probabilities are invariant to board orientation. It yields eight
times as many training views per epoch at the same batch size.

`--expansion-features` selects `bardur-observable-v3` with 47 board planes and
28 features per seat. `--capital-pooling` combines a global mean of the final
convolutional map with its activations at the two capitals. Use
`--conv-channels 8 16 32 32` for a narrower CNN and `--patience 5` for early
stopping on validation loss. `--model-seed` varies the training seed while
keeping the layout split fixed by `--seed`.
`--average-orientations` averages the eight predicted probability vectors at
validation and inference time. The saved model configuration carries this choice.
`--factorized-outcomes` estimates draw probability with one logit and the seat-1
win probability conditional on a decisive game with the other. Training
initializes both output biases from the smoothed training frequencies. In this
head, the Elo difference affects the conditional win probability.

```sh
uv run --frozen --extra training polytopia-fairness train \
  --augment --out results/augmented
```

- `model.pt` stores the selected weights, architecture arguments, and feature schema.
- `log-loss.png` shows the learning curves and the saved epoch.
- `log-loss.csv` records training, validation, and constant-baseline validation log loss for each
  epoch. `selected` marks the chosen epoch, and `refit_train_log_loss` records loss during the
  final fit. Validation columns are blank when there are fewer than two development families.
- `model-report.html` summarizes the model, dataset split, and held-out results.
- `metrics.json` records the feature schema, test and development split, each fold's membership
  and epoch metrics, pooled out-of-fold scores, and final fit and test metrics.
  Log loss and Brier score give each map equal weight. Accuracy and the confusion
  matrix count every game using its map's highest-probability outcome. Confusion
  matrix rows are actual outcomes and columns are predicted outcomes, in `outcomes`
  order. The report includes per-outcome and macro precision, recall, and F1.

For checkpoints from this standalone trainer, read with
`torch.load(path, map_location="cpu", weights_only=True)`
and construct `PolytopiaFairnessCNN(**checkpoint["model_config"])`. Then call
`model.load_state_dict(checkpoint["model_state_dict"])` and `model.eval()`.
Pass `checkpoint["feature_schema"]` to `encode_observable` to reproduce the input
encoding for that checkpoint. Pass the `observable.npz` path to reuse the cache.
The encoder also supports raw-only v1 checkpoints. Use `FairnessPredictor`
for the released bundle; its loader also translates the archived CNN's
`seat_swap` configuration into the current model's seat-symmetry arguments.

## V5 features and model options

V5 keeps v4's opening estimates and adds 31 scalars per seat from the multinomial
logistic baseline. The shared player encoder receives 68 features per seat;
the board input remains 49 planes. The additions include weighted territory
and shares, distance-decayed village and ruin access, local resource and terrain
counts, and opponent proximity interactions. These are computed from the initial
observable snapshot; a fitted logistic model is not required.
See the [v5 feature definitions](../src/polytopia_fairness/ml/engineered-features.md#multinomial-features-in-v5)
for their order and scaling.

`--seat-symmetry` takes half the difference of the original and seat-relabeled
decisive logits and averages their draw logits. Relabeling the board, players,
mover, and Elo swaps win probabilities while preserving draw probability at
evaluation. This relabeling does not simulate a change in the actual first mover.

`--village-pooling` summarizes CNN tile embeddings and counts for neutral
villages closer to each seat and for contested villages, alongside the board
embedding. It supports v3, v4, and v5. In the example above, the board embedding
uses adaptive 4-by-4 pooling. `--capital-pooling` instead combines a global mean
with the two capital embeddings and can also be combined with village pooling.

`--game-length-auxiliary` optionally predicts whether a game reaches at least
half its configured round cap (50 rounds for the 100-round pilot). Its binary
log loss enters training with weight `0.25` and appears separately in the loss
CSV. Inference still uses only starting inputs, and epoch selection uses outcome
log loss. Reports include draw Brier score, average precision, mean predicted
draw probability, and observed draw rate.

The results below describe earlier Hero v3 and v4 runs. Their labels, policies,
and evaluation sets differ from the release. For the full-data Plato v5
comparison, see the [additional CNN experiment](../experiments/cnn-expansion-v5/README.md).

## Historical v3 five-fold results

The half-width v3 CNN used channels `16, 32, 64, 64`, expansion features,
eight-orientation training and evaluation, and a separate draw logit. Five
layout-family folds covered 331 development maps (1,324 games). The original
58 test maps (232 games) were held out. Early stopping ended cross-validation
after epoch 9, and pooled out-of-fold log loss selected epoch 5. A fresh CNN
then trained on all 331 development maps for five epochs.

| Evaluation | Log loss | Baseline log loss | Brier score | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pooled out-of-fold validation at epoch 5 | 0.8446 | 0.8960 | 0.5144 | 60.9% (806/1,324) | 40.5% | 43.5% | 41.9% |
| Held-out test after refit | 0.8203 | 0.9420 | 0.4757 | 64.7% (150/232) | 43.1% | 47.5% | 45.1% |

The baseline uses training outcome frequencies for each fit. Classification
uses each map's highest-probability outcome for all four games on that map.
Macro scores average all three outcomes equally. Precision is recorded as
zero when the model makes zero predictions for an outcome.

| Evaluation | Outcome | Actual games | Predicted games | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Out-of-fold validation | Seat 1 win | 588 | 612 | 60.0% | 62.4% | 61.2% |
| Out-of-fold validation | Seat 2 win | 646 | 712 | 61.7% | 68.0% | 64.7% |
| Out-of-fold validation | Draw | 90 | 0 | 0.0% | 0.0% | 0.0% |
| Held-out test | Seat 1 win | 114 | 116 | 67.2% | 68.4% | 67.8% |
| Held-out test | Seat 2 win | 97 | 116 | 62.1% | 74.2% | 67.6% |
| Held-out test | Draw | 21 | 0 | 0.0% | 0.0% | 0.0% |

| Validation fold | Maps | Log loss at epoch 5 |
| --- | ---: | ---: |
| 1 | 67 | 0.8939 |
| 2 | 66 | 0.8338 |
| 3 | 66 | 0.7738 |
| 4 | 66 | 0.9330 |
| 5 | 66 | 0.7876 |

The refit scored lower test log loss than the earlier v3 fixed-split run at
the same seed (0.8203 versus 0.8771). The refit also used 58 more development
maps for training, so the comparison combines a change in epoch selection with
a larger fit. Draw was never the highest-probability outcome in either evaluation.

The tracked run artifacts are in
[`experiments/cnn-expansion-v3-half-5fold/`](../experiments/cnn-expansion-v3-half-5fold/).
Repeat the settings on CPU with a fresh output directory. Historical fits used
CUDA, so numerical results may differ across devices:

```sh
uv run --frozen --extra training polytopia-fairness train \
  --db data/fairness.sqlite3 --device cpu --augment --folds 5 --epochs 12 --patience 4 \
  --conv-channels 16 32 64 64 --expansion-features --average-orientations \
  --factorized-outcomes --out results/cnn-expansion-v3-half-5fold-repeat
```

## Historical v4 opening-feature verification

The v4 model adds opening-route estimates for village captures and ruin
exploration, capital upgrade timing, and land access between capitals. It keeps
all v3 inputs and stores the resulting 49 planes and 37 features per seat in the
same versioned per-map cache. [Feature definitions](../src/polytopia_fairness/ml/engineered-features.md#opening-features-in-v4)

```sh
uv run --frozen --extra training polytopia-fairness train \
  --db data/fairness.sqlite3 --device cpu --augment --folds 5 --epochs 12 --patience 4 \
  --conv-channels 16 32 64 64 --opening-features --average-orientations \
  --factorized-outcomes --seat-symmetry --village-pooling --game-length-auxiliary \
  --out results/cnn-opening-v4-all-5fold
```

A one-epoch CPU verification run enabled all four options on the same five
development folds and held-out test set. Its checkpoint and reports are in
`results/cnn-opening-v4-all-5fold-smoke/`.

| Evaluation | Log loss | Accuracy | Macro precision | Macro recall | Macro F1 | Draw average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Out-of-fold validation | 0.8361 | 61.6% | 41.1% | 44.2% | 42.5% | 0.0873 |
| Held-out test after refit | 0.8067 | 63.8% | 42.5% | 46.8% | 44.5% | 0.1456 |

The test model averaged 5.3% draw probability across games, with an observed
draw rate of 9.1% and zero draws selected as the highest-probability outcome.
The verification run measured the combined configuration for one epoch.

## Earlier expanded dataset comparison

The 389-map experiment used the same layout families for each comparison
(273 training, 58 validation, 58 test). Each half-width CNN used eight training
orientations per map, averaged predictions over the eight orientations during
evaluation, and selected its checkpoint by validation log loss. The table gives
the mean of two training seeds on this fixed split.

| Features | Outcome head | Validation log loss | Test log loss |
| --- | --- | ---: | ---: |
| v3 | Centered logits | 0.7646 | 0.9053 |
| v2 | Separate draw and decisive logits | 0.7476 | 0.8924 |
| v3 | Separate draw and decisive logits | 0.7461 | 0.8683 |

The v3 model with separate draw and decisive logits improved on the v3 centered
head at both seeds. The v3 feature gain versus v2 with the same head varied by
seed. Both v3 checkpoints scored below the earlier half-width CNN's test loss
of 0.8784, with paired test intervals that include zero.

### Held-out test analysis

The metrics below cover the same 58 test maps and 232 self-play games. Each
checkpoint was selected by validation log loss before test scoring. Accuracy
uses the highest-probability outcome for each map as the prediction for all
four games on that map.

| Checkpoint | Accuracy | Macro recall | Log loss | Brier score |
| --- | ---: | ---: | ---: | ---: |
| Earlier half-width CNN | 64.7% (150/232) | 47.2% | 0.8784 | 0.5092 |
| v3, seed 20261129 | 59.9% (139/232) | 44.7% | 0.8771 | 0.5179 |
| v3, seed 20261201 | 59.5% (138/232) | 43.5% | 0.8595 | 0.5075 |

The v3 checkpoint selected at seed 20261129 had the lower validation loss
of the two v3 runs (0.7324 versus 0.7598). The second seed had the lowest test
log loss and Brier score, while the earlier CNN led on accuracy and macro
recall. Using 10,000 paired bootstrap resamples of the 58 test maps, the 95%
intervals for v3 minus earlier CNN test log loss were [−0.0479, 0.0459] and
[−0.0623, 0.0259] in seed order. The test set leaves the probability gain
uncertain. The constant training-frequency predictor scored 0.9376 test log loss.

| Outcome | Observed games | Seed 20261129 predicted | Recall | Seed 20261201 predicted | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seat 1 win | 114 | 84 | 52.6% | 120 | 66.7% |
| Seat 2 win | 97 | 148 | 81.4% | 112 | 63.9% |
| Draw | 21 | 0 | 0.0% | 0 | 0.0% |

The v3 models assigned 6.3% and 6.4% mean draw probability, against an observed
9.1% draw rate. The earlier CNN also had zero draw recall. Seat-specific recall
varied across seeds. A retrospective majority pick from each map's four observed
outcomes would get 178 of 232 games correct (76.7%), the accuracy ceiling on
these observed games under the one-prediction-per-map rule.

## Installation and tests

From the repository root, use the locked CPU training dependencies:

```sh
uv run --frozen --extra training pytest -q tests/test_fairness_model.py tests/test_engineered_features.py tests/test_fairness_training.py
uv run --frozen --extra inference pytest -q tests/test_release_workflow.py -m "not integration"
```

Alternatively, in a standalone environment with PyTorch and pytest installed,
run `PYTHONPATH=src python -m pytest -q tests/test_fairness_model.py`. No engine
or checkpoint is needed for the standalone CNN tests. The release workflow
check loads the bundled models and needs no engine. PyTorch and Matplotlib
are captured in `uv.lock`; the `inference` and `training` extras use CPU
PyTorch on Linux and Windows. Historical GPU refits used PyTorch
`2.7.1+cu126`; use a CUDA-enabled environment for GPU training. The optional
CNN tests skip when PyTorch is unavailable.

## Tensor interface

The shapes below apply to the experimental v5 CNN on 14×14 maps. The released
v3 CNN uses 47 board planes and 28 features per seat, as documented above.
Read the schema and model configuration from the checkpoint being loaded.

| Argument | Shape | Meaning |
| --- | --- | --- |
| board | B,49,14,14 | 27 raw and 22 engineered spatial planes in checkpoint order |
| player_features | B,2,68 | Starting tech, economy, opening, and multinomial features for each physical seat |
| elo | B,2 | Pre-match Elo ratings; equal ratings for identical bots |
| first_mover | B,1 | +1 if physical seat 1 starts; -1 if seat 2 starts |
| returned scores | B,3 | Log probabilities with the factorized head; logits with the centered head, in seat_1_win, seat_2_win, draw order |

All inputs must be on the same device. The board dtype should match the model
(e.g. float32). Each batch must have a common spatial size; adaptive pooling
supports different sizes across batches. The first 15 player features follow
`PLAYER_FEATURES` in this order (climbing, organization,
hunting, riding, fishing, archery, smithery, farming, philosophy, strategy,
roads), then stars/10, capital_level/5, capital_population/10, and income/10.
The remaining 53 features are nine original engineered scalars, four v3 village
expansion scalars, nine v4 opening scalars, and 31 v5 multinomial scalars. The
schema table above gives the dimensions for earlier checkpoints.

## V5 engineered inputs

```mermaid
flowchart TD
    S["Turn-zero observable.npz"]
    S --> R["27 raw board planes<br/>Terrain, resources, structures, capitals,<br/>ownership, units, and exploration"]
    S --> G["Geometry and static movement graphs<br/>Starting unit, tech, terrain, and roads"]
    S --> U["Direct population actions<br/>Starting tech, resource tiles, and ownership"]
    S --> T["15 starting features per seat<br/>11 tech flags, stars, capital level,<br/>population, and income"]
    G --> M["17 original engineered planes<br/>Capital, village, and ruin distances<br/>Reachability, arrival advantage, and valid tiles"]
    G --> V["3 expansion planes<br/>Village population potential for both seats<br/>and contested villages"]
    U --> V
    G --> A["2 opening planes<br/>Objective completion turns for each seat"]
    G --> F["9 original engineered features per seat<br/>Village access, reachable land, capital<br/>resources, upgrade cost, and capital separation"]
    U --> F
    G --> E["4 expansion features per seat<br/>Clear and contested villages,<br/>travel to productive villages, best nearby yield"]
    V --> E
    G --> O["9 opening features per seat<br/>Village and ruin routes, upgrade timing,<br/>capital access and bottlenecks"]
    U --> O
    S --> L["31 multinomial features per seat<br/>Weighted territory, village and ruin access,<br/>resources, terrain, and proximity interactions"]
    R --> B["Board tensor<br/>49 × 14 × 14"]
    M --> B
    V --> B
    A --> B
    T --> P["Player tensor<br/>2 seats × 68 features"]
    F --> P
    E --> P
    O --> P
    L --> P
    S --> Q["First mover<br/>+1 for seat 1, −1 for seat 2"]
```

Distances and reachability come from the pre-action snapshot. The village
population planes estimate direct resource potential adjacent to each
neutral village. The opening planes add completion timing, and the multinomial
metrics enter only the player vectors. The
[feature definitions](../src/polytopia_fairness/ml/engineered-features.md)
give the ordering, scaling, missing-value conventions, and movement assumptions.

## V5 CNN architecture

This diagram follows the training command above, including its explicit
half-width channels, village pooling, seat symmetry, and factorized outcomes.
The default convolution widths without `--conv-channels` are `32, 64, 128, 128`.

```mermaid
flowchart TD
    B["49 board planes<br/>27 raw + 22 engineered"] --> V["Four rotations and their reflections"]
    V --> S["Original and seat-relabeled inputs<br/>Swap seat planes and players,<br/>negate signed planes and first mover"]
    P["68 features per seat<br/>15 starting + 53 engineered"] --> S
    O["First mover ±1"] --> S
    S --> C["Shared CNN<br/>Channels 49 → 16 → 32 → 64 → 64<br/>Kernels 5, 3, 3, 3 · dilations 1, 1, 2, 2"]
    C --> M["Adaptive average pool to 4 × 4<br/>Flatten and project 1,024 → 128"]
    C --> N["Village means and log1p counts<br/>Three groups × 65 values<br/>Project 195 → 32"]
    S --> E["Shared seat MLP 68 → 32 → 16<br/>Two ordered seat embeddings"]
    M --> F["Concatenate 128 + 32 + 32 + 1 = 193 features"]
    N --> F
    E --> F
    S --> F
    F --> H["Shared prediction MLP 193 → 64 → 32 → 2"]
    H --> Y["Combine paired scores<br/>Half-difference of advantage logits<br/>Mean of draw logits"]
    Y --> D["Draw probability<br/>p_draw = sigmoid(d)"]
    Y --> W["Seat 1 given a decisive result<br/>p_decisive = sigmoid(a + skill)"]
    R["Elo difference<br/>Skill is zero for equal Elo"] --> W
    D --> Q["Per-view probabilities<br/>Seat 1 win, seat 2 win, draw"]
    W --> Q
    Q --> A["Average the eight probability vectors"]
```

Each convolution uses stride 1 and same-size zero padding, followed by BatchNorm
and ReLU. The receptive field is 15×15. The head applies dropout of 0.1 after
its first ReLU during training. With `skill = ln(10) * (Elo1 - Elo2) / 400`,
each view returns probabilities `(1 - p_draw) * p_decisive`,
`(1 - p_draw) * (1 - p_decisive)`, and `p_draw` in outcome order. The Elo
difference affects the decisive win split. Seat features, first mover, and Elo
stay fixed across orientations. Training treats the eight orientations as
separate augmented examples. Validation and inference average their
probabilities. Village pooling groups neutral villages by seat-1 advantage,
seat-2 advantage, and contested status, concatenating each group's mean tile
embedding with its `log1p` count before projection. Empty groups contribute
zeros. Seat symmetry runs the same encoders and head on both seat labelings,
then combines their scores before the outcome probabilities are computed.

Adding `--game-length-auxiliary` gives the prediction head a third output during
training. Its paired scores are averaged like the draw score. The public
inference methods still return the three outcome probabilities or scores.

Checkpoints with the default centered head use the three logits
`[(a + skill) / 2, -(a + skill) / 2, d]`. Their softmax lets the Elo difference
affect draw probability. The starting advantage `a` incorporates the starting
position, tribe, and turn order.

```python
import torch
from polytopia_fairness.ml import PolytopiaFairnessCNN, signed_imbalance
from polytopia_fairness.ml.data import (
    FEATURE_NAMES, MULTINOMIAL_FEATURE_SCHEMA, seat_swap_channels,
)

# Example tensors. Use encode_observable for initial-state data.
channels, player_names = FEATURE_NAMES[MULTINOMIAL_FEATURE_SCHEMA]
permutation, signed_channels = seat_swap_channels(channels)
inputs = {
    "map_channels": len(channels),  # 49
    "player_dim": len(player_names),  # 68
    "conv_channels": (16, 32, 64, 64),
    "factorized_outcomes": True,
    "average_orientations": True,
    "seat_permutation": permutation,
    "seat_signed_channels": signed_channels,
    "village_pool_channels": tuple(channels.index(name) for name in (
        "tiles.structure=1", "tiles.capital=1", "tiles.capital=2",
        "expansion_advantage", "contested_village",
    )),
}
model = PolytopiaFairnessCNN(**inputs)
board = torch.zeros(4, 49, 14, 14)
players = torch.zeros(4, 2, 68)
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
- Shared player weights alone do not guarantee seat-swap equivariance.
  `--seat-symmetry` explicitly enforces it during evaluation by combining both
  seat labelings. When relabeling inputs, swap board channels, player features,
  ratings and win labels, and negate signed board channels and the first mover.
- Bot draws at the round cap and human draws may be different endpoints. Equal
  Elo inference is conditional on the training population and assumptions of
  the additive skill model. The handoff's results measure hero self-play on
  Lakes maps under the shared 100-round cap.
