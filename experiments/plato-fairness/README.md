# Plato map-fairness experiments

This folder documents the Polytopia project’s pregame map-fairness experiments. It covers the original baselines, the features and model changes we tested, and the classifier refits on all **120,000 games across 4,000 maps**. A teammate can review the aggregate results from this checkout or use the training commands to reproduce them from the original campaign archives.

## Where to start

| I want to… | Start here |
|---|---|
| Understand what a fairness prediction means | [Prediction target](#prediction-target) |
| Find the best-supported model and see its scores | [Updated training on the full archive](#updated-training-on-the-full-archive) |
| Explain what we tried in the presentation | [Original baselines](#original-cnn-and-logistic-baselines), [ablations](#feature-and-architecture-ablations), and [village supervision](#katago-inspired-village-supervision) |
| Check the exact numbers behind the report | [Machine-readable results](results/) and [how to read the reports](#how-to-read-the-reports) |
| Run a prediction from a frozen starting map | [Score one saved map](#score-one-saved-map) |
| Compare the village-aware CNN on the same splits | [Additional CNN comparison](../cnn-expansion-v5/README.md) |
| Rerun data preparation and training | [Reproduce](#reproduce) |

The experiment code lives in [`overlay/`](overlay/), the cluster entry points live in [`slurm/`](slurm/), and the focused symmetry and label tests live in [`tests/`](tests/). The overlay adds experiment versions of the ML modules to Python’s search path. It uses the repository’s existing simulator, shared feature extraction, and campaign format. Enabling the overlay is an explicit step in the commands below.

## Prediction target

Given the untouched initial board, the classifier produces a probability distribution over **Seat 1 win, Seat 2 win, and draw**, in that order. Both seats use Kevin Zhang’s original Plato checkpoint. The estimate therefore describes seat advantage for this bot matchup under the recorded rules. The organizer can inspect the initial map even though the agents play with fog. Inputs include the starting terrain, resources, cities, units, and first mover. All action traces and outcomes are collected after the start and enter the learning pipeline as labels.

To summarize advantage as one number, use `Seat 1 expected score = P(Seat 1 win) + 0.5 × P(draw)`. A prediction of **0.55 / 0.35 / 0.10** gives Seat 1 an expected score of **0.60**. A map with **0.47 / 0.47 / 0.06** and one with **0.04 / 0.04 / 0.92** both give a score of **0.50**. The draw probability distinguishes an even contest from a likely stalemate. Report all three probabilities whenever the audience will use the result to choose maps.

The models give a pregame screening estimate. A fairness criterion such as an expected score in the 45%–55% band also needs uncertainty about that estimate. In an exploratory audit of 1,000 maps with 30 games each, two groups of 15 games agreed on the favored seat about **96%** of the time when both groups showed a favorite. A map inside the 45%–55% band in one group was inside it in the other about **31%** of the time. That check measures the repeatability of short simulation batches under these rules. It motivated the idea of using extra games to verify promising maps. The committed classifier outputs probabilities, and the archive results cover their predictive quality.

## Data and evaluation

### Game and source configuration

| Setting | Value |
|---|---|
| Map | 14×14 Lakes, Bardur versus Bardur, two seats |
| Playing policy | `vendor/polytopia-bot/weights/plato/final.npz` on both seats |
| Plato checkpoint SHA-256 | `aced9e4ea74527631b63236a0e0697bff37896549d7349083698d672c15e9420` |
| Pinned bot/engine revision | `03b8dd2680e2fbff716e1a14d9857e951b87f0ea` |
| Play settings | Fog enabled, peace legal, resignation disabled, sampled actions at temperature 1, tree search disabled |
| Outcome | The native elimination decides the winner. A game reaching the 100-round cap is recorded as a draw. |
| Replication | Identical saved starting state and initial engine randomness for each map, with separate policy seeds by seat and replicate |

The collection pipeline descended from the matched Hero/Plato study. The tables in this README use the subsequent Plato-only campaigns. The current evidence covers this Plato checkpoint, game rules, and map generator. Human play, other tribes, other map sizes, and other agents may change which positions are advantageous. [Generation and verification instructions](collection.md)

### What the archive contains

The first campaign collected **30 games on each of 1,000 layouts**. The extension added **15 games on each of 3,000 new layouts**, giving the 75,000-game archive. The top-up collected **15 additional games on those same 3,000 extension layouts**, using disjoint policy seeds. That produced **30 games per layout** on all 4,000 layouts. The original campaign directories are named `campaign`, `extension-45k/campaign`, and `extension-topup-45k/campaign` relative to the experiment storage root.

A campaign’s `plan.json` records its frozen layout identities, input digests, rule configuration, seeds, and expected replication. The original layout directories contain an engine `initial-state.npz`, a pregame `observable.npz`, and a `layout.npz` used for engineered features. Compressed game records contain the final outcome and action trace. `games.jsonl` is the compact outcome index, and `verification.json` records the expected and completed counts. The top-up refers back to the extension’s starting states. Preparation checks their identities and merges their outcome counts into the existing map rows.

| Dataset | Layout families | Games | Use |
|---|---:|---:|---|
| Original archive | 4,000 | 75,000 | Early model development and internal test |
| Original development split | 3,400 | 63,780 | Fit and five-fold model selection |
| Original internal test | 600 | 11,220 | Held-out model comparison |
| Expanded archive | 4,000 | 120,000 | Same families with 30 games each |
| Expanded development split | 3,400 | 102,000 | Matched model comparison and blend tuning |
| Expanded internal test | 600 | 18,000 | Original holdout families with more repeats |
| External batches | 200 + 250 + 360 | 9,720 | Separate, mutually disjoint layouts at 12 games each |

### Splits and scoring

A layout family groups rotations, reflections, and seat swaps of the same standardized starting layout. Repeated games, symmetry augmentations, and both seat labelings stay in the same split. This matters because a rotated version of a training map can have the same structure as a test map. The split seed `20261204` reproduces the original 600 test families. The other 3,400 maps define five development folds. The expanded experiments use separate CNN initialization and data-order seeds `20261204` and `20261205` with the same map assignment.

Both models train on one observed outcome distribution per layout. For example, 18 Seat 1 wins, 8 Seat 2 wins, and 4 draws give frequencies of **0.60 / 0.267 / 0.133**. The training code scores the predicted probabilities against these frequencies. It gives each map equal weight, including in the 75,000-game archive where some maps had 15 games and others had 30.

| Measurement | Interpretation |
|---|---|
| **Mean per-map log loss** | For each map, take the weighted average of `−log(predicted probability)` for the outcomes that occurred. Average those map scores equally. This is the primary criterion because a confident prediction for the wrong outcome deserves a larger penalty. Lower is better. |
| **Multiclass Brier score** | Measures squared error across the three predicted probabilities against the one-hot game outcomes, averaged within maps and then across maps. Lower is better. |
| **Game-weighted accuracy** | The proportion of games whose outcome matches the highest-probability class on their map. Accuracy can improve even when predicted probabilities become worse. |
| **Seat-score RMSE** | Measures error in the expected score `P(win) + 0.5 × P(draw)` across layouts. Reports with noise adjustment estimate the part of the error attributable to finite repeats. |
| **Paired 95% bootstrap interval** | Compare two model losses on each of the same maps, then resample those maps to estimate the range of plausible mean differences. This quantifies variation across maps with each fitted model held fixed. The two seed runs give a separate view of training variability. |

The 75,000-game and 120,000-game internal test counts differ, even though the layouts are the same. Use the equal-split comparisons within a table to assess a model change. The 810 external maps were held out from every fit in the expanded run and had already been used for earlier experiments. They provide external validation for the refit. A new, previously unused set would provide a stronger final check after the modeling choices documented here.

## Original CNN and logistic baselines

### How the baseline models work

The original multinomial logistic regression turns each layout into **62 numbers**, including the first-mover flag. The features summarize the starting geometry, resources, village access, and capital surroundings, with quantities such as the difference in access between the two seats. The model standardizes features using the training maps, builds a weighted score for each of the three outcomes, and converts those scores to probabilities with a softmax. L2 regularization discourages large weights. Training also evaluates the layout with seat labels flipped. At prediction time, the model averages both seat labelings after mapping the swapped outputs back to their original seats.

The original grid CNN takes **47 turn-zero board planes**, **28 features per seat**, and the first-mover flag. Board planes include terrain, structures, resources, starting units, capitals, and engineered travel information. Its four convolutional layers have widths **16, 32, 64, and 64**. Adaptive average pooling summarizes the grid into a **4×4** set of regions. The prediction head combines those regions with both player feature vectors and the first-mover flag.

The CNN estimates a probability of a draw and a probability that Seat 1 wins given a decisive game. If those outputs are `d` and `w`, the three reported probabilities are `[(1 − d) × w, (1 − d) × (1 − w), d]`. Seat relabeling exchanges the two win probabilities while preserving the draw probability. The trainer uses all eight rotations and reflections of each map. Inference averages their probability distributions.

### What we tested first

Round income is recurring stars per turn after both seats finish the specified round. The auxiliary targets are the Seat 1 minus Seat 2 income gaps averaged over games reaching round 5 or 7. The CNN still predicts both income and game outcomes from the starting map. The comparison tests whether learning an intermediate part of the opening improves outcome probabilities.

The pooling study changes how the outcome head reads the convolutional features. Capital pooling reads each capital and the board average. Travel-time pooling summarizes nearby and farther tiles for both seats and adds a summary of contested villages. Grid pooling keeps coarse spatial information across the board.

| Original 600-map comparison | Log loss |
|---|---:|
| Original logistic features | 0.8042 |
| Grid CNN | **0.7261** |
| Grid CNN plus round-5 income prediction | 0.7307 |
| Grid CNN plus round-7 income prediction | 0.7263 |
| Travel-time pooling | 0.7294 |
| Capital pooling | 0.7352 |

Grid pooling performed best in the pooling comparison. The round-7 income head nearly tied win-only on log loss, and the round-5 score was worse. The baseline grid CNN reached **67.75% game-weighted accuracy** on this holdout. [Original comparisons](results/75k-baselines.json) · [Pooling](results/75k-pooling.json)

## Richer logistic regression and the first blend

The richer multinomial logistic model expands the input from 62 to **137 features**. It adds turn-zero estimates of time to villages and ruins, reachability, opportunities to upgrade villages and expand income, first-mover interactions, and differences and totals across the two starts. A difference feature can indicate which seat has an advantage. A total can indicate how much opportunity the map offers both seats. This lowered original-holdout log loss from **0.8042 to 0.7732**. A factorized logistic alternative that predicts the draw and decisive-game components separately also improved on the original logistic model, with a 0.7785 internal score.

The blend fits a single weight `a` between zero and one and returns `a × CNN probabilities + (1 − a) × logistic probabilities`. It combines complete three-outcome distributions. For example, with a CNN weight of 0.80, a CNN prediction of `[0.60, 0.30, 0.10]` and a logistic prediction of `[0.48, 0.40, 0.12]` become `[0.576, 0.320, 0.104]`. A single weight keeps the blend easy to reproduce and interpret.

To tune that weight, the component models generate out-of-fold predictions for the development maps. Each such prediction comes from a component fitted on the other four folds. The blend chooses the weight that minimizes development log loss. Evaluation then uses component models fitted on the entire development split and keeps the learned weight fixed. The earlier fitted CNN weights were 86% and 81%.

| Evaluation set | First seed, CNN → blend | Second seed, CNN → blend |
|---|---:|---:|
| Original 600-map holdout | 0.7263 → **0.7230** | 0.7348 → **0.7202** |
| 200 separately generated maps | 0.7478 → **0.7406** | 0.7634 → **0.7376** |

On the 200-map test, the paired log-loss gains were 0.0013–0.0137 and 0.0081–0.0477 across the two seeds. A second blend weight for the draw component yielded similar results. Temperature scaling helped one seed. The plain blend gives the clearest probability result from this stage. [First-seed fit](results/75k-classifiers-seed-1.json) · [Second-seed fit](results/75k-classifiers-seed-2.json) · [First confirmation](results/75k-confirmation-seed-1.json) · [Second confirmation](results/75k-confirmation-seed-2.json)

## Feature and architecture ablations

- **Village chains.** A start with one convenient village can expand further when that village leads to several others. The chain features estimate onward villages accessible from promising first villages, the best first village for continued expansion, and how quickly the player can reach two villages. The extractor uses turn-zero reachability and a short terrain-aware search between villages. Each of the three per-seat quantities contributes a difference and a total, adding **six features**. Fresh 250-map log loss improved from **0.7774 to 0.7665** after adding them to the ridge-regularized multinomial model. The paired improvement interval was **0.0018 to 0.0205**. On the original holdout the same change went from 0.7716 to 0.7689, with uncertainty spanning zero. Adding route safety, race pressure, and technology unlock features together with chains gave 0.7667 on the fresh set. Replacing the richer logistic input in the existing blend with its chain-augmented counterpart improved point estimates by 0.0010–0.0014 on fresh layouts, with both paired intervals spanning zero. [Feature additions](results/75k-feature-additions.json) · [Chain blend, first seed](results/75k-village-chain-blend-seed-1.json) · [Chain blend, second seed](results/75k-village-chain-blend-seed-2.json)
- **CNN and MLP alternatives.** A single linear outcome layer replaced the CNN’s prediction MLP. On 250 fresh maps it went from 0.7406 to 0.7385 and from 0.7614 to 0.7483, with both paired intervals spanning zero. The deeper and residual CNNs were sensitive to the seed and comparison set. The tabular MLPs provided another baseline, with gains that varied across holdouts. [First-seed ablations](results/75k-ablation-seed-1.json) · [Second-seed ablations](results/75k-ablation-seed-2.json)
- **End-to-end CNN correction.** The frozen logistic regression supplies the starting probability distribution, represented as log probabilities. A trainable CNN produces additive corrections, and a softmax produces the updated distribution. The correction starts at zero, so the combined model starts with the logistic predictions. This tests whether training the CNN specifically to fix logistic errors beats training both component predictors separately. On 360 external layouts the probability blend and the correction scored 0.7247 and 0.7255 on the first seed. On the second they scored 0.7041 and 0.7239, a paired difference of 0.0011–0.0387 in favor of the blend. [First correction](results/75k-residual-hybrid-seed-1.json) · [Second correction](results/75k-residual-hybrid-seed-2.json)

## KataGo-inspired village supervision

KataGo’s ownership head provides a spatial prediction task alongside game outcome prediction. To adapt that idea, we recorded the seat that first captured each initially neutral village from the accepted action traces. The replay audit used eight games per layout on 1,000 layouts and measured the outcome score on the other 22 games per layout. The capture-gap correlation with that score was **0.48** through round 7, **0.63** through round 10, and **0.72** through round 15. By round 15, 93% of eventual first captures had occurred. The full-game correlation was 0.73. [KataGo paper](https://arxiv.org/abs/1902.10565)

The unit of the target is a **starting neutral village**. The first successful capture counts even if the village changes hands later. The round-7 head predicts first capture by either seat, or unclaimed through round 7. The timed round-15 head distinguishes each seat’s first capture in rounds 1–7 from one in rounds 8–15 and includes an unclaimed class. For example, if ten replays give a village five early Seat 1 captures, two late Seat 2 captures, and three unclaimed outcomes, the target is a probability distribution over those counts.

Both versions attach a small spatial head before the CNN pools its board features. The auxiliary cross-entropy uses a weight of **0.2** and scores labeled village tiles. Spatial augmentation rotates the targets with the board, and seat relabeling exchanges the appropriate capture classes. The game-outcome head retains the original win/loss/draw target and sees only turn-zero inputs. We scored the outcome probabilities to decide if the extra supervision helped.

| Model | Internal mean over two seeds | External seed 1 | External seed 2 |
|---|---:|---:|---:|
| Grid CNN | 0.7381 | 0.7307 | **0.7305** |
| Round-7 head | 0.7447 | 0.7481 | 0.7432 |
| Timed round-15 head | **0.7323** | **0.7213** | 0.7457 |

The timed head gave the better internal result and mixed external results. The second external seed’s log loss was 0.0152 worse than the grid baseline, with a paired 95% interval of 0.0007 to 0.0304 worse. We retained the outcome-only grid architecture for the updated classifier comparison. [Full village-supervision report](results/120k-village-supervision.json)

## Updated training on the full archive

The updated comparison fits the original, rich, and rich-plus-chain logistic models on the 3,400-map development split, choosing L2 by five-fold log loss. The candidate penalties were 0.0001, 0.001, and 0.01. The comparison reuses the two aligned win-only CNN fits from the village experiment. It estimates one CNN weight per seed and logistic feature set from matched development predictions. The blend is a weighted arithmetic mean of the three outcome probabilities.

The deployment refits reinitialize both grid CNN seeds and fit on all **120,000 games**, with their development-selected epoch counts of five and four. All three logistic designs also refit on all 4,000 maps with their selected L2 values. The blend weights stay fixed at the development-fitted values. Full-archive models are scored on the external maps, since the 600 internal maps now contribute to those fits.

| Model | Matched internal, seed 1 | Matched internal, seed 2 | Matched external, seed 1 | Matched external, seed 2 | Full refit external, seed 1 | Full refit external, seed 2 |
|---|---:|---:|---:|---:|---:|---:|
| Original logistic features | 0.8060 | 0.8060 | 0.8016 | 0.8016 | 0.8002 | 0.8002 |
| Rich logistic | 0.7701 | 0.7701 | 0.7773 | 0.7773 | 0.7752 | 0.7752 |
| Rich logistic plus village chains | 0.7667 | 0.7667 | 0.7711 | 0.7711 | 0.7688 | 0.7688 |
| Grid CNN | 0.7388 | 0.7375 | 0.7307 | 0.7305 | 0.7355 | 0.7267 |
| Grid CNN + rich logistic | 0.7277 | 0.7321 | 0.7237 | 0.7278 | 0.7288 | 0.7205 |
| Grid CNN + village-chain logistic | **0.7268** | **0.7311** | **0.7223** | **0.7267** | **0.7277** | **0.7194** |

- **Standalone logistic.** The 143-feature village-chain model lowered full-refit external log loss by 0.0064 relative to the 137-feature rich model. The paired 95% improvement interval was 0.0014–0.0116. The original 62-feature fit selected L2 of 0.001. Both richer fits selected 0.0001.
- **Blend.** The development data placed 75.3% and 80.3% weight on the CNN in the chain blend. For the full-data refits, it improved on the grid CNN by 0.0078 and 0.0073 on the external maps. Both paired intervals favored the blend. The second seed had the best development blend score and achieved **0.7194 log loss and 70.1% game-weighted accuracy** on the external set.
- **Effect of using all 4,000 maps.** The chain blend’s first seed went from 0.7223 to 0.7277, and the second went from 0.7267 to 0.7194, on the same external maps. The benefit of combining the models was more consistent than the change from one full-archive refit.

The refit ran on UVA Slurm jobs `7057656`, `7057657`, and `7057658`. All jobs completed successfully. [Updated comparison and paired intervals](results/120k-refit-comparison.json)

## How to read the reports

Start with [`results/120k-refit-comparison.json`](results/120k-refit-comparison.json). The root objects `archive`, `matched_fit`, and `external_sources` record the size and composition of the comparison. `logistic` contains the selected L2 penalties, the development scores for each tried penalty, and the feature names in order. Under `seeds`, the keys `20261204` and `20261205` each contain the following evaluations.

| Report key | Fitted on | Evaluated on | Use it to answer |
|---|---|---|---|
| `matched_internal` | 3,400 development maps | 600 historical test maps | Did a model change help on the original map split after increasing replication? |
| `matched_external` | 3,400 development maps | 810 external maps | Did the improvement carry over to separate layouts at the same training size? |
| `full_external` | All 4,000 archive maps | The same 810 external maps | How did the final full-data checkpoints perform? |

Each evaluation contains a `scores` section and a `paired` section. For example, the seed `20261205` full-refit blend’s score appears at `seeds["20261205"]["full_external"]["scores"]["blend-chains"]`. In the paired table, `blend-chains vs cnn-grid` is **blend loss minus CNN loss**. A negative number favors the blend. For the full refits, the intervals were **−0.0131 to −0.0030** on seed 1 and **−0.0122 to −0.0028** on seed 2.

Both blend seeds score the same logistic fit on each set. Their CNN component and learned blend weight differ. `game_weighted_accuracy` weights every game equally. `expected_accuracy` first averages the winning-class match rate within each map and then averages the maps. These agree on sets with uniform replication. Use `multiclass_brier` for the three-outcome Brier score.

For a project slide, use the three-way outcome probabilities to illustrate what the tool predicts and use the **full-refit external** table for its quantitative result. Use the **matched** tables when explaining what changed between models. Historical JSON files keep the ablation details available for readers who want to check each experiment’s test set and uncertainty.

## Score one saved map

The seed `20261205` grid CNN plus village-chain logistic model is the natural first bundle to try. It had the lowest out-of-fold loss among the updated blends. Its CNN weight is approximately **0.8031**. The three files below are produced by the full refit. On the original workstation they are under `runs/plato-refit-120k-20261205/`. On UVA the run folder is `polytopia-plato-20261204/model-refit-120k-20261205/` relative to the training account. Obtain access to the bundle or generate it with the reproduction steps below.

| File | Purpose |
|---|---|
| `cnn-grid-20261205.pt` | CNN weights, model configuration, input schema, and full-refit receipt |
| `logistic-rich-plus-chains.json` | Logistic coefficients, feature order, standardization parameters, and selected L2 |
| `blend-weights.json` | The weights fitted on development predictions for both seeds and both logistic variants |

Use the Python environment and overlay configured in [Reproduce](#reproduce). Set `MAP_DIR` to the folder for one compatible initial layout with `observable.npz` and `layout.npz`. Set `ARTIFACTS` to the model bundle directory. The example uses CPU inference and does not launch the game simulator.

```bash
"$PYTHON" - "$MAP_DIR" "$ARTIFACTS" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np
import torch

from polytopia_fairness.ml.data import EXPANSION_FEATURE_SCHEMA, encode_observable
from polytopia_fairness.ml.logistic import extract_features
from polytopia_fairness.ml.model import OUTCOMES, PolytopiaFairnessCNN
from polytopia_fairness.ml.plato_feature_experiments import _chain_features, _with_seat_features
from polytopia_fairness.ml.plato_logistic_experiments import logistic_designs

map_dir, artifacts = map(Path, sys.argv[1:])
with np.load(map_dir / "observable.npz", allow_pickle=False) as snapshot:
    board, players, mover = encode_observable(snapshot, 14, feature_schema=EXPANSION_FEATURE_SCHEMA)
with np.load(map_dir / "layout.npz", allow_pickle=False) as layout:
    features, names = extract_features(dict(layout))

inputs = {"boards": board[None], "players": players[None],
          "logistic_features": np.append(features, mover)[None]}
rich = logistic_designs(inputs, (*names, "first_mover"))["logistic-rich"]
design = _with_seat_features(rich, _chain_features(inputs))
saved_logistic = json.loads((artifacts / "logistic-rich-plus-chains.json").read_text())
if list(design.feature_names) != saved_logistic["features"]:
    raise ValueError("The map encoder and logistic checkpoint use different feature orders")
logistic = design.predict_rows(saved_logistic["fit"], np.array([0]))[0]

saved_cnn = torch.load(artifacts / "cnn-grid-20261205.pt", map_location="cpu", weights_only=True)
model = PolytopiaFairnessCNN(**saved_cnn["model_config"]).eval()
model.load_state_dict(saved_cnn["model_state_dict"])
cnn = model.predict_fairness(
    torch.from_numpy(board[None]), torch.from_numpy(players[None]),
    torch.tensor([[mover]], dtype=torch.float32),
)[0].numpy()

weights = json.loads((artifacts / "blend-weights.json").read_text())
weight = weights["20261205"]["blend-chains"]["cnn_weight"]
probability = weight * cnn + (1 - weight) * logistic
for name, value in zip(OUTCOMES, probability, strict=True):
    print(f"{name}: {value:.1%}")
print(f"Seat 1 expected score: {probability[0] + 0.5 * probability[2]:.1%}")
PY
```

## Reproduce

### 1. Set up the experiment environment

Run commands from the repository root. Use the locked CPU training environment
for the prepared archive with `uv sync --frozen --extra training`. For native
replay and collection as well, initialize the pinned submodule and add
`--extra simulation` to that command.

Run commands from the repository root. For collection or replay, use the pinned engine and weights from the submodule. On Linux or WSL, [`scripts/bootstrap.sh`](../../scripts/bootstrap.sh) initializes the submodule, builds the engine, and installs the project environment. For classifier training, add NumPy, SciPy, PyTorch, and Matplotlib. Use a CUDA-capable PyTorch environment for GPU fits. The original full refits recorded PyTorch `2.7.1+cu126`, AdamW with learning rate `0.001`, and batches of 32. A CPU-only environment is sufficient to read results, fit logistic regression from prepared archives, or score saved maps.

```sh
export PYTHON="$PWD/.venv/bin/python"
export POLYTOPIA_PYTHON="$PYTHON"
export PYTHONPATH="$PWD/experiments/plato-fairness/overlay:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
"$PYTHON" -m polytopia_fairness.ml.plato_updated --help
```

If using a workstation or cluster environment with a different Python path, set `PYTHON` and `POLYTOPIA_PYTHON` to that interpreter. On Windows PowerShell, set `$env:PYTHONPATH = 'experiments/plato-fairness/overlay;src'` from the repository root. Use the Linux Bash examples for Slurm jobs. The Slurm scripts inherit the overlay path.

If the test dependencies are installed, run the focused experiment tests before submitting large jobs.

```sh
"$PYTHON" -m pytest -q experiments/plato-fairness/tests
```

### 2. Locate or prepare the inputs

Use absolute paths under shared storage for cluster jobs. Set these shell variables to the existing data locations or to new destinations for a reproduction.

| Variable | Path contents |
|---|---|
| `ORIGINAL` | The verified 1,000-map, 30,000-game campaign directory |
| `EXTENSION` | The verified 3,000-map, 45,000-game extension directory |
| `TOPUP` | The second 45,000-game campaign directory for those same extension layouts |
| `BASE` | The encoded NPZ from `ORIGINAL` plus `EXTENSION`, with 4,000 map rows |
| `LABELS` | The expanded NPZ with 120,000 outcome counts and first-capture targets aligned to `BASE` |
| `FRESH_200`, `FRESH_250`, `FRESH_360` | Encoded confirmation NPZ archives for the three separate sets |
| `REFERENCE` | The directory with the 102,000-game CNN runs and their out-of-fold predictions |
| `OUT` | A new directory for the updated logistic and CNN results |

If `BASE` and `LABELS` already exist, use those files directly. Preparation preserves the map order and verifies that the old outcomes can be recovered exactly from the original campaigns. The label archive supplements the cached starting-map inputs with updated outcomes. It also contains the supervision for the village-head study. For generation of new campaigns and the verified index format, start with the [collection guide](collection.md). Exact reproduction of these tables uses the original plans, games, and seeds.

```sh
"$PYTHON" -m polytopia_fairness.ml.plato_cnn prepare "$BASE" "$ORIGINAL" "$EXTENSION"
"$PYTHON" -m polytopia_fairness.ml.plato_village prepare "$BASE" "$LABELS" \
  "$ORIGINAL" "$EXTENSION" "$TOPUP"
```

Each external NPZ uses its own complete campaign, compact outcome index, and verification receipt. `plato_confirmation` prepares it without replaying every game. For example, with `FRESH_200_CAMPAIGN` and `FRESH_200` set to the verified input and destination paths, run the following command. Repeat for the other two campaign directories.

```sh
"$PYTHON" -m polytopia_fairness.ml.plato_confirmation "$FRESH_200_CAMPAIGN" "$FRESH_200"
```

### 3. Obtain the reference CNN fits

The updated driver expects `metrics.json`, `predictions.npz`, and `model.pt` under `REFERENCE/20261204/win-only/` and `REFERENCE/20261205/win-only/`. These are the outcome-only models from the 102,000-game village comparison. The driver checks the map identities, fold assignments, outcome counts, and run seed before using their predictions. The full-archive refits reuse their selected epochs and model settings.

Use the two win-only slots of the village Slurm array when reproducing just the updated blend. Run all six slots to reproduce the village-head study as well. The Slurm launcher defaults to five folds and an epoch limit of 20.

```sh
sbatch --array=0,3 experiments/plato-fairness/slurm/plato-village-slurm.sh \
  "$BASE" "$LABELS" "$REFERENCE"
```

### 4. Fit and evaluate the updated models

After the reference jobs finish, run the CPU tabular fit and the two GPU refits. The commands below can run in separate jobs on the appropriate nodes. The final summary should run after all three outputs exist. The external summary aligns the prepared datasets and rejects layout families that overlap with a training map or another external archive.

```sh
mkdir -p "$OUT"
"$PYTHON" -m polytopia_fairness.ml.plato_updated fit-tabular \
  "$BASE" "$LABELS" "$REFERENCE" "$OUT/tabular.json"
for seed in 20261204 20261205; do
  "$PYTHON" -m polytopia_fairness.ml.plato_updated refit-cnn \
    "$BASE" "$LABELS" "$REFERENCE" "$OUT/cnn-grid-$seed.pt" --model-seed "$seed"
done
"$PYTHON" -m polytopia_fairness.ml.plato_updated summarize \
  "$BASE" "$LABELS" "$REFERENCE" "$OUT" --tabular "$OUT/tabular.json" \
  --fresh "$FRESH_200" --fresh "$FRESH_250" --fresh "$FRESH_360"
```

`tabular.json` contains the matched and full-data logistic fits and each blend’s development selection. The CNN commands save two full-refit checkpoints. The summary writes `comparison.json`, the smaller standalone logistic coefficient files, and `blend-weights.json`. Confirm that the summary reports **4,000 maps and 120,000 games** for the full archive, **3,400 maps and 102,000 games** for the matched fit, and **810 maps and 9,720 games** for each external comparison. The two full-data CNN checkpoints also record the 4,000-map training receipt.

The committed reports contain aggregate results for review. Raw campaigns, per-layout predictions, and generated checkpoints are stored with the runs. The reports retain full-precision metrics, so tables rounded for the README may differ in their last digit.
