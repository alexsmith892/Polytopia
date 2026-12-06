# Plato map-fairness experiments

This experiment estimates the probabilities of a Seat 1 win, Seat 2 win, and draw from a starting Polytopia map. The playing policy is Kevin Zhang’s original Plato checkpoint on both seats. The intended use is to screen tournament maps for seat advantage under this policy. Seat 1’s expected score is its win probability plus half its draw probability.

The experiment code lives in [`overlay/`](overlay/). It uses the repository’s pinned simulator, map features, and campaign format. The experiment runner loads the overlay first, so the ordinary repository commands keep using the repository package. Numeric reports below retain the detailed metrics, per-seed comparisons, and paired intervals in [`results/`](results/).

## Data and evaluation

All campaigns use 14×14 Bardur-versus-Bardur Lakes starts, sampled Plato actions at temperature 1, fog, the pinned engine, and a 100-round cap. A game reaching the cap counts as a draw. Both players use the same checkpoint with separate policy seeds. Simulations for a layout reuse its frozen start and event randomness.

| Dataset | Layout families | Games | Use |
|---|---:|---:|---|
| Original archive | 4,000 | 75,000 | Early model development and internal test |
| Original development split | 3,400 | 63,780 | Fit and five-fold model selection |
| Original internal test | 600 | 11,220 | Held-out model comparison |
| Expanded archive | 4,000 | 120,000 | Same families with 30 games each |
| Expanded development split | 3,400 | 102,000 | Matched model comparison and blend tuning |
| Expanded internal test | 600 | 18,000 | Original holdout families with more repeats |
| External batches | 200 + 250 + 360 | 9,720 | Separate, mutually disjoint layouts at 12 games each |

Splits are by layout family. All rotations, reflections, and repeated games for a family stay together. Logistic regression and the CNN train on aggregated win, loss, and draw counts and weight maps equally. The primary measurement is mean per-map log loss. Lower values indicate better probability estimates. The JSON reports also include Brier scores, accuracy, and errors in expected seat score. Paired 95% bootstrap intervals resample whole layouts.

The 75,000-game and 120,000-game internal test counts differ, even though the layouts are the same. Use the equal-split comparisons within a table to assess a model change. The 810 external maps were held out from every fit in the expanded run and had already been used for earlier experiments. They are external validation for the refit, with the broader research history as context.

## Original CNN and logistic baselines

The original grid CNN takes 47 turn-zero board planes, two vectors of player features, and the first-mover flag. It uses four convolutional layers, a 4×4 grid pooling layer, outcome probabilities factored into a draw probability and a conditional win probability, and seat-symmetric predictions. The comparison augments training with the eight square symmetries and averages those views at inference.

| Original 600-map comparison | Log loss |
|---|---:|
| Original logistic features | 0.8042 |
| Grid CNN | **0.7261** |
| Grid CNN plus round-5 income prediction | 0.7307 |
| Grid CNN plus round-7 income prediction | 0.7263 |
| Travel-time pooling | 0.7294 |
| Capital pooling | 0.7352 |

Round income is recurring stars per turn after both seats finish the specified round. It was used as auxiliary supervision from replays. Grid pooling performed best in the pooling comparison, and the income heads gave no consistent gain. The baseline grid CNN reached 67.75% game-weighted accuracy on this holdout. [Original comparisons](results/75k-baselines.json) · [Pooling](results/75k-pooling.json)

## Richer logistic regression and the first blend

The richer multinomial logistic model adds turn-zero estimates of time to villages and ruins, reachability, opportunities to upgrade villages and expand income, first-mover interactions, and differences and totals across the two starts. This lowered original-holdout log loss from **0.8042 to 0.7732**. Five-fold development predictions also supported a simple probability blend of the grid CNN and the richer logistic model. The fitted CNN weights were 86% and 81% in the two earlier runs.

| Evaluation set | First seed, CNN → blend | Second seed, CNN → blend |
|---|---:|---:|
| Original 600-map holdout | 0.7263 → **0.7230** | 0.7348 → **0.7202** |
| 200 separately generated maps | 0.7478 → **0.7406** | 0.7634 → **0.7376** |

On the 200-map test, the paired log-loss gains were 0.0013–0.0137 and 0.0081–0.0477 across the two seeds. A second blend weight for the draw component yielded similar results. Temperature scaling helped one seed. The plain blend gives the clearest probability result from this stage. [First-seed fit](results/75k-classifiers-seed-1.json) · [Second-seed fit](results/75k-classifiers-seed-2.json) · [First confirmation](results/75k-confirmation-seed-1.json) · [Second confirmation](results/75k-confirmation-seed-2.json)

## Feature and architecture ablations

- **Village chains.** Six features describe onward villages accessible from promising starting villages, the best village for continued expansion, and the time to reach two villages. Each quantity contributes a seat difference and a total. Adding them to the ridge-regularized multinomial model improved fresh 250-map log loss from **0.7774 to 0.7665**. The paired improvement interval was **0.0018 to 0.0205**. On the original holdout the same change went from 0.7716 to 0.7689, with uncertainty spanning zero. Adding route safety, race pressure, and technology unlock features together with chains gave 0.7667 on the fresh set. Replacing the richer logistic input in the existing blend with its chain-augmented counterpart improved point estimates by 0.0010–0.0014 on fresh layouts, with both paired intervals spanning zero. [Feature additions](results/75k-feature-additions.json) · [Chain blend, first seed](results/75k-village-chain-blend-seed-1.json) · [Chain blend, second seed](results/75k-village-chain-blend-seed-2.json)
- **CNN and MLP alternatives.** A single linear outcome layer replaced the CNN’s prediction MLP. On 250 fresh maps it went from 0.7406 to 0.7385 and from 0.7614 to 0.7483, with both paired intervals spanning zero. The deeper and residual CNNs were sensitive to the seed and comparison set. The tabular MLPs provided another baseline, with gains that varied across holdouts. [First-seed ablations](results/75k-ablation-seed-1.json) · [Second-seed ablations](results/75k-ablation-seed-2.json)
- **End-to-end CNN correction.** The frozen logistic regression supplies three starting logits. A trainable CNN produces corrections to them. On 360 external layouts the probability blend and the correction scored 0.7247 and 0.7255 on the first seed. On the second they scored 0.7041 and 0.7239, a paired difference of 0.0011–0.0387 in favor of the blend. [First correction](results/75k-residual-hybrid-seed-1.json) · [Second correction](results/75k-residual-hybrid-seed-2.json)

## KataGo-inspired village supervision

KataGo’s ownership head provides a spatial prediction task alongside game outcome prediction. To adapt that idea, we recorded the seat that first captured each initially neutral village from the accepted action traces. The replay audit used eight games per layout on 1,000 layouts and measured the outcome score on the other 22 games per layout. The capture-gap correlation with that score was **0.48** through round 7, **0.63** through round 10, and **0.72** through round 15. By round 15, 93% of eventual first captures had occurred. The full-game correlation was 0.73. [KataGo paper](https://arxiv.org/abs/1902.10565)

The round-7 head predicts first capture by either seat, or unclaimed through round 7. The timed round-15 head distinguishes each seat’s first capture in rounds 1–7 from one in rounds 8–15 and includes an unclaimed class. Both use a 0.2 auxiliary loss weight, with masks over starting villages and target rotation aligned to board rotation. The outcome head still sees only turn-zero inputs.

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

## Reproduce

From the repository root, install the project’s pinned engine and add NumPy, SciPy, PyTorch, and Matplotlib to the experiment environment. Enable the overlay in the shell that will run the jobs. The Slurm launchers in [`slurm/`](slurm/) inherit that environment. Supply a CUDA-capable PyTorch environment for GPU fits.

```sh
export PYTHONPATH="$PWD/experiments/plato-fairness/overlay:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
```

`BASE` is the encoded 75,000-game archive and `LABELS` contains the verified outcome counts and capture labels from the expanded campaigns. Build them from the recorded campaigns with the following commands. The top-up campaign uses the same frozen starts and different policy seeds.

```sh
python -m polytopia_fairness.ml.plato_cnn prepare "$BASE" "$ORIGINAL" "$EXTENSION"
python -m polytopia_fairness.ml.plato_village prepare "$BASE" "$LABELS" \
  "$ORIGINAL" "$EXTENSION" "$TOPUP"
sbatch experiments/plato-fairness/slurm/plato-village-slurm.sh "$BASE" "$LABELS" "$REFERENCE"
```

After the reference fits finish, `REFERENCE` contains the checkpoints and fold predictions at `<seed>/win-only`. Run the CPU tabular fit and the two GPU refits. The summary expects the three separately prepared confirmation archives and the completed model files. The CPU and GPU steps may run concurrently.

```sh
mkdir -p "$OUT"
python -m polytopia_fairness.ml.plato_updated fit-tabular \
  "$BASE" "$LABELS" "$REFERENCE" "$OUT/tabular.json"
for seed in 20261204 20261205; do
  python -m polytopia_fairness.ml.plato_updated refit-cnn \
    "$BASE" "$LABELS" "$REFERENCE" "$OUT/cnn-grid-$seed.pt" --model-seed "$seed"
done
python -m polytopia_fairness.ml.plato_updated summarize \
  "$BASE" "$LABELS" "$REFERENCE" "$OUT" --tabular "$OUT/tabular.json" \
  --fresh "$FRESH_200" --fresh "$FRESH_250" --fresh "$FRESH_360"
```

The last command writes `comparison.json`, the full-data logistic coefficients and feature order, and `blend-weights.json`. For prediction, use the captured feature order and the stored logistic normalization. Combine the CNN and logistic probabilities with the selected seed’s single blend weight. The committed reports contain aggregate scores. The raw campaigns, per-layout predictions, and generated checkpoints live in the experiment run storage.
