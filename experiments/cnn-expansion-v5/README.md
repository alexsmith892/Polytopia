# Additional CNN comparison

This experiment tested Liam Baird's village-aware CNN from commit
`543164e6d4add13402bcca95478275d47c6ff5fd`. The comparison uses the same
layout splits, two training seeds, and external test maps as the published
CNN and blend. Each full refit used 4,000 layouts and 120,000 games. The
external panel contains 810 separate layouts and 9,720 games.

## Results

| Model | Seed 20261204 log loss ↓ | Seed 20261205 log loss ↓ |
| --- | ---: | ---: |
| CNN | 0.7355 | 0.7267 |
| Village-aware CNN | 0.7314 | 0.7275 |
| CNN + logistic blend | **0.7277** | **0.7194** |

The village-aware CNN improved on the original CNN on the internal holdout
for both seeds. Its ranking against the original CNN varied on the external
test. The blend led on external log loss and game accuracy in both full refits.
[All recorded metrics](comparison.json)

## Reproduce the comparison

From the repository root:

```sh
uv run --frozen --extra training --no-dev python experiments/cnn-expansion-v5/experiment.py reproduce
```

This uses the saved checkpoints on CPU to score the historical internal and
external layouts and checks the results against the recorded table. To allow
for CPU and CUDA rounding differences, the check allows 0.0001 in log loss
and one game's worth of accuracy. The fitted
checkpoints, scores, and training receipts are in
[`recorded-results.tar.gz`](recorded-results.tar.gz). The encoded inputs
and aligned labels are in [`prepared-inputs.tar.gz`](prepared-inputs.tar.gz).
Individual game traces are in the separate raw-game archive.

To refit the comparison on CPU, unpack just the inputs into a new stage:

```sh
uv sync --frozen --extra training
mkdir -p runs/cnn-expansion-refit/prepared
tar -xzf experiments/cnn-expansion-v5/prepared-inputs.tar.gz -C runs/cnn-expansion-refit/prepared
.venv/bin/python experiments/cnn-expansion-v5/experiment.py fit runs/cnn-expansion-refit 20261204 --device cpu
.venv/bin/python experiments/cnn-expansion-v5/experiment.py fit runs/cnn-expansion-refit 20261205 --device cpu
.venv/bin/python experiments/cnn-expansion-v5/experiment.py summarize runs/cnn-expansion-refit
```

The historical refits used CUDA. Expect variation across devices and runtime
versions when retraining. To use CUDA for a refit, use a CUDA-enabled PyTorch
environment and pass `--device cuda`. The experiment driver also includes the
original preparation step for rebuilding the input archives from frozen
campaign snapshots. The repository's [prepared comparison data](../map-screening/plato-training-and-evaluation.zip)
contains the earlier encoded inputs, 120k labels, and split receipts used as
alignment checks.
