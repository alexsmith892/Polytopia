# Hero and Plato fairness comparison

Run from the repository root after choosing the historical overlay as documented in the [experiment README](README.md).

## Fresh Plato-only generation

Use this path to generate new Plato-versus-Plato games without a source database
or a training stage. Prepare the pinned environment using the CS Slurm checkout
instructions below. From that checkout, freeze the fresh Lakes maps once:

```bash
.venv/bin/python -m polytopia_fairness.cli plato-prepare \
  --run runs/plato-fresh --maps 1000 --replicates 30 --shards 128
sbatch --array=0 --constraint=rtx_4000_ada experiments/plato-fairness/slurm/plato-slurm.sh \
  runs/plato-fresh --max-maps 1
```

After the canary completes and its games pass verification, submit the full
array. The first task reuses the completed canary map.

```bash
sbatch --array=0-127%8 --constraint=rtx_4000_ada experiments/plato-fairness/slurm/plato-slurm.sh runs/plato-fresh
.venv/bin/python -m polytopia_fairness.cli plato-status --run runs/plato-fresh
```

Resubmit incomplete shard indices from the status output to finish interrupted
work. Once all games exist, verify snapshots and game records and write a
compact outcome index alongside the full traces.

```bash
.venv/bin/python -m polytopia_fairness.cli plato-status --run runs/plato-fresh \
  --verify --index runs/plato-fresh/games.jsonl
```

## Matched Hero and Plato generation

The historical Hero export contains 1,556 games on 389 Lakes maps. The comparison
runs the original Plato checkpoint on both seats for each recorded Hero game.
It uses the same saved engine state, policy seeds, rules and 100-round cap.
The database remains the source of Hero outcomes and starting positions.

## Prepare the CS Slurm checkout

From a clean Linux checkout of this branch with the pinned submodule, install
the environment once before submitting compute jobs. Use `module avail` on
the portal if you need the department's compiler or Python. The CUDA extra
below supplies the CUDA 12 userspace packages for the project's pinned JAX.

```bash
git submodule update --init --recursive
uv sync --locked --extra training --extra cuda
export PYTHONPATH="$PWD/experiments/plato-fairness/overlay:$PWD/src"
.venv/bin/python -m polytopia_fairness.cli paired-plan --db data/fairness.sqlite3
```

Place the historical SQLite export from the raw-game archive at
`data/fairness.sqlite3` on shared storage visible to the compute nodes. See the
[raw-game archive entry](../../README.md#reproduce-the-results). Keep the same
export for collection and training.
The plan records its game count, map count and a fingerprint of the matched jobs.

## Collect Plato self-play

These are submission examples for when the experiment is ready to run.
The first command requests one RTX 4000 Ada and fills part of shard 0. It
replays the first completed game through the engine and prints games per minute
for the invocation. The second command requests one GPU per task and lets
up to eight tasks run at once. The shard count stays fixed across invocations
so each task sees the same games on retry.

```bash
sbatch --array=0 --constraint=rtx_4000_ada experiments/plato-fairness/slurm/paired-slurm.sh \
  data/fairness.sqlite3 runs/plato-paired 32 --batch-size 32 --limit 32

# After verifying the first shard and sizing wall time
sbatch --array=0-31%8 --constraint=rtx_4000_ada experiments/plato-fairness/slurm/paired-slurm.sh \
  data/fairness.sqlite3 runs/plato-paired 32 --batch-size 32
```

Use `--time` on the `sbatch` command line to override the one-hour request if
the measured throughput calls for it. Re-submit any missing shard indices with
the same arguments, omitting `--limit`. Workers skip and validate completed
records, and publish each finished game atomically. Each record contains the
Hero match identity, Plato outcome, action trace, final-state digest, and
checkpoint and runtime provenance. The collector requires CUDA when launched
by Slurm. Use a distinct output directory for a local CPU diagnostic.

## Fit both predictors

Run the following after all expected Plato games exist. PyTorch and Matplotlib
are included in the locked training extra. Use a compute node for training on
the cluster. For CPU-only comparison use `uv sync --frozen --extra training`.

```bash
.venv/bin/python -m polytopia_fairness.cli paired-compare \
  --db data/fairness.sqlite3 --run runs/plato-paired --out runs/hero-plato-comparison
```

Each CNN uses the same v3 input features, architecture, layout-family split,
and training seed. Each selects its epoch from the same grouped validation
folds using its own policy's outcomes. Both then predict the same held-out
maps. `comparison.json` reports map-weighted log loss and Brier score for each
predictor against both Hero and Plato outcomes. A negative Plato-minus-Hero
log-loss difference favors the Plato-trained CNN. The 95% paired bootstrap
interval resamples held-out layout families and reflects variation across those
families with the fitted predictors fixed.

The comparison tests whether the signal transfers between these two policies.
This export has four games per map, so small differences can be hard to
resolve. Fresh games on additional held-out maps under both policies are a
stronger follow-up before changing the production training dataset.
