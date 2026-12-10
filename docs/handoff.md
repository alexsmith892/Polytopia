# Historical Hero dataset handoff

This page preserves the November 29 Hero handoff and its collection workflow.
The current release ships a **v3 grid CNN / village-chain logistic blend**
trained on **120,000 Plato games from 4,000 layouts**. Its models are already
in [`models/`](../models/manifest.json); no Hero database is needed to score
a board. Start with the [model guide](fairness-model.md) for current inference
and the [evaluation guide](evaluation.md) for the prepared Plato archive.

## What to share

Share the project code and **`data/datasets/fairness.sqlite3`**. That single
database is sufficient for all **556 verified games on 139 layout families**,
including initial layouts, restart states, outcomes, policy seeds, action traces,
and original replay-audit provenance. There is no need to share the entire
`data/` tree or `runs/` for training, reading, appending, or restoring these games.

Keep the original collection folders locally as optional archives. They contain
worker logs, benchmark/thermal measurements, failed trace files, incomplete
collections, and viewer caches. The earlier stopped 67-game CPU pilot and the
interrupted final 32-game shard are not part of the canonical 556-game dataset.
Someone specifically investigating or resuming that work needs the corresponding
original run directory.

`data/`, `runs/`, virtual environments, and build outputs are Git-ignored.
Pushing code does not transfer the database. Do not share `.venv`, GPU package
caches, `node_modules`, or Rust build caches; rebuild them on the recipient's machine.

## Receive the code and data

The local handoff package is `data/handoff/Polytopia-handoff-20261129.zip`.
It contains a Git bundle of the project history, the canonical database,
instructions, and checksums. The package is also ignored by Git and must be
transferred separately. Its bundled instructions name the exact code commit.
It is a snapshot; later data appends require a new database copy/package.

After extracting the package, use Ubuntu 24.04 / WSL2:

```bash
# Replace this with the directory where you extracted the package.
HANDOFF_DIR=/mnt/c/Users/YOUR_NAME/Downloads/Polytopia-handoff-20261129
# Keep the working checkout on the native Linux filesystem.
git clone -b main "$HANDOFF_DIR/polytopia.bundle" "$HOME/Polytopia"
cd "$HOME/Polytopia"
# Reconnect the project remote; cloning a bundle initially sets origin to that file.
git remote set-url origin https://github.com/alexsmith892/Polytopia.git
mkdir -p data/datasets
cp "$HANDOFF_DIR/fairness.sqlite3" data/datasets/fairness.sqlite3
bash scripts/bootstrap.sh
uv run --locked --extra simulation python -m polytopia_fairness.dataset check
uv run --locked --extra simulation python -m polytopia_fairness.dataset stats
```

The bundle contains this project's code/history, not the upstream submodule or
installed dependencies. Bootstrap needs network access to fetch the pinned
Kevin Zhang repository and locked packages. Install Git, `build-essential`, uv,
and Rust/rustup first, as described in the [README](../README.md). The pinned
hero checkpoint is tracked inside the upstream repository. Python 3.12.12 and
Rust 1.100.1 are pinned; the CPU environment is the default.

Alternatively, use a regular Git clone at the handoff code revision once that
revision has been pushed, initialize its submodule, and place the database at
the same relative path. A source-only ZIP without Git metadata is insufficient
for the current provenance checks and bootstrap. Use the bundle or a real clone.

The recipient should see 556 games, 139 maps/families, nine audited source runs,
one configuration, and outcomes 273 first-seat wins / 243 second-seat wins /
40 draws. `check` validates all 1,139 stored artifacts and their catalog/audit
bindings. The tracked [dataset snapshot](dataset-snapshot.json) records the
initial handoff database hash; it describes this snapshot, not future appends.

## Historical pipeline and CNN experiments

Implemented: locked CPU/CUDA setup, frozen map export and self-play, bounded
fresh GPU workers with recovery, hour/disk-bounded campaigns, action replay audit,
GUI replay export, and the appendable combined SQLite dataset. The dataset can
train the [logistic baseline](../experiments/logistic-baseline/) and the
[fairness CNN](fairness-model.md#train-on-existing-matches). See the
[original project spec](project-spec.md) for the research plan.

The optional v5 CNN input schema (`--multinomial-features`) has 49 board planes
and 68 features per seat, including the opening estimates and 31 multinomial
baseline metrics. See the [v5 training command](fairness-model.md#train-on-existing-matches)
and [feature definitions](../src/polytopia_fairness/ml/engineered-features.md#multinomial-features-in-v5).
The standalone trainer still defaults to v2; saved checkpoints identify their
own schema and architecture. The released scorer uses v3 with 47 planes and
28 features per seat. The [v5 full-data comparison](../experiments/cnn-expansion-v5/README.md)
had mixed external results against the grid CNN; the released blend led at
both seeds. The model guide also preserves the historical Hero v3/v4 measurements.

Four games per map provide noisy empirical probabilities. Preserve the
individual outcomes and group evaluation splits by `layout_family_id` to keep
held-out map families independent.
The frozen target is `P(first-seat win) - P(second-seat win)`, with draw
probability reported separately. Inputs come from the complete initial layout
and ordered capitals. IDs, RNG, generator/policy seeds, and outcomes are never
predictor features. Native event RNG remains conditional on the saved state;
an actual first-mover/location intervention is not implemented.

## Collect and append more games

Use a new output directory and a fresh map seed range. The previous campaign
reserved 40000 through 40071, including its interrupted shard; start the next
fresh range at **40072 or higher**. Keep the endpoint config fixed unless the
experiment explicitly calls for another configuration. Do not pool configurations
when defining training labels.

For the GPU environment, run `bash scripts/bootstrap-gpu.sh`. It creates a
separate native Linux cache environment. On the tested laptop, CUDA inference
was much faster than CPU; healthy collection was roughly 750–850 games/hour,
with variation from game lengths and startup. Fresh worker processes avoid the
observed long-lived CUDA stall. CPU-only use remains supported.

```bash
JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
JAX_COMPILATION_CACHE_DIR="$HOME/.cache/polytopia-fairness/jax" \
  "$HOME/.cache/polytopia-fairness/venv-gpu/bin/python" \
  -m polytopia_fairness.campaign \
  --out data/selfplay/9ab89f5a/next-collection \
  --seconds 3600 --min-free-gib 10 --start-map-seed 40072

uv run --locked --extra simulation python -m polytopia_fairness.dataset append \
  data/selfplay/9ab89f5a/next-collection
uv run --locked --extra simulation python -m polytopia_fairness.dataset check
```

The campaign audits completed shards after generation stops; Ctrl+C once stops
collection and starts finalization. Check the latest campaign's `next_map_seed`
before another collection. Failed/partial games are missing attempts, not labels.
Duplicate imports do not add games; conflicting results abort the append.
See [collection details](data-collection.md) and [dataset access/replay](dataset.md).

## Development checks

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
JAX_PLATFORMS=cpu uv run --locked pytest -q
```

Engine integration tests load the real checkpoint and can take several minutes,
especially from a Windows-mounted checkout. Use a feature branch, leave the
pinned upstream source untouched, commit adapter/tests/docs together, and keep
all generated data ignored. Rebuild the optional viewer using the README's
Node.js instructions, then export a run from the database for GUI playback.
If a Git source scan stalls under `/mnt/c`, use a fresh clone under the Linux
home directory. A final regression run on the Windows mount stalled in a WSL
`p9_client_rpc` metadata request; the portable checkout avoids that mount for
source checks and build output.
