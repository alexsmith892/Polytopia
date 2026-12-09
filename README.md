# Polytopia starting-map fairness

Course project: predict first-seat win, second-seat win, and draw probabilities
from a complete initial map under a frozen engine and playing policy. The signed
imbalance is `P(first wins) - P(second wins)`. These are bot-conditional outcomes,
not claims about human or optimal-play fairness.

The simulation, replay, and appendable dataset pipeline has produced a handoff
snapshot of 556 verified games on 139 maps. Use the [handoff guide](docs/handoff.md)
to obtain the SQLite database and set up the environment. The database serves as
input for the [logistic baseline](#logistic-fairness-baseline) and the
[CNN training command](docs/fairness-model.md#train-on-existing-matches).
See [initial validation results](docs/setup-validation.md) for the checks and
real self-play smoke run completed on the development machine.

## Environment: Ubuntu 24.04 / WSL2

Prerequisites: Git, a C/C++ compiler (`build-essential` on Ubuntu),
[uv](https://docs.astral.sh/uv/getting-started/installation/), and
[Rust through rustup](https://rustup.rs/). Python 3.12.12 is managed by uv;
the repository pins Rust in `rust-toolchain.toml`. All commands below run in a
Linux shell from this repository. No cloud credentials or game installation
are required. The initial setup uses CPU inference.

```bash
git clone --recurse-submodules https://github.com/alexsmith892/Polytopia.git
cd Polytopia
# Check out the desired project branch before bootstrapping.
bash scripts/bootstrap.sh
```

For the existing Windows checkout, open Ubuntu 24.04 and run:

```bash
cd '/mnt/c/repos/polytopia research/prob_ml/Polytopia'
bash scripts/bootstrap.sh
```

Or, from PowerShell in this repository:

```powershell
wsl -d Ubuntu-24.04 -- bash scripts/bootstrap.sh
```

The bootstrap initializes the pinned submodule and runs `uv sync --locked`.
This installs both Python packages and compiles the Rust extension in release
mode through Maturin. Rust intermediates live in the Linux cache rather than
the Windows filesystem. `.venv` belongs to Linux: do not use it from Windows
Python. Re-run bootstrap after a fresh clone or a dependency change.

## Verify and run

```bash
uv run --locked polytopia-fairness doctor
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .

# One board, two independently sampled games, then a same-seed replay.
uv run --locked polytopia-fairness smoke --out runs/smoke-001

# Proposed pilot: 20 boards, 4 sampled games on each.
uv run --locked polytopia-fairness pilot --out runs/pilot-001

# Short infrastructure diagnostic, explicitly a different endpoint.
uv run --locked polytopia-fairness smoke --round-cap 2 --out runs/short-smoke-001
```

Each simulation command requires a new output directory; old runs are never overwritten.
`--seed` controls reproducible independent per-seat policy streams.
`--start-map-seed`, `--maps`, and `--replicates` control the generation budget.
The smoke command checks exact action-trace and terminal-state reproduction,
then checks that fresh policy streams differ. Replay games are excluded from
the primary outcome counts. Inspect several traces and the cap rate before
collecting a large dataset.

## Watch a recorded game

The browser viewer reuses Kevin Zhang's React/PixiJS Replay Studio, with its
placeholder game graphics. Build the optional frontend once using your Windows
Node.js installation (tested with Node 24.14.1), from PowerShell in this repository:

```powershell
./scripts/build-viewer.ps1
```

Alternatively, with Node installed inside Linux, run `bash scripts/build-viewer.sh`.
Both scripts install the exact frontend dependencies from the upstream npm lock
and build ignored files under the submodule; upstream source is not modified.
Do not share `node_modules` between Windows and Linux installations.

Then, from the project directory in WSL:

```bash
uv run --locked polytopia-fairness replay runs/smoke-001 --game 1
```

The command selects the first completed, non-replay game in `games.jsonl`,
reloads its saved initial engine state, and applies every recorded action. It
checks the initial-state and trace hashes, map identity, code/rules configuration,
action order, acting seats, rounds, move legality, final-state digest, and outcome.
Only a successful reconstruction is published. It never evaluates the bot or
resamples policy choices, and the source run files are not changed.

Replay Studio opens at **http://127.0.0.1:8765**. Space plays/pauses; left/right
arrows step; the replay dock controls speed, timeline, and perspective. Player 1,
Player 2, and full-board views include the actual final position. Full-board
rendering uses a separate scratch engine and never changes the replay state.
Keep the terminal open; Ctrl+C stops the viewer. It binds to localhost only.
The upstream interface also offers live games; those are separate Studio
sessions, not new experiment records.

`--game 2` selects the next successfully completed game; failed attempts and
smoke-test reproducibility replays do not receive game numbers. Useful options:

```bash
# Produce a verified file without starting a web server.
uv run --locked polytopia-fairness replay runs/smoke-001 --game 2 --export-only

# Use another port, and print the URL without opening the browser automatically.
uv run --locked polytopia-fairness replay runs/smoke-001 --port 8766 --no-browser
```

Exports live in `runs/studio/replays/*.json.gz`, with verification receipts next
to them. Choose another `--storage` directory to keep a separate replay library.
Reopening an unchanged, verified export reuses the cached file. The library can
show all exported games through Menu → Replay library. If the browser restores a
previously viewed game, select the desired title from that library. Original run artifacts
are required to verify/open through this command; the exported gzip file can
also be imported independently through Studio's replay library. Reconstruction
may take a while on long games and logs progress every 100 actions. Large
replays stream to disk during export, but Studio loads their frames into memory.

## Frozen pilot scope

See [configs/pilot.toml](configs/pilot.toml): 14×14 Lakes, two Bardur seats, hero
versus hero, fog of war, temperature 1, no search, resignation disabled, peace
actions allowed, and a cap of 100 completed rounds. Native elimination is a win;
an unresolved game at the round cap is a draw regardless of score. Unexpected
terminal categories, illegal moves, or safety limits are failures, never losses.
An action limit of 100,000 and a wall-clock safety limit of 900 seconds per
attempt also stop failed jobs without turning them into game outcomes.
The original `pilot` adapter runs games sequentially. The optional batched
collector described below uses the same rules, saved states, and policy seeds.

Native event randomness is **conditional on the saved engine state**. Only
policy streams are resampled across replicates. Generator seeds, internal RNG,
filenames, versions, and outcomes must never become model inputs. No intervention
that swaps the actual first mover is implemented. Relabeling identical bots is
not evidence of a location/turn-order decomposition.

## Saved artifacts

Each run contains:

- `manifest.json`: configuration/hash, code/checkpoint/rules/dependency provenance,
  status, active job during execution, and final summary.
- `games.jsonl`: one row per attempt, with stable run and map IDs, policy seeds,
  physical winning seat/capital, terminal flags/reason, rounds, scores, trace
  hash, and timing. A failed attempt is retained and retried once with the same
  job ID and seeds. If both attempts fail, the command exits with a failed
  manifest. Interrupted work stays explicitly incomplete.
- `maps/<ordered-map-id>/initial-state.npz`: lossless engine restart state,
  including RNG. **Not a model-input file.**
- `maps/<ordered-map-id>/observable.npz`: allowlisted pre-action organizer-visible
  tile, city, unit, player, turn, and fog fields. No engine seeds or internal IDs.
- `maps/<ordered-map-id>/layout.npz` and `metadata.json`: generator layout, ordered
  spawns, seeds, artifact hashes, and a layout-family ID invariant to the eight
  square symmetries and either seating. This grouping assumes standard generated
  Bardur starts; it does not cover arbitrary edited starting economies/units.
- `traces/*.jsonl`: acting seat, round, and encoded action at each decision.

`runs/`, `results/`, `data/`, build outputs, and environments are ignored by Git. Save raw
artifacts in a shared dataset store separately; commit small reviewed summaries
to `docs/` when useful. Never split individual games from the same layout family
across training/validation/test sets.

## Batched generation and optional NVIDIA GPU

The CPU environment remains the default. To install the separately locked CUDA
12 extra in WSL, with a compatible NVIDIA driver already installed
(see [JAX's driver requirements](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu)):

```bash
bash scripts/bootstrap-gpu.sh
```

This places the GPU environment under
`~/.cache/polytopia-fairness/venv-gpu` on the native Linux filesystem, avoiding
slow CUDA library reads from the Windows mount. It leaves `.venv` in place.
Set `UV_PROJECT_ENVIRONMENT` to choose another location; `.venv-gpu/` is also
ignored. Large NVIDIA libraries are a one-time environment cost, separate from
the much smaller game files.

```bash
# Prepare once, then use fresh GPU workers with external stall/deadline supervision.
JAX_PLATFORMS=cpu \
  ~/.cache/polytopia-fairness/venv-gpu/bin/python -m polytopia_fairness.collect \
  --out runs/collection-300 --maps 75 --replicates 4 --batch-size 32 \
  --start-map-seed 30000 --prepare-only
JAX_PLATFORMS=cpu \
  ~/.cache/polytopia-fairness/venv-gpu/bin/python -m polytopia_fairness.recover \
  runs/collection-300 --backend cuda --batch-size 32

# Use the same collector on CPU if preferred.
JAX_PLATFORMS=cpu uv run --locked python -m polytopia_fairness.collect \
  --out runs/cpu-collection --maps 75 --replicates 4 --batch-size 8

# Replay every saved action and verify all initial/final state hashes and labels.
JAX_PLATFORMS=cpu uv run --locked python -m polytopia_fairness.verify \
  runs/collection-300 --expected-games 300
```

Each cohort has independent per-game, per-seat policy keys. A finished lane
freezes until its cohort completes; padded lanes in the last cohort are never
saved as games. Failed cohorts are retained as missing attempts and retried
once with the same states/seeds. Completed cohorts are flushed to the journal.
An interrupted run remains explicitly incomplete. `recover` validates all saved
maps and committed trace checksums, retains uncommitted traces as failed attempts,
and retries only missing jobs. It never overwrites completed games. For a process
that was externally terminated with a still-running manifest, also supply
`--stopped-pid PID`; the command refuses while that process is alive.

The supervisor validates source/checkpoint/rules once, then gives each fresh
worker that validated provenance and checks its source/checkpoint hashes again.
CUDA selection is explicit. Each worker has an external 300-second deadline and
a 120-second progress deadline, including time spent blocked inside CUDA. After
two failed fresh GPU workers, that cohort gets one serial CPU fallback with a
longer deadline; the actual backend and attempts are recorded. A GPU-to-host
transfer stall occurred in the original long-lived process on this laptop, so
the supervised path is recommended for unattended collection.
Game `seconds` in a batched run measures elapsed cohort time until that lane
finishes, so summing those values does **not** measure total generation time.
Use the manifest's cohort and total timings instead.

The collector preserves the checkpoint's float32/HIGHEST precision defaults,
temperature 1, and frozen rules. Floating-point rounding can differ between
CPU and GPU; bitwise policy-trajectory equality across hardware is not promised.
The recorded actions reproduce the exact saved final engine state independently
of the inference device. All normal replay-viewer commands accept batched runs.

For synchronized policy benchmarks at fixed recorded positions, use
`scripts/benchmark-devices.py`. It includes host input/action transfers and
excludes JIT compilation from steady timing. Its action rates are not full-game
rates; use actual collection wall time to estimate games/hour.

See the [GPU measurements and verified 300-game collection](docs/gpu-generation.md)
for observed throughput, recovery behavior, storage, and results. The local
`runs/collection-300/completed-games.jsonl` index contains only the 300 successful
games; its original journal also retains failed attempts. All raw artifacts
remain ignored by Git.

## Combined game dataset

The canonical local dataset is `data/datasets/fairness.sqlite3`: a single,
Git-ignored SQLite file containing the 556 verified games from the first two
collections, their shared maps, compressed traces, and audit provenance.

```bash
uv run --locked python -m polytopia_fairness.dataset stats
uv run --locked python -m polytopia_fairness.dataset append runs/new-collection
```

See [dataset usage, append, training access, and replay](docs/dataset.md) and
[time- and space-bounded collection](docs/data-collection.md). Import is safe
to repeat; conflicting results are rejected and failed attempts are excluded.

## Logistic fairness baseline

Fit the regularized three-outcome baseline from the combined dataset, then score
any saved `layout.npz` without launching the simulator:

```bash
uv run --locked python -m polytopia_fairness.model train \
  --out data/models/logistic-v2.json
uv run --locked python -m polytopia_fairness.model score \
  runs/example/maps/MAP_ID/layout.npz --model data/models/logistic-v2.json
uv run --locked python -m polytopia_fairness.model audit-run \
  runs/fresh-audit --model data/models/logistic-v2.json \
  --out data/models/logistic-v2-audit.json
```

Deterministic five-fold cross-validation keeps each `layout_family_id` wholly
inside one fold and selects the L2 penalty by out-of-fold log loss. The artifact
records fold assignments, standardization, coefficients, constant-prior
comparison, log loss, Brier score, and a paired family bootstrap. Features
include local resource population potential, exponentially distance-weighted
village and ruin access, resource-specific proximity, nearby terrain, connected
starting land, capital separation, weighted early-expansion paths and territory,
and opponent-proximity interactions. Seat-specific quantities enter as
first-minus-second differences plus totals. Use `audit-run` only on a fresh,
replay-verified run that was not used to select or fit the model.

## V5 fairness CNN

The latest CNN feature schema, `bardur-observable-v5`, combines 49 board planes
with 68 features per seat. It keeps the v4 opening estimates and adds 31 scalars
per seat from the multinomial logistic baseline. Train it on the combined dataset:

```bash
uv run --locked --with torch --with matplotlib polytopia-fairness train \
  --db data/datasets/fairness.sqlite3 --multinomial-features \
  --augment --average-orientations --conv-channels 16 32 64 64 \
  --factorized-outcomes --seat-symmetry --village-pooling \
  --out results/cnn-hybrid-v5
```

This example uses five layout-family validation folds, refits at the selected
epoch, and evaluates on a separate test holdout. Add `--device cuda` with a
CUDA-enabled PyTorch installation. The v5 schema and architecture options are
explicit flags; omitting them still uses the v2 schema and default architecture.
See the [CNN guide](docs/fairness-model.md) for input shapes, checkpoint loading,
and historical v3/v4 results, and the
[v5 feature definitions](src/polytopia_fairness/ml/engineered-features.md#multinomial-features-in-v5)
for feature order and scaling.

## Development and attribution

Use feature branches, focused commits, and reviewed changes to dependency locks
or the upstream submodule pointer. Run the checks above before committing.
Do not edit upstream code inside `vendor/polytopia-bot` for routine project work;
keep our adapters under `src/polytopia_fairness`. Preserve upstream notices when
redistributing. The upstream policy and engine are reused, not project-trained.

The simulator/policy comes from Kevin Zhang's
[superhuman-polytopia-bot](https://github.com/kevinz917/superhuman-polytopia-bot),
Apache-2.0, pinned by Git submodule to
`03b8dd2680e2fbff716e1a14d9857e951b87f0ea`. Its engine derives from Polyfish;
see the submodule's `LICENSE` and `THIRD_PARTY_NOTICES.md`. The project root's MIT
license covers our own code and does not relicense those dependencies. This is
an unofficial research project, unaffiliated with Midjiwan.
