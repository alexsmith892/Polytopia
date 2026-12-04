# Polytopia starting-map fairness

Course project: predict first-seat win, second-seat win, and draw probabilities
from a complete initial map under a frozen engine and playing policy. The signed
imbalance is `P(first wins) - P(second wins)`. These are bot-conditional outcomes,
not claims about human or optimal-play fairness.

The [CNN training command](docs/fairness-model.md#train-on-existing-matches)
fits the model from the handoff SQLite database.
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

For matched Plato and Hero data generation on UVA CS Slurm and a cross-policy
comparison of the fairness CNNs, see [Hero and Plato fairness comparison](docs/paired-fairness.md).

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
The currently implemented adapter runs games sequentially; measure throughput
before selecting a larger simulation budget.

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
