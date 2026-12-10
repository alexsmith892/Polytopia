# Polytopia Map Finder

Find promising starting boards for two players on **14×14 Bardur Lakes** maps.
The tool estimates Player 1 win, Player 2 win, and draw probabilities before
either player moves. It can generate and shortlist fresh boards, playtest the
shortlist with Plato self-play, and open a saved board in local Studio.

## Try it on CPU

Install [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```sh
git clone https://github.com/alexsmith892/Polytopia.git
cd Polytopia
uv run --frozen --extra inference --no-dev polytopia-fairness score examples/bardur-lakes
```

The example prints about **46.3% Player 1 win, 44.6% Player 2 win, and 9.2% draw**.
The model gives Player 1 about 50.9% of decisive games. It uses the saved CNN
and logistic regression and combines their three probabilities. The checkpoint,
coefficients, blend weight, and checksums are in [models](models/manifest.json).

Open the [example board](examples/bardur-lakes/board.svg) and
[its receipt](examples/bardur-lakes/receipt.json). The 30 archived games on that
board provide an example of what an inconclusive playtest looks like. For
machine-readable predictions, add `--json`. For a new preview SVG, add
`--preview board.svg`. Ordinary scoring needs no installed game, model downloads,
training data, GPU, or simulator checkout.

## Find and play a board

Use native Ubuntu or WSL2 with Git, uv, a C/C++ compiler, and
[Rust through rustup](https://rustup.rs/). Run the following from the checkout:

```sh
git submodule update --init --recursive
JAX_PLATFORMS=cpu uv run --locked --extra inference --extra simulation \
  polytopia-fairness find --out runs/my-search --maps 32 --shortlist 2 --games 12
```

The first run builds the pinned Rust extension and JIT-compiles the policy.
The 12-game example exercises the workflow. Confirmation typically takes about
100 decisive games or more. Long games can make large CPU budgets slow. For an initial
screening run, omit `--games`. Use a new output directory for each invocation. Every
shortlisted map has a board preview, saved start, and receipt under
`runs/my-search/maps/`. The `search.json` file lists the exported paths and
results. A small seed range may contain zero eligible maps. `scores.json` shows
all evaluated boards, so you can inspect the predictions or try a larger
budget. Run `polytopia-fairness find --help` for the map seed, policy seed,
batch size, and draw limit options.

To play a saved board against Plato in the local simulator, run:

```sh
JAX_PLATFORMS=cpu uv run --locked --extra simulation \
  polytopia-fairness play examples/bardur-lakes
```

Open the printed address and resume the named game in the library. Substitute any
board directory listed in `search.json` to open a generated map. The Studio
server binds to loopback. For the optional React viewer, build it with
`bash scripts/build-viewer.sh` from Linux or `./scripts/build-viewer.ps1` from
PowerShell. The pinned simulator also includes a basic web interface.

## What a result means

- **Candidate** means the blend predicts a 45–55% split among decisive games
  and a draw probability within the selected limit (25% by default).
- **Confirmed** means fresh Plato games place the entire 95% interval for
  Player 1's decisive win probability within 40–60%, and the upper end of the
  draw-rate interval is within the draw limit.
- **Needs more games** means the saved evidence leaves either criterion
  uncertain. A board can also fall **outside the fairness rule**.

Both intervals use the Wilson method at the stated fixed game budget. The
reported endpoint is equal-policy play on frozen Bardur Lakes starts with
a 100-round cap. Results describe the pinned simulator and Plato policy.
Retail multiplayer import and generalization to human play remain unverified.

## Reproduce the results

| Model | External log loss ↓ | Game accuracy ↑ |
| --- | ---: | ---: |
| CNN | 0.7267 | 69.33% |
| Logistic regression | 0.7688 | 67.47% |
| Blend | **0.7194** | **70.06%** |

The selected fit used 120,000 games from 4,000 layouts. All three models were
evaluated on the same 9,720 games from 810 separate layouts.

```sh
uv run --frozen --extra inference --no-dev python experiments/map-screening/reproduce.py
```

The [prepared training and evaluation ZIP](experiments/map-screening/plato-training-and-evaluation.zip)
is included with the code. The command recomputes the table and the presentation
histogram counts. See [evaluation and data notes](docs/evaluation.md) for the
workflow, and [the experiment archive](experiments/plato-fairness/README.md) for
training, architecture and feature comparisons, and negative results.

Individual game records and starting-state archives are stored separately.
**Raw-game archive (Google Drive): `https://drive.google.com/file/d/17qDjfEE1oCSqIyxoawZzBve936sLuxaz/view?usp=sharing`**

## Credits

Alex Smith, Liam Baird, and Jacob Ezieme built the course project. The experiment
notes and Git history record the model, data collection, and evaluation work.

The game-playing policy and simulator come from Kevin Zhang's
[superhuman-polytopia-bot](https://github.com/kevinz917/superhuman-polytopia-bot)
under Apache-2.0. They are pinned in the Git submodule. The course team trained
the fairness models on games from that policy. The project code is MIT licensed.
This project is unaffiliated with Midjiwan.
