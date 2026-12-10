# Initial environment validation — November 29, 2026

This is the initial Hero environment receipt. Its test counts and next-step
notes describe that date. For the current Plato release, locked inference
and training extras, and recorded model evaluation, see the
[model guide](fairness-model.md) and [evaluation](evaluation.md).

Implementation commit: `ee5bad5` on `setup/reproducible-simulation`.
The normal smoke run recorded that exact commit and a clean project working tree.
The upstream submodule was clean at pinned commit
`03b8dd2680e2fbff716e1a14d9857e951b87f0ea`.

## Installed environment

- Ubuntu 24.04 under WSL2, CPU inference.
- Python 3.12.12, Rust 1.100.1, uv 0.13.10.
- JAX/jaxlib 0.11.2, NumPy 2.5.5.
- Rust engine built in release mode through Maturin.
- Hero checkpoint matched the configured SHA-256.
- Runtime/development dependencies are captured in `uv.lock`.

## Checks completed

- `polytopia-fairness doctor`: passed.
- Project `pytest -q`: **13 passed**. Includes a real-engine two-round test of
  exact snapshot import/export, fog setup, repeated-seed trace and final-state
  equality, fresh-policy-stream variation, and cap-as-draw handling. Other tests
  cover physical-seat winner mapping, observable identity, symmetry/seating
  grouping, and preserving failed attempts without inventing outcomes.
- Upstream `tests/test_real_rules.py`: **58 passed**.
- Ruff lint and formatting checks: passed.
- Git whitespace check: passed; upstream source was not modified.

## Normal-cap smoke run

Command, from the project directory in WSL:

```bash
uv run --locked polytopia-fairness smoke --out runs/smoke-001
```

Scope: one 14×14 Lakes board, Bardur mirror, hero sampled at temperature 1,
fog enabled, no search, 100-round cap, fixed saved native RNG state.

| Trial | Outcome | Completed rounds | Actions | Game-loop seconds |
|---|---|---:|---:|---:|
| Fresh policy streams, replicate 0 | Seat 2 elimination win | 43 | 1,669 | 18.41 |
| Fresh policy streams, replicate 1 | Seat 1 elimination win | 26 | 885 | 9.12 |
| Exact replay of replicate 0 | Seat 2 elimination win | 43 | 1,669 | 17.20 |

The two fresh games had different traces. The replay reproduced both the full
action-trace hash and final-state digest. Winner mapping matched the initial
capital tiles: seat 1 at tile 67, seat 2 at tile 131. All three saved trace
lengths and SHA-256 hashes matched their game records. No attempts failed.
The replay is excluded from the two primary outcome counts.

The full command took 132.09 seconds, including checkpoint loading, Git
preflight, JIT startup, and the extra replay. Upstream rule tests also ran during
part of this check. These timings are a functional smoke measurement, not a
steady-state throughput benchmark. Windows/WSL Git rescans were a substantial
startup cost; avoid repeatedly alternating Git implementations on this checkout
when measuring startup performance.

Raw local artifacts are in the Git-ignored `runs/smoke-001/` directory. They are
not uploaded or part of this commit. The manifest records full provenance and
the exact seeds. The two primary games on one board establish that the pipeline
runs; they cannot establish that the board is balanced or estimate dataset-wide
win/draw rates. Both games ended by elimination, so normal-cap frequency remains
unmeasured; draw handling was exercised at the short diagnostic cap in the
integration test.

## Next experiment

The proposed **20 maps × 4 games pilot has not been run**. Run it in a new
directory, inspect several traces and terminal categories, and then use its
measured cap rate, failures, and throughput to choose the larger data budget:

```bash
uv run --locked polytopia-fairness pilot --out runs/pilot-001
```

The current adapter runs sequentially. Native event randomness stays conditional
on each saved engine state; per-seat policy randomness changes independently.
Actual turn-order interventions and model training remain future work.
