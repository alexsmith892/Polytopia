# GPU generation measurements

These are historical **Hero policy generation** measurements, not fairness
model training or inference benchmarks. The current Plato model and its CPU
scoring workflow are documented in the [model guide](fairness-model.md).

Measured on 2026-11-29 in Ubuntu 24.04 / WSL2 with an RTX 4080 Laptop GPU
(12,282 MiB), NVIDIA WSL driver 615.71.08 / Windows driver 616.92,
Python 3.12.12, and JAX/jaxlib 0.11.2. CUDA 12 dependencies are locked by the
project's optional `cuda` extra. The original CPU environment remains separate.
See the [generation commands](data-collection.md).

## Policy timing

These are **sampled policy actions per second, not completed games per second**.
Each case uses the same recorded opening, middle, and late position from a
completed game. Calls include host inputs, feature encoding, masking, per-seat
RNG advancement, and returning actions to host. Each call is synchronized.
Ten warm-up calls precede five timed repetitions; CPU uses 30 calls per
repetition and GPU uses 50. JIT compilation is measured separately and excluded.
The frozen hero uses its normal float32/HIGHEST precision, temperature 1,
fog observations, and no search. No reduced-precision optimization was enabled.

| Batch | Initial CPU | Isolated CPU repeat | GPU |
| ---: | ---: | ---: | ---: |
| 1 | 37–49 | 51–65 | 84–94 |
| 4 | 84–99 | — | 367–411 |
| 8 | 117–124 | — | 764–794 |
| 16 | 150–156 | — | 1,337–1,436 |
| 32 | 164–193 | 99–143 | 2,733–2,935 |
| 64 | — | — | 2,265–3,648 |

The initial CPU measurements overlapped package-install I/O and some checks.
The repeat ran after both generators stopped. Laptop CPU timings varied, but
both comparisons show a large GPU advantage for batches of 32. GPU timing
paused the earlier CPU pilot. All sampled choices at the three positions agreed
between CPU and GPU in the initial comparison; general bitwise equality across
hardware is not guaranteed. Backend and execution provenance stay with the data.

Batch 32 had the lowest average median time per sampled action across the three
positions, narrowly ahead of batch 64, and wastes fewer lanes waiting for long
games. It was selected for collection. Merely moving one game to GPU produces
a much smaller benefit. Whole-game throughput also includes the Rust engine,
mask construction, trace writes, setup, and idle finished lanes.

Raw local receipts, all ignored by Git:

- `runs/benchmark-cpu-001.json`
- `runs/benchmark-cpu-isolated.json`
- `runs/benchmark-gpu-001.json`
- `runs/gpu-thermal-300.csv`

The four-core CPU-affinity experiment was slower and was interrupted; it is
not used for the comparison above.

## Long-run reliability

The original long-lived CUDA process saved 96 games, then stopped making
progress while converting a JAX action array to NumPy. Python and native stack
inspection showed `PyArray::ToNumpyArrayDidCopy` waiting in
`BlockUntilReadyWithCancel`; GPU activity was zero for several minutes. The
root cause is unknown. This was an infrastructure failure, not a game outcome.

Recovery preserves committed games and partial failed traces, validates the
saved maps and trace checksums, and runs each remaining cohort in a fresh
process. An external watchdog bounds stalled native calls: 300 seconds per
CUDA worker or 120 seconds without a progress message. Two fresh CUDA attempts
are followed by one serial CPU fallback if necessary. Attempts, devices, code
hashes, and recovery sessions are recorded. Worker initialization reuses the
supervisor's validated provenance and rechecks source/checkpoint hashes.

All 32 interrupted attempts reproduced their saved action prefixes when
restarted with the same seeds. Their partial files are retained as failed
attempts with no label. The 67 completed games in the earlier CPU pilot are
preserved separately in `runs/pilot-001`; that pilot was stopped to free resources.

## Completed dataset

`runs/collection-300` contains **300 completed games on 75 distinct layout
families**, four independent policy replicates per map. All 300 used CUDA;
no supervised worker needed a retry or CPU fallback. The 32 failed records are
the retained, uncommitted attempts from the original stalled process.

| Outcome | Games |
| --- | ---: |
| First-seat win | 135 |
| Second-seat win | 138 |
| Draw at 100 completed rounds | 27 |

Use `completed-games.jsonl` for the 300 successful game records. The original
`games.jsonl` retains all 332 attempt records, including 32 failures with no
label. Initial states, observable features, layouts, ordered spawns, policy
seeds, and action traces are preserved. Map seeds are 30000–30074; the frozen
configuration ID is `9ab89f5a6e93b5ff5ab26fbacb46e33136edf260dc66f6a8a09fc3a5a00425ea`.

The complete audit reconstructed **514,124 actions**, checking every move's
legality, acting seat and round, initial artifact hashes, observable/layout
identity, per-map replicate counts, seeds/job IDs, exact final-state digest,
outcome, scores, rewards, and physical winning capital. All 300 passed in
156.73 seconds. Receipts are `verification.json` and `collection-summary.json`.

The final artifacts occupy approximately **34.15 MB** (32.57 MiB), including
failed traces, recovery logs, checksums, and the completed-only index. Optional
GUI exports were not generated. All **660 artifact paths** were checked with
`git check-ignore`; zero files under `runs/`, `data/`, or `.venv-gpu/` are tracked.
Raw data stays local and is not backed up by a Git push.

| Timing scope | Seconds | Equivalent games/hour |
| --- | ---: | ---: |
| Successful cohorts, including fresh-worker startup | 1,271.71 | 849 |
| Supervised phase: remaining 204 games | 940.16 | 781 |
| Entire collection window, including setup, stall and recovery development | 2,461.64 | 439 |

The complete collection window was 41.03 minutes; initial package installation,
earlier benchmarking, and the subsequent replay audit are outside that window.
For another batch on this machine, roughly **750–850 games/hour during healthy
collection** is a better planning figure than converting the policy benchmark
directly to games/hour. Setup and map lengths change the actual total.
The pre-pause CPU pilot's first 53 games averaged 27.0 seconds each, about
133 games/hour excluding setup. This is a workload comparison, not a controlled
CPU/GPU equality-of-trajectory experiment.

Recorded GPU temperature peaked at **60°C** and sampled GPU memory peaked at
718 MiB during benchmarking/collection. CPU temperature was not measured.
One cold worker logged a CUDA autotuning timer warning and completed normally;
its action trace and final state subsequently passed the independent audit.
No generator or GPU worker remains running after completion.

Producer commits were `938e11a` for the initial process and `0a506f4` for the
supervised recovery. The final writer-PID guard is a later operational change;
it does not change inference or the dataset. The full CPU regression suite
passed 26 tests, the GPU batch/serial equivalence test passed, and the final
targeted writer/prepare/retry/watchdog checks passed six tests. Ruff checks and
format validation passed.

Completed-only index SHA-256:
`05547bef7317823900a1ea3f8b75e283e32479b164ae7c072eb4c785c7302d4d`.
Manifest SHA-256:
`d57b815250212433f72f49cec42be5a93037eedcd018005868e448343e95e064`.
