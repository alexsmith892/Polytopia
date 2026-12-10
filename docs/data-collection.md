# Bounded data collection

This guide covers the historical Hero campaigns and SQLite workflow. The
released fairness model uses a separate 120,000-game Plato archive. Use the
[Plato collection guide](../experiments/plato-fairness/collection.md) for that
pipeline, [dataset notes](dataset.md) for the prepared inputs, and the
[README](../README.md#find-and-play-a-board) for fresh Plato playtests with
the released model. Keep Hero and Plato endpoint configurations separate.

Use a separate campaign for each collection window. Keep campaigns grouped by
endpoint configuration, for example
`data/selfplay/9ab89f5a/hour-20261129/`. The existing 300-game collection remains
in `runs/collection-300`; its saved data and provenance are unchanged.
Append completed campaigns to the [combined SQLite dataset](dataset.md) for
one place to read games across all collection windows.

From Ubuntu WSL, in this checkout:

```bash
JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
JAX_COMPILATION_CACHE_DIR=/home/jacob/.cache/polytopia-fairness/jax \
/home/jacob/.cache/polytopia-fairness/venv-gpu/bin/python \
  -m polytopia_fairness.campaign \
  --out data/selfplay/9ab89f5a/hour-20261129 \
  --seconds 3600 --min-free-gib 10 --start-map-seed 40000
```

The supervisor generates maps on CPU and starts a fresh CUDA worker per shard.
The optional compilation cache stays on the native Linux filesystem. A shard
contains eight maps, four independently seeded games per map, and at most one
32-game inference cohort. Each worker has the existing progress watchdog,
300-second attempt timeout, and retry policy. A global budget check runs once
per second while a worker is alive, including while CUDA is blocked. The same
check runs between map generations and attempts. The hour includes source
validation, map preparation, and retries. Terminating an unresponsive worker can
take up to ten additional seconds; map generation is checked between maps.

Collection stops at the time limit or when the output volume has less than
10 GiB free. Full action replay verification runs **after** inference stops;
it may take several additional minutes. Only verified completed shards are
published in the catalog and clean index. Interrupted shard files and failed
attempts remain saved for diagnosis or explicit recovery, without training
labels. An unexpected infrastructure failure stops the campaign and records
the error rather than silently continuing with a broken environment.

## Files and catalog

```text
CAMPAIGN/
  manifest.json             budgets, provenance, seed allocation, counts, stop reason
  catalog.sqlite            indexed maps, games, and shard verification status
  completed-games.jsonl     verified game records plus their relative shard paths
  shards/000001/
    manifest.json           standard run-v1 manifest
    maps/<ordered_map_id>/  layout, observable arrays, restart state, metadata
    traces/                 action traces, including retained partial attempts
    games.jsonl             full attempt journal
    recovery/               disposable worker tasks, logs, and result receipts
    verification.json       replay audit and artifact checksums
```

The SQLite `verified_games` view contains only audited labels. Its `trace_path`
and the maps table's `metadata_path` are relative to the campaign directory.
The JSONL index preserves each original shard-relative `trace_path`; resolve it
against `CAMPAIGN / row["shard"]`. The original journal remains the source of
attempt history. Catalog insertion is transactional and rejects duplicate game
IDs and duplicate map/replicate pairs.

Each shard is independently replayable with the existing viewer:

```bash
uv run --locked polytopia-fairness replay \
  data/selfplay/9ab89f5a/hour-20261129/shards/000001 --game 1
```

Keep all replicates and symmetry-equivalent layouts in the same training,
validation, or test split by grouping on `layout_family_id`, including across
campaigns and the earlier 300-game dataset. Select predictor inputs from
`layout.npz`; restart RNG, run IDs, and outcomes are bookkeeping or labels.

## Growing and recovering the dataset

Use a new destination and a fresh, nonoverlapping generator seed range for each
campaign. `--start-map-seed` is required so a rerun cannot accidentally reuse a
default range. The campaign records `first_map_seed` and `next_map_seed`; the
whole allocated range is reserved, including an interrupted final shard. The
earlier collection used 30000–30074; this campaign starts at 40000. There is no
automatic cross-campaign seed allocator, so consult prior manifests before the
next launch. Reusing seeds would reproduce games rather than add independent
examples.

The campaign directory cannot be overwritten. Completed shards remain usable
after an interrupted collection. Existing `polytopia_fairness.recover` can resume
a stopped shard only when its complete planned initial map set was saved. Run
`polytopia_fairness.verify` afterward. A recovered shard is **not automatically
added** to an already finalized campaign catalog; preserve it as a separate
audited run until an explicit catalog rebuild is implemented. No automatic
whole-campaign resume or backup is provided.

Press Ctrl+C once to stop collection early. The supervisor releases the active
worker, retains the interrupted shard, and audits completed shards before
closing the catalog. A second interrupt during verification records an audit
failure; existing verified shards and raw files remain saved.

`data/` and `runs/` are Git-ignored. The campaign refuses a destination that Git
would track. Check ignore rules before moving data elsewhere. Ignored data is
local and is not included in Git commits or pushes. Prior measurements suggest
roughly 110 KiB per completed game, including a share of map artifacts; diagnostics,
catalogs, and interrupted attempts add overhead. Bounded shards avoid oversized
directories and allow later archival or columnar label exports without changing
the source data.
