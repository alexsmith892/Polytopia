# Training data and historical SQLite dataset

## Released Plato training and evaluation data

The released model was fit on **120,000 Plato games from 4,000 layouts**, with
30 games per layout. Its external evaluation uses **9,720 games from 810
separate layouts**, with 12 games per layout. The prepared arrays, aligned
labels, split receipts, predictions, and fitted models are tracked in
[`experiments/map-screening/plato-training-and-evaluation.zip`](../experiments/map-screening/plato-training-and-evaluation.zip).

Within that ZIP, `training/base-75k.npz` is the historically named encoded
input archive for all 4,000 layouts. Pair it with `training/labels-120k.npz`
for the full-data outcome counts. The three external batches are
`evaluation/external-200.npz`, `external-250.npz`, and `external-360.npz` in
that same directory. `reference/` holds the matched development-fit artifacts;
`refit/` holds full-data fits and comparison results. Raw game traces and
restart states are separate optional source archives, as described in the
[README](../README.md#reproduce-the-results).

See [evaluation](evaluation.md) for reproduction and split details, and the
[Plato collection guide](../experiments/plato-fairness/collection.md) for the
campaigns that produced these labels. The Hero database below is a separate
historical dataset and was not used to train the released Plato bundle.

## Historical Hero SQLite dataset

The canonical local Hero dataset is **`data/datasets/fairness.sqlite3`**. It combines
the first 300 verified games and the next 256 verified games: **556 games on
139 maps**, with four independently sampled games per map. The same configuration
was used for both collections. Original collection folders remain intact.

This is one self-contained SQLite file. It includes the layout and observable
NPZ arrays, complete initial engine states, game outcomes and policy seeds,
losslessly compressed action traces, and the original manifests, attempt
journals, and replay verification receipts. Raw artifacts are deduplicated by
SHA-256 and stored as gzip-compressed BLOBs. No original run folder is needed
to read the combined data or restore a verified run for the replay viewer.
The pinned engine/project environment is still needed to render or resimulate games.
For sharing and rebuilding on another machine, see the [handoff guide](handoff.md).

Failed/partial games and reproducibility-only replays are excluded from the
`games` table. Failed attempt descriptions remain in the provenance journals;
their partial traces and worker diagnostic logs are not copied into this dataset.
The interrupted final campaign shard is excluded.

## Append future collections

Run these commands from the repository in Ubuntu WSL. The default database path
is always `data/datasets/fairness.sqlite3`; no GPU is used by these commands.

```bash
# The initial consolidation (safe to repeat: already imported games are skipped).
uv run --locked python -m polytopia_fairness.dataset append \
  runs/collection-300 data/selfplay/9ab89f5a/hour-20261129

# Later: append a completed run or a completed campaign to the same database.
uv run --locked python -m polytopia_fairness.dataset append runs/new-collection

uv run --locked python -m polytopia_fairness.dataset stats
uv run --locked python -m polytopia_fairness.dataset check
```

For a normal run, first create its `verification.json` using
`python -m polytopia_fairness.verify RUN`. The timed campaign runner already
audits its completed shards. Importing a completed campaign discovers its
completed, verified shards and skips interrupted shards. A recovered shard can
also be imported directly once it has been verified, even if the old campaign
catalog has not been rebuilt.

The importer checks manifest, journal, and artifact bytes against the existing
replay audit before storing them. It does not rerun policy inference or repeat
the engine audit. All sources in one append command commit in one transaction;
an invalid source or interruption rolls back that append. An identical game ID
is skipped if its result matches. Conflicting outcomes or traces are rejected.
The same initial state and policy streams cannot be counted twice under different
replicate IDs. New policy streams on an existing map are allowed, including
replicate IDs reused by a later collection.

Use `--db PATH` **before** the subcommand for a different dataset. Paths inside
this repository must be Git-ignored. Schema version 1 is checked on every open;
unsupported schema versions are rejected instead of being silently modified.

`check` verifies SQLite integrity and foreign keys, decompresses and checks every
artifact checksum, and compares the game/map indexes and source memberships with
the stored audit and journal bytes. It can detect label edits in the database
as well as corrupted trace data. It does not perform another engine replay.

## Read data for training

`games` contains one row per independent completed game. Useful columns include
`run_id`, `config_id`, `ordered_map_id`, `layout_family_id`, `outcome`,
`first_moving_seat`, `policy_seed_1`, `policy_seed_2`, `rounds_completed`, and
`actions`. `record_json` preserves the complete original successful game record.
The `maps` table stores shared initial features once per configuration/map.
`map_labels` is a SQL view containing per-map game counts, first-seat wins,
second-seat wins, and draws. It updates automatically when games are appended.

```python
from contextlib import closing
from polytopia_fairness.dataset import DEFAULT_DB, connect, load_layout

with closing(connect(DEFAULT_DB)) as db:  # read-only connection
    for config_id, map_id, family, n, wins1, wins2, draws in db.execute(
        "SELECT * FROM map_labels ORDER BY config_id, ordered_map_id"
    ):
        layout = load_layout(db, config_id, map_id)
        # layout: terrain, structure, resource, capitals (NumPy arrays)
        # Outcome counts: n, wins1, wins2, draws
```

Group training/validation/test splits by `layout_family_id`, across the entire
database. Keep configurations separate when defining an experiment. Use only
layout arrays as predictor inputs; game IDs, seeds, restart RNG, and outcome
columns are lookup/provenance/label data. No train/test split or fitted predictor
is created by consolidation.

## Replay and portability

List imported source runs, then export the desired source ID to a new directory:

```bash
uv run --locked python -m polytopia_fairness.dataset sources
uv run --locked python -m polytopia_fairness.dataset export-run SOURCE_ID \
  --out runs/restored-for-replay
uv run --locked polytopia-fairness replay runs/restored-for-replay --game 1
```

The export restores the exact audited artifact bytes, original manifest,
journal, and verification receipt. The existing viewer and verifier accept the
restored run. Export refuses an existing destination.

`sources`, `source_artifacts`, and `game_sources` retain collection provenance.
`configs` holds the frozen endpoint configurations. `artifacts` stores the file
bytes; its keys and the NPZ/trace checksum columns refer to **uncompressed** bytes.
Use `read_artifact(db, sha256)` to retrieve and check a payload.

`data/` is Git-ignored; neither this database nor temporary SQLite journals belong
in commits. Copy the single file while no import is writing to it for a portable
backup. Git does not back up ignored data. Future collection still needs fresh
map/policy seeds; deduplication prevents double-counting but does not create new
independent samples from repeated seeds. The interrupted campaign allocated up
to seed 40071, so start the next fresh map range at 40072 or above.
