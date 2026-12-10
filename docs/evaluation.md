# Evaluation and data

The release covers two identical Plato agents on 14×14 Bardur Lakes maps under
the pinned simulator rules. The output includes the two win probabilities and
the chance of a draw. The decision rule uses Player 1's win probability among
decisive games and a separate limit on draws.

## Run the recorded comparison

```sh
uv run --frozen --extra inference --no-dev python experiments/map-screening/reproduce.py
```

This scores all 810 external layouts with the released CNN, logistic
regression, and blend. The archive uses 12 games per external layout. The
script checks layout-family separation from the 4,000 training layouts.
External layouts were also used in earlier model exploration, so a fresh test
panel would give a stronger release evaluation. The reported accuracy is
weighted by games. Log loss is averaged over layouts and evaluates the
quality of all three probabilities.

The second part reproduces the presentation's historical screening
experiment using 3,400 out-of-fold and 600 test CNN predictions from the
matched fit. It joins those predictions to the 30-game outcomes by layout
family and excludes all-draw boards when computing observed decisive win
rates. There were 344 candidates in the 45–55% band, of which 342 had at
least one decisive game and 37 had an observed rate in the 40–60% band.
The estimated 14.7 versus 9.3 batches per observed-balanced board assumes
equal-cost batches. The current finder uses the release blend and reports
each board's actual new simulation evidence. The ten slide examples'
seeds, layout identities, and outcome counts are in the
[slide map index](../experiments/map-screening/slide-example-maps.csv).

## Additional CNN comparison

The village-aware CNN was also refit on the same 120,000 games. The comparison
includes both seeds, their trained checkpoints, and a command to rescore the
external layouts. [Additional CNN experiment](../experiments/cnn-expansion-v5/README.md)

## Files

- [Prepared data and evaluation ZIP](../experiments/map-screening/plato-training-and-evaluation.zip)
  contains the encoded 4,000 layouts, aligned labels from 120,000 games,
  the three external batches, matched predictions, and both full refits.
  The historical filename `base-75k.npz` identifies the encoded inputs.
  Pair it with `labels-120k.npz` for the full refit.
- [Model manifest](../models/manifest.json) records the released model seed,
  feature schema, blend weight, and SHA-256 checksums for the two fitted models.
- [Sample board](../examples/bardur-lakes/) reproduces one presentation board.
  Its receipt uses the archived outcome counts for that board.
- Raw games, plans, action traces, and the historical Hero replay database
  are optional source archives. See the Google Drive placeholder in the
  [README](../README.md#reproduce-the-results).
- [Training and experiment history](../experiments/plato-fairness/README.md)
  has the training commands, alternate CNN and logistic designs, the
  auxiliary-target ablations, and two-seed comparisons.

For a new live search, inspect `search.json`, then open a candidate's
`board.svg` and `receipt.json`. When simulations ran, `verification.json`
records the replay check for every completed game, and `games.jsonl` links
each result to its trace. A saved board directory includes engine restart
state for the local Studio command.

## Interpretation

The Wilson intervals quantify variation in action sampling under the frozen
starting state and policy. The drawn-game rate includes games unresolved at
the 100-round cap. The exported data includes the exact layout, so organizers
can inspect it before choosing to share it with players. Human strategies,
different tribes, altered rules, and different map sizes can change the
balance. Test on fresh layouts and with human players before relying on the
scores for tournament placement.
