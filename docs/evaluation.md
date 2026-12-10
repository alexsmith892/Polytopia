# Evaluation and data

The release covers two identical Plato agents on 14×14 Bardur Lakes maps under
the pinned simulator rules. The output includes the two win probabilities and
the chance of a draw. The decision rule uses Player 1's win probability among
decisive games and a separate limit on draws.

## Released model and results

The [model manifest](../models/manifest.json) identifies the seed `20261205`
full refit: a `bardur-observable-v3` grid CNN and a 143-feature village-chain
logistic regression, trained on 4,000 layouts and 120,000 games (30 per layout).
The CNN takes 47 board planes and 28 features per seat. The released blend
averages the three outcome probabilities with CNN weight
`0.803108084676649`. See the [model guide](fairness-model.md) for its
architecture and CPU scoring command.

| Released component | External log loss ↓ | Game accuracy ↑ |
| --- | ---: | ---: |
| Grid CNN | 0.7267 | 69.33% |
| Village-chain logistic regression | 0.7688 | 67.47% |
| Blend | **0.7194** | **70.06%** |

These are full-refit external scores on the same 810 layouts and 9,720 games.
The blend-minus-CNN log-loss difference is −0.0073, with a paired
map-bootstrap 95% interval of **[−0.0122, −0.0028]**.
[Recorded comparison](../experiments/plato-fairness/results/120k-refit-comparison.json)

Development selection used five layout-family folds on 3,400 layouts and
102,000 games. It selected four CNN epochs for seed `20261205`, logistic L2
`0.0001`, and the blend weight. The historical 600-layout / 18,000-game test
set evaluated those development fits. Full refits then used all 4,000 layouts,
including that historical test set, with the selected settings held fixed.
Use the external scores for the shipped checkpoints; use the report's
`matched_internal` and `matched_external` tables for comparisons at the
3,400-layout training size.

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

The later village-aware v5 CNN was also refit on the same 120,000 games. It
uses 49 board planes and 68 features per seat, seat symmetry, village pooling,
and factorized outcomes. It remains an experiment alongside the released v3
blend.

| Full refit | External log loss, seed 20261204 | External log loss, seed 20261205 |
| --- | ---: | ---: |
| Grid CNN | 0.7355 | 0.7267 |
| Village-aware v5 CNN | 0.7314 | 0.7275 |
| Grid CNN + village-chain logistic blend | **0.7277** | **0.7194** |

The v5 CNN improved internal holdout log loss at both seeds, while its ranking
against the grid CNN varied externally. The blend led on external log loss
and game accuracy at both seeds. Recompute the saved-checkpoint comparison:

```sh
uv run --frozen --extra training --no-dev python experiments/cnn-expansion-v5/experiment.py reproduce
```

The command allows 0.0001 in log loss and one game's worth of accuracy for
CPU/CUDA rounding differences. Checkpoints, inputs, full metrics, and refit
instructions are in the
[additional CNN experiment](../experiments/cnn-expansion-v5/README.md).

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

The current finder screens for a predicted decisive Player 1 win probability
in 45–55% and a draw probability within the chosen limit (25% by default).
Screening alone yields a `candidate`. At the chosen fresh-game budget,
`confirmed` requires the entire decisive-win 95% Wilson interval to be
inside 40–60% and the draw interval's upper bound to be within the draw limit.
Uncertain evidence yields `needs_more_games`; an interval wholly beyond a
criterion yields `outside_fairness_rule`. An observed 40–60% rate in the
historical screening experiment is not by itself confirmation under this rule.

The Wilson intervals quantify variation in action sampling under the frozen
starting state and policy. The drawn-game rate includes games unresolved at
the 100-round cap. The exported data includes the exact layout, so organizers
can inspect it before choosing to share it with players. Human strategies,
different tribes, altered rules, and different map sizes can change the
balance. Test on fresh layouts and with human players before relying on the
scores for tournament placement.
