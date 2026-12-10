# Documentation

The released model is a v3 grid CNN blended with a village-chain logistic
regression, trained on 120,000 Plato self-play games from 4,000 Bardur Lakes
layouts. Start with the [project quickstart](../README.md) to score a saved
board or find and playtest a new one.

| Guide | Contents |
| --- | --- |
| [Fairness model](fairness-model.md) | Released architecture, features, blend, CPU inference, and optional CNN training |
| [Evaluation](evaluation.md) | Released results, reproduction, v5 comparison, and interpretation of playtests |
| [Dataset](dataset.md) | Prepared Plato archive and the separate historical Hero SQLite dataset |
| [Plato experiments](../experiments/plato-fairness/README.md) | Training and refit commands, two-seed comparisons, ablations, and negative results |
| [Plato collection](../experiments/plato-fairness/collection.md) | Collection and audit workflow for the release's policy and labels |
| [V5 comparison](../experiments/cnn-expansion-v5/README.md) | Village-aware CNN results, saved checkpoints, and reproduction |

The [project spec](project-spec.md) preserves the original research plan.
[Handoff](handoff.md), [bounded collection](data-collection.md), and
[GPU measurements](gpu-generation.md) describe the earlier Hero dataset.
[Setup validation](setup-validation.md), [replay validation](replay-validation.md),
and the [dataset snapshot](dataset-snapshot.json) are historical receipts.
Their recorded counts and measurements do not describe the current Plato
training archive.
