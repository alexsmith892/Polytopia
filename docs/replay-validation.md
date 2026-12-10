# Replay export validation — November 29, 2026

This receipt records the original Hero replay validation. Its test counts and
pilot status are historical. Current scoring, Plato playtests, and saved-board
playback commands are in the [README](../README.md), with model results in
[evaluation](evaluation.md).

The project now provides `polytopia-fairness replay RUN --game N`, using the
pinned upstream Replay Studio frontend and server without editing upstream source.

Validation completed:

- All **19 project tests passed**. New tests verify reconstruction without policy
  evaluation, Studio import compatibility, player/full-board visibility, final
  capped-draw frames, cache reuse, game selection, unchanged source artifacts,
  and rejecting altered traces, snapshots, final-state digests, and outcomes.
- Ruff lint and formatting checks passed.
- The React/PixiJS frontend built successfully with Windows Node 24.14.1 and
  dependencies from the upstream npm lockfile.
- `runs/smoke-001`, game 1: reconstructed **1,669 recorded actions**, verified the
  exact original final-state digest and seat 2 elimination win. The exported gzip
  contains **1,670 frames**, including the initial and actual terminal positions,
  and occupies 3,330,549 bytes locally.
- The cached replay launched through the new CLI with `--no-browser`.
- HTTP checks confirmed the built React page was served, initial/next/final
  replay frames loaded, the terminal frame reported seat 2's win, the full-board
  view contained 196 tiles, and player 1 initially knew only 25 tiles.

Visual/browser-input verification remains incomplete. Computer Use stopped when
it could not determine Chrome's current URL confidently enough to enforce its
browser policy. Playback controls, canvas appearance, and automatic browser
opening were not visually verified. The local viewer is available for manual
inspection; this limitation does not change the exact engine-replay checks above.

Exports and verification receipts are ignored under `runs/studio/replays/`.
No original run records were modified. The proposed 80-game pilot has still not
been run.
