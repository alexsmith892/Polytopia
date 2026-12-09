#!/usr/bin/env bash
set -euo pipefail

cd /mnt/c/repositories/Polytopia

export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR=/home/negationist/.cache/polytopia-fairness/jax

exec /home/negationist/.cache/polytopia-fairness/venv-gpu/bin/python -c '
from pathlib import Path

from polytopia_fairness.campaign import campaign

campaign(
    Path("data/selfplay/9ab89f5a/seed-probability-30x-20261204"),
    seconds=315_360_000,
    min_free_gib=20,
    start_seed=40_382,
    maps_per_shard=1,
    replicates=30,
    batch_size=32,
    base_seed=20_261_129,
)
'
