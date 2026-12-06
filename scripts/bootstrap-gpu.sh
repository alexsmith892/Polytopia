#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.cache/polytopia-fairness/cargo-target}"
# Large CUDA libraries load much faster on the native Linux filesystem in WSL.
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/.cache/polytopia-fairness/venv-gpu}"
export UV_LINK_MODE=copy
uv sync --locked --extra cuda
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
    "$UV_PROJECT_ENVIRONMENT/bin/python" -m polytopia_fairness.cli doctor
