#!/usr/bin/env bash
# Run from Ubuntu/WSL. Installs project dependencies, not system packages.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
command -v uv >/dev/null || { echo 'Install uv: https://docs.astral.sh/uv/' >&2; exit 1; }
command -v cargo >/dev/null || { echo 'Install Rust: https://rustup.rs/' >&2; exit 1; }
git submodule update --init --recursive
# Keep Rust's many intermediate files on the Linux filesystem when working on /mnt/c.
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/polytopia-fairness/cargo-target}"
export JAX_PLATFORMS=cpu
export UV_LINK_MODE=copy
uv sync --locked --extra simulation
uv run --locked --extra simulation polytopia-fairness doctor
