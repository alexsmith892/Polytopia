#!/usr/bin/env bash
#SBATCH --job-name=plato-fresh
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=plato-fresh-%A_%a.log

set -euo pipefail
run=${1:?Pass the prepared run directory}
shift
export JAX_PLATFORMS=cuda
python=${POLYTOPIA_PYTHON:-.venv/bin/python}
exec "$python" -u -m polytopia_fairness.cli plato-collect \
    --run "$run" --platform cuda \
    --shard "${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}" "$@"
