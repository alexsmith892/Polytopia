#!/usr/bin/env bash
#SBATCH --job-name=plato-cnn-cpu
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=plato-cnn-cpu-%j.log

set -euo pipefail
python=${POLYTOPIA_PYTHON:-.venv/bin/python}
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
export RAYON_NUM_THREADS=$OMP_NUM_THREADS OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
exec "$python" -u -m polytopia_fairness.ml.plato_cnn "$@"
