#!/usr/bin/env bash
#SBATCH --job-name=plato-village
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --array=0-5%6

set -euo pipefail
dataset=${1:?Pass the prepared Plato map dataset}
labels=${2:?Pass the village capture label archive}
output=${3:?Pass the experiment output directory}
task=${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}
seeds=(20261204 20261205)
variants=(win-only village-7 village-15)
model_seed=${seeds[task / 3]}
variant=${variants[task % 3]}
python=${POLYTOPIA_PYTHON:-.venv/bin/python}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
exec "$python" -u -m polytopia_fairness.ml.plato_village fit \
    "$dataset" "$labels" "$output/$model_seed/$variant" "$variant" \
    --model-seed "$model_seed" --device cuda
