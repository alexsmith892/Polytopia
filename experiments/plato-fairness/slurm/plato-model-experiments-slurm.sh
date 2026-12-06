#!/usr/bin/env bash
#SBATCH --job-name=plato-model-study
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=plato-model-study-%j.log

set -euo pipefail
stage=${1:?Pass the experiment stage}
dataset=${2:?Pass the original prepared dataset}
output=${3:?Pass the experiment output directory}
shift 3
if [[ "$stage" == cnn ]]; then
    case "${SLURM_ARRAY_TASK_ID:?Submit the CNNs as an array}" in
        0) model=cnn-grid ;;
        1) model=cnn-residual ;;
        *) printf 'Unknown CNN array index\n' >&2; exit 2 ;;
    esac
    set -- --model "$model" --device cuda "$@"
fi
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export MPLBACKEND=Agg
python=${POLYTOPIA_PYTHON:-.venv/bin/python}
exec "$python" -u -m polytopia_fairness.ml.plato_model_experiments \
    "$stage" "$dataset" "$output" "$@"
