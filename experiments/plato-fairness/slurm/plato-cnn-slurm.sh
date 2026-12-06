#!/usr/bin/env bash
#SBATCH --job-name=plato-cnn
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-2%3
#SBATCH --output=plato-cnn-%A_%a.log

set -euo pipefail
dataset=${1:?Pass the prepared CNN dataset file}
output=${2:?Pass the experiment output directory}
shift 2
task=${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}
if [[ ${1:-} == --pooling-comparison ]]; then
    shift
    variant=win-only
    case $task in
        0) pooling=capital ;;
        1) pooling=travel-time ;;
        *) printf 'Invalid pooling variant index: %s\n' "$task" >&2; exit 2 ;;
    esac
    output="$output/$pooling"
    set -- "$@" --pooling "$pooling"
else
    case $task in
        0) variant=win-only ;;
        1) variant=round-5 ;;
        2) variant=round-7 ;;
        *) printf 'Invalid CNN variant index: %s\n' "$task" >&2; exit 2 ;;
    esac
    output="$output/$variant"
fi
python=${POLYTOPIA_PYTHON:-.venv/bin/python}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MPLBACKEND=Agg
exec "$python" -u -m polytopia_fairness.ml.plato_cnn fit \
    "$dataset" "$output" "$variant" "$@" --device cuda
