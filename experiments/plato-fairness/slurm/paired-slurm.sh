#!/usr/bin/env bash
#SBATCH --job-name=plato-match
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=plato-match-%A_%a.log

set -euo pipefail
if (( $# < 3 )); then
    echo "Usage: sbatch --array=0-31%8 scripts/paired-slurm.sh HERO_DB RUN_DIR SHARDS [collector options]" >&2
    exit 2
fi

database=$1
run=$2
shards=$3
shift 3
export JAX_PLATFORMS=cuda
python=${POLYTOPIA_PYTHON:-.venv/bin/python}
exec "$python" -u -m polytopia_fairness.cli paired-collect \
    --db "$database" --run "$run" --platform cuda \
    --shards "$shards" --shard "${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}" "$@"
