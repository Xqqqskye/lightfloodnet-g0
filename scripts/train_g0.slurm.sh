#!/bin/bash
#SBATCH --job-name=lightfloodnet-g0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=g0-%j.out

set -euo pipefail
: "${DATA_ROOT:?Export DATA_ROOT before submitting the job}"
: "${OUTPUT_ROOT:?Export OUTPUT_ROOT before submitting the job}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export PYTHONUNBUFFERED=1

if [[ -n "${VENV_DIR:-}" ]]; then
    source "$VENV_DIR/bin/activate"
fi

cd "${SLURM_SUBMIT_DIR:?Submit this script from the repository root}"
python -m lightfloodnet_g0 train --device cuda --data-root "$DATA_ROOT" \
    --output "$OUTPUT_ROOT/g0_$SLURM_JOB_ID"
