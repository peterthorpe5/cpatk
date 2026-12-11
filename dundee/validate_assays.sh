#!/usr/bin/env bash
#SBATCH --job-name=cpatk-raw-assays
#SBATCH --account=barton
#SBATCH --partition=general
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
set -euo pipefail
: "${CPATK_RUN_ROOT:?Set CPATK_RUN_ROOT to a writable results directory}"
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$CPATK_RUN_ROOT"
cpatk-validate-assays --output-dir "$CPATK_RUN_ROOT/raw_assays_${SLURM_JOB_ID:?}" \
  --seeds 42 101 202 303 404
