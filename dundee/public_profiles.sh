#!/usr/bin/env bash
#SBATCH --job-name=cpatk-public
#SBATCH --account=barton
#SBATCH --partition=general
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
set -euo pipefail
: "${CPATK_RUN_ROOT:?Set CPATK_RUN_ROOT to a writable output directory}"
: "${CELL_HEALTH_DIR:?Set CELL_HEALTH_DIR to the pinned cell-health checkout}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$CPATK_RUN_ROOT"
cpatk-cell-health-example --data-dir "$CELL_HEALTH_DIR/1.generate-profiles/data/profiles" \
  --output-dir "$CPATK_RUN_ROOT/public_${SLURM_JOB_ID:?}"
