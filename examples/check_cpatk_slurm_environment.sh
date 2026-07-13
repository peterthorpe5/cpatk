#!/usr/bin/env bash
#SBATCH --job-name=cpatk-env-check
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --partition=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00

set -Eeuo pipefail
IFS=$'\n\t'

echo "Job ID: ${SLURM_JOB_ID:-not-submitted-with-slurm}"
echo "Host: $(hostname)"
echo "Started: $(date --iso-8601=seconds)"
echo "CPUs: ${SLURM_CPUS_PER_TASK:-unknown}"
echo "Temporary directory: ${SLURM_TMPDIR:-not-set}"

command -v python
python --version
command -v cpatk-preprocess
python - <<'PY'
import cpatk
print(f"CPATK version: {cpatk.__version__}")
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
else
  echo "No nvidia-smi command is visible in this allocation."
fi

echo "Finished: $(date --iso-8601=seconds)"
