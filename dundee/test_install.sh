#!/usr/bin/env bash
#SBATCH --job-name=cpatk-tests
#SBATCH --account=barton
#SBATCH --partition=general
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the CPATK checkout}"
: "${CPATK_RUN_ROOT:?Set CPATK_RUN_ROOT to a writable results directory}"
dest="$CPATK_RUN_ROOT/tests_${SLURM_JOB_ID:?}"
mkdir -p "$dest"
cpatk-runtime-info --output "$dest/runtime_info.tsv"
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export COVERAGE_FILE="$dest/.coverage"
python -m coverage run -m pytest -q --junitxml="$dest/pytest.xml"
python -m coverage combine --quiet
python -m coverage json --show-contexts -o "$dest/coverage.json"
python scripts/check_function_coverage.py --coverage-json "$dest/coverage.json" --output "$dest/functions.tsv"
