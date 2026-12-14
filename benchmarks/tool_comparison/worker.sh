#!/usr/bin/env bash
# Slurm copies this file. Locate the checkout from the explicit path, never from the spool.
set -euo pipefail
: "${SLURM_JOB_ID:?Use submit_dundee.sh to launch this worker}"
[[ $# -eq 4 ]] || { echo "The worker needs repository, cache, results and Python paths." >&2; exit 2; }
cd "$1"
export CPATK_COMPARE_PYTHON="$4"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1
unset PYTHONPATH
bash benchmarks/tool_comparison/test.sh
bash benchmarks/tool_comparison/run.sh --offline --data-dir "$2" \
  --output-dir "$3/comparison_$SLURM_JOB_ID"
"$CPATK_COMPARE_PYTHON" -m benchmarks.tool_comparison.verify --data-dir "$2" \
  --output-dir "$3/comparison_$SLURM_JOB_ID"
