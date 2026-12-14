#!/usr/bin/env bash
# Stage the nine immutable inputs now, then run tests and analysis on an offline CPU node.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
ROOT=$(cd -- "$HERE/../.." && pwd -P)
PROJECT=$(cd "$ROOT/.." && pwd -P)
if [[ ${1:-} == --help ]]; then
  echo 'Use bash benchmarks/tool_comparison/submit_dundee.sh [--offline].'
  echo 'Optional CPATK_COMPARE_ROOT, CPATK_BENCH_CACHE, CPATK_ACCOUNT, CPATK_PARTITION, CPATK_QOS.'
  exit 0
fi
offline=""
if [[ $# -eq 1 && ${1:-} == --offline ]]; then offline=--offline; shift; fi
[[ $# == 0 ]] || { echo "Unknown option. Use --help." >&2; exit 2; }
command -v sbatch >/dev/null
CPATK_COMPARE_PYTHON=$(command -v "${CPATK_COMPARE_PYTHON:-python}")
export CPATK_COMPARE_PYTHON PYTHONNOUSERSITE=1
unset PYTHONPATH
root=${CPATK_COMPARE_ROOT:-"$PROJECT/data/cpatk_tool_comparison"}
cache=${CPATK_BENCH_CACHE:-"$PROJECT/data/cpatk_benchmark_inputs"}
mkdir -p "$root/logs" "$cache"
root=$(cd "$root" && pwd -P)
cache=$(cd "$cache" && pwd -P)
cd "$ROOT"
"$CPATK_COMPARE_PYTHON" -m benchmarks.fetch_data --scope public --data-dir "$cache" ${offline:+"$offline"}
raw=$(sbatch --parsable --account="${CPATK_ACCOUNT:-barton}" \
  --partition="${CPATK_PARTITION:-general}" --qos="${CPATK_QOS:-normal}" \
  --cpus-per-task=1 --time=02:00:00 --mem=12G --export=ALL --chdir="$ROOT" \
  --job-name=cpatk-compare --output="$root/logs/%x-%j.out" --error="$root/logs/%x-%j.err" \
  "$HERE/worker.sh" "$ROOT" "$cache" "$root" "$CPATK_COMPARE_PYTHON")
job=${raw%%;*}
[[ "$job" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $raw" >&2; exit 1; }
printf '%s\n' "$job" > "$root/latest_job.txt"
echo "Job $job. On success, download $root/comparison_$job.tar.gz" >&2
printf '%s\n' "$job"
