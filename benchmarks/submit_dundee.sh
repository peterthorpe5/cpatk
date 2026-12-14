#!/usr/bin/env bash
# Pre-fetch on the login node, then submit the benchmark dependency graph.
set -euo pipefail
kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "Usage: CPATK_BENCH_OUT=/shared/run CPATK_BENCH_CACHE=/shared/cache CPATK_PUBLISHED_PYTHON=/path/to/python bash benchmarks/submit_dundee.sh"
  exit 0
fi
[[ $# == 0 ]] || { echo 'Use the documented environment variables for submission.' >&2; exit 2; }
: "${CPATK_BENCH_OUT:?Set CPATK_BENCH_OUT to a shared, dedicated run directory}"
: "${CPATK_BENCH_CACHE:?Set CPATK_BENCH_CACHE to the persistent input cache}"
: "${CPATK_PUBLISHED_PYTHON:?Set CPATK_PUBLISHED_PYTHON to the cpatk-published Python}"
command -v sbatch >/dev/null || { echo 'sbatch is unavailable here.' >&2; exit 1; }
CPATK_PYTHON=$(command -v "${CPATK_PYTHON:-python}")
CPATK_PUBLISHED_PYTHON=$(command -v "$CPATK_PUBLISHED_PYTHON")
CPATK_BENCH_KIT=$kit
export CPATK_PYTHON CPATK_PUBLISHED_PYTHON CPATK_BENCH_KIT
mkdir -p -- "$CPATK_BENCH_OUT/logs" "$CPATK_BENCH_CACHE"
out=$(cd "$CPATK_BENCH_OUT" && pwd -P)
cache=$(cd "$CPATK_BENCH_CACHE" && pwd -P)
base=(--account="${CPATK_ACCOUNT:-barton}" --partition="${CPATK_PARTITION:-general}" --qos="${CPATK_QOS:-normal}"
      --chdir="$kit/.." --parsable --export=ALL --output="$out/logs/%x-%j.out" --error="$out/logs/%x-%j.err")
bash "$kit/run.sh" --stage fetch --data-dir "$cache"
receipt=$(mktemp "$out/jobs.XXXXXXXX")
printf 'stage\tjob_id\n' > "$receipt"
echo "Submission record: $receipt" >&2

submit() {
  local stage=$1 cpus=$2 ram=$3 time=$4 device=$5 dependency=$6 result number
  local extra=()
  if [[ $device == cuda ]]; then extra+=(--gpus="${CPATK_GPU:-a40:1}"); fi
  if [[ -n $dependency ]]; then extra+=(--dependency="afterok:$dependency" --kill-on-invalid-dep=yes); fi
  result=$(sbatch "${base[@]}" "${extra[@]}" --job-name="cpb-$stage" --cpus-per-task="$cpus" \
    --mem="$ram" --time="$time" "$kit/run.sh" --stage "$stage" --device "$device" --threads "$cpus" \
    --offline --data-dir "$cache" --output-dir "$out" --published-python "$CPATK_PUBLISHED_PYTHON")
  number=${result%%;*}
  [[ $number =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $result" >&2; return 1; }
  printf '%s\t%s\n' "$stage" "$number" >> "$receipt"
  printf '%s\n' "$number"
}
tests=$(submit tests 2 12G 02:00:00 cpu "")
raw=$(submit raw 2 8G 02:00:00 cpu "$tests")
latent=$(submit latent 16 96G 3-00:00:00 cuda "$tests")
public=$(submit public 2 8G 01:00:00 cpu "$tests")
full=$(submit public-full 8 48G 12:00:00 cuda "$tests")
way=$(submit way 2 12G 02:00:00 cpu "$tests")
kalinin=$(submit kalinin 2 16G 04:00:00 cpu "$tests")
bbbc=$(submit bbbc021 4 16G 06:00:00 cpu "$tests")
lincs=$(submit lincs 4 24G 06:00:00 cpu "$tests")
figures=$(submit figures 2 8G 02:00:00 cpu "$raw:$latent:$public:$full")
submit report 2 4G 00:30:00 cpu "$figures:$way:$kalinin:$bbbc:$lincs" >/dev/null
cat "$receipt"
