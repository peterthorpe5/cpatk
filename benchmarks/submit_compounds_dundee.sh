#!/usr/bin/env bash
# Verify both datasets on the login node and submit one independent job per study.
set -euo pipefail
if [[ ${1:-} == --help ]]; then
    echo 'Set CPATK_BENCH_OUT and CPATK_BENCH_CACHE, then run bash benchmarks/submit_compounds_dundee.sh.'
    exit 0
fi
[[ $# == 0 ]] || { echo 'Unexpected argument. See --help.' >&2; exit 2; }
: "${CPATK_BENCH_OUT:?Set an output directory on shared storage}"
: "${CPATK_BENCH_CACHE:?Set an input cache on shared storage}"
kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
command -v sbatch >/dev/null
mkdir -p "$CPATK_BENCH_OUT/logs" "$CPATK_BENCH_CACHE"
out=$(cd "$CPATK_BENCH_OUT" && pwd -P)
cache=$(cd "$CPATK_BENCH_CACHE" && pwd -P)
export CPATK_BENCH_KIT="$kit"
CPATK_PYTHON=$(command -v "${CPATK_PYTHON:-python}")
export CPATK_PYTHON
"$CPATK_PYTHON" "$kit/fetch_data.py" --scope compounds --data-dir "$cache"
receipt=$(mktemp "$out/jobs.XXXXXXXX")
printf 'study\tjob_id\n' > "$receipt"
echo "Submission record: $receipt" >&2
threads=${CPATK_THREADS:-1}
[[ $threads =~ ^[1-9][0-9]*$ ]] || { echo "CPATK_THREADS must be a positive integer." >&2; exit 2; }
device=${CPATK_DEVICE:-cpu}
extra=()
case "$device" in
    cpu) ;;
    cuda) extra+=(--gpus="${CPATK_GPU:-a40:1}");;
    *) echo 'CPATK_DEVICE must be cpu or cuda.' >&2; exit 2;;
esac
for study in bbbc021 lincs; do
    number=$(sbatch --parsable --account="${CPATK_ACCOUNT:-barton}" \
        --partition="${CPATK_PARTITION:-general}" --qos="${CPATK_QOS:-normal}" \
        --cpus-per-task="$threads" --mem=24G --time=06:00:00 --export=ALL --chdir="$kit/.." \
        --output="$out/logs/%x-%j.out" --error="$out/logs/%x-%j.err" "${extra[@]}" \
        --job-name="cpb-$study" "$kit/run.sh" --stage "$study" --device "$device" \
        --threads "$threads" --offline --data-dir "$cache" --output-dir "$out")
    number=${number%%;*}
    [[ $number =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $number" >&2; exit 1; }
    printf '%s\t%s\n' "$study" "$number" >> "$receipt"
done
cat "$receipt"
