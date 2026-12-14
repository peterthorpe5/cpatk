#!/usr/bin/env bash
# Package only complete study evidence, plus the submission records and available logs.
set -euo pipefail
if [[ ${1:-} == --help ]]; then
    echo 'Set CPATK_BENCH_OUT, then run bash benchmarks/collect_compounds.sh.'
    exit 0
fi
[[ $# == 0 ]] || { echo 'Unexpected argument. See --help.' >&2; exit 2; }
: "${CPATK_BENCH_OUT:?Set the shared output directory used for submission}"
out=$(cd "$CPATK_BENCH_OUT" && pwd -P)
kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd "$kit/.."
args=(--run-dir "$out")
if [[ -n ${CPATK_CELL_HEALTH_DIR:-} ]]; then args+=(--cell-health-dir "$CPATK_CELL_HEALTH_DIR"); fi
"${CPATK_PYTHON:-python}" -m benchmarks.compounds.collect "${args[@]}"
parent=$(dirname "$out")
name=$(basename "$out")
archive="$parent/${name}.tar.gz"
tmp=$(mktemp "$parent/.cpatk-compounds.XXXXXXXX")
trap 'rm -f -- "$tmp"' EXIT
items=("$name/index.html" "$name/bbbc021" "$name/lincs")
[[ ! -d "$out/logs" ]] || items+=("$name/logs")
for item in "$out"/jobs.*; do [[ ! -f "$item" ]] || items+=("$name/$(basename "$item")"); done
tar -czf "$tmp" -C "$parent" "${items[@]}"
gzip -t "$tmp"
mv -f -- "$tmp" "$archive"
echo "Ready to download: $archive"
