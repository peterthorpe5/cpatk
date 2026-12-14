#!/usr/bin/env bash
# Run from a checkout. The comparison reads CPATK directly from that checkout.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
ROOT=$(cd -- "$HERE/../.." && pwd -P)
PYTHON=$(command -v "${CPATK_COMPARE_PYTHON:-python}")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 PYTHONNOUSERSITE=1
unset PYTHONPATH
case "${1:-}" in
  --help|-h)
    cd "$ROOT"
    exec "$PYTHON" -m benchmarks.tool_comparison.run --help ;;
esac
# Resolve all file arguments in the launch directory, including paths containing spaces.
[[ $# -gt 0 ]] || { echo "See --help for required arguments." >&2; exit 2; }
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --offline) ARGS+=("$1"); shift ;;
    --data-dir|--output-dir)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "Missing value for $1" >&2; exit 2; }
      location=$2
      if [[ "$location" != /* ]]; then location="$PWD/$location"; fi
      ARGS+=("$1" "$location"); shift 2 ;;
    *) echo "Unexpected option $1. Try --help." >&2; exit 2 ;;
  esac
done
cd "$ROOT"
exec "$PYTHON" -m benchmarks.tool_comparison.run "${ARGS[@]}"
