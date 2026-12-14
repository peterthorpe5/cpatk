#!/usr/bin/env bash
# CPATK benchmark CLI. Pass --help for stages, inputs, outputs and device.
set -euo pipefail
kit=${CPATK_BENCH_KIT:-}
if [[ -z $kit ]]; then
  kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
  if [[ ! -f "$kit/runner.py" && -f "$PWD/benchmarks/runner.py" ]]; then kit="$PWD/benchmarks"; fi
fi
[[ -f "$kit/runner.py" ]] || { echo "Cannot locate the benchmark folder at $kit." >&2; exit 1; }
exec "${CPATK_PYTHON:-python}" "$kit/runner.py" "$@"
