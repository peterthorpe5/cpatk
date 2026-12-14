#!/usr/bin/env bash
# Keep comparison coverage separate from CPATK's package-wide report.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
PYTHON=$(command -v "${CPATK_COMPARE_PYTHON:-python}")
cd "$HERE/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
unset PYTHONPATH
tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/cpatk-tests.XXXXXXXX")
trap 'rm -f "$tmpdir/.coverage"; rmdir "$tmpdir" || true' EXIT
export COVERAGE_FILE="$tmpdir/.coverage"
"$PYTHON" -m coverage run --rcfile="$HERE/coverage.ini" -m pytest -q -c "$HERE/pytest.ini" "$HERE/tests"
"$PYTHON" -m coverage report --rcfile="$HERE/coverage.ini"
