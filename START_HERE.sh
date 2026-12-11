#!/usr/bin/env bash
# Run a complete example, or use --config /path/to/project.json for your own assay.
set -euo pipefail

config=""
design="dose_series"
seed=42
destination=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config|--design|--seed|--output-dir)
      [[ $# -ge 2 && "$2" != --* ]] || { echo "Missing value for $1" >&2; exit 2; }
      case "$1" in
        --config) config="$2" ;;
        --design) design="$2" ;;
        --seed) seed="$2" ;;
        --output-dir) destination="$2" ;;
      esac
      shift 2 ;;
    --help|-h)
      echo "Usage: bash START_HERE.sh [--output-dir NEW_DIR] [--config FILE | --design NAME --seed INT]"
      exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
command -v cpatk-run >/dev/null || { echo 'Install the package first: python -m pip install -e .' >&2; exit 1; }
if [[ -n "$config" && ! -f "$config" ]]; then echo "Missing configuration: $config" >&2; exit 2; fi
if [[ -z "$destination" ]]; then
  mkdir -p runs
  destination="$(mktemp -d "runs/cpatk_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
else
  mkdir -p "$(dirname "$destination")"
  mkdir "$destination"
fi
export MPLBACKEND=Agg
if [[ -z "$config" ]]; then
  cpatk-generate-assay --design "$design" --seed "$seed" --output-dir "$destination/data"
  config="$destination/data/project.json"
fi
cpatk-run --config "$config" --output-dir "$destination/analysis"
echo "Open $destination/analysis/index.html"
