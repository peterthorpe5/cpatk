#!/usr/bin/env bash
# Collect one completed CPATK v0.2.37 malaria or mitotox result directory.
#
# Usage:
#   bash collect_cpatk_v0_2_37_individual_review_bundle.sh \
#     /path/to/cpatk_v0_2_37_<dataset>_fast_<tag> <dataset_name>
#
# Optional environment variables:
#   BUNDLE_OUT_DIR=/path/to/review_bundles
#   BUNDLE_NAME=custom_name
#   PREVIEW_LINES=250
#   MAX_SMALL_FILE_BYTES=20971520
#   INCLUDE_FULL_GZ=0
#   INCLUDE_REPORT_ASSETS=1

set -Eeuo pipefail
IFS=$'\n\t'

RESULT_DIR="${1:-${RESULT_DIR:-}}"
DATASET_NAME="${2:-${DATASET_NAME:-dataset}}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
PREVIEW_LINES="${PREVIEW_LINES:-250}"
MAX_SMALL_FILE_BYTES="${MAX_SMALL_FILE_BYTES:-20971520}"
INCLUDE_FULL_GZ="${INCLUDE_FULL_GZ:-0}"
INCLUDE_REPORT_ASSETS="${INCLUDE_REPORT_ASSETS:-1}"

section() { printf '\n==== %s ====\n\n' "$*"; }
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
warn() { printf 'WARN: %s\n' "$*" >&2; }

[[ -n "${RESULT_DIR}" ]] || fail "A result directory is required."
[[ -d "${RESULT_DIR}" ]] || fail "Result directory does not exist: ${RESULT_DIR}"
RESULT_DIR="$(cd "${RESULT_DIR}" && pwd)"
DATASET_NAME="$(printf '%s' "${DATASET_NAME}" | tr -cs 'A-Za-z0-9_.-' '_')"
DEFAULT_OUT_DIR="$(dirname "$(dirname "${RESULT_DIR}")")/review_bundles"
BUNDLE_OUT_DIR="${BUNDLE_OUT_DIR:-${DEFAULT_OUT_DIR}}"
BUNDLE_NAME="${BUNDLE_NAME:-cpatk_v0_2_37_${DATASET_NAME}_review_bundle_${RUN_TAG}}"
mkdir -p "${BUNDLE_OUT_DIR}"
BUNDLE_OUT_DIR="$(cd "${BUNDLE_OUT_DIR}" && pwd)"
BUNDLE_DIR="${BUNDLE_OUT_DIR}/${BUNDLE_NAME}"
BUNDLE_TAR="${BUNDLE_OUT_DIR}/${BUNDLE_NAME}.tar.gz"
[[ ! -e "${BUNDLE_DIR}" && ! -e "${BUNDLE_TAR}" ]] || fail "Bundle already exists: ${BUNDLE_NAME}"
mkdir -p "${BUNDLE_DIR}/${DATASET_NAME}"
COPY_LOG="${BUNDLE_DIR}/collector_copy_log.tsv"
MISSING_LOG="${BUNDLE_DIR}/collector_missing_expected_files.tsv"
printf 'status\tsource_path\tbundle_relative_path\n' > "${COPY_LOG}"
printf 'status\tsource_path\tbundle_relative_path\n' > "${MISSING_LOG}"

copy_file() {
  local source_file="$1" target_rel="$2" target_file="${BUNDLE_DIR}/${target_rel}"
  if [[ -f "${source_file}" && -s "${source_file}" ]]; then
    mkdir -p "$(dirname "${target_file}")"
    cp -Lp "${source_file}" "${target_file}"
    printf 'copied\t%s\t%s\n' "${source_file}" "${target_rel}" >> "${COPY_LOG}"
  else
    printf 'missing_or_empty\t%s\t%s\n' "${source_file}" "${target_rel}" >> "${MISSING_LOG}"
  fi
}

preview_gz() {
  local source_file="$1" target_rel="$2" target_file="${BUNDLE_DIR}/${target_rel}"
  [[ -f "${source_file}" && -s "${source_file}" ]] || return 0
  mkdir -p "$(dirname "${target_file}")"
  python - "${source_file}" "${target_file}" "${PREVIEW_LINES}" <<'PY'
"""Write a bounded preview from a gzip-compressed text table."""
from __future__ import annotations
import gzip
import sys
from pathlib import Path
source, target = Path(sys.argv[1]), Path(sys.argv[2])
limit = int(sys.argv[3])
with gzip.open(source, "rt", encoding="utf-8", errors="replace") as handle:
    with target.open("w", encoding="utf-8") as output:
        for index, line in enumerate(handle):
            if index >= limit:
                break
            output.write(line)
PY
  printf 'previewed_gz\t%s\t%s\n' "${source_file}" "${target_rel}" >> "${COPY_LOG}"
}

preview_text() {
  local source_file="$1" target_rel="$2" target_file="${BUNDLE_DIR}/${target_rel}"
  [[ -f "${source_file}" && -s "${source_file}" ]] || return 0
  mkdir -p "$(dirname "${target_file}")"
  head -n "${PREVIEW_LINES}" "${source_file}" > "${target_file}"
  printf 'previewed_text\t%s\t%s\n' "${source_file}" "${target_rel}" >> "${COPY_LOG}"
}

is_review_file() {
  case "${1,,}" in
    *.tsv|*.csv|*.xlsx|*.json|*.yaml|*.yml|*.log|*.txt|*.html|*.md|*.png|*.svg|*.pdf|*.css|*.js|*.jpg|*.jpeg|*.webp) return 0 ;;
    *) return 1 ;;
  esac
}

is_large_table() {
  case "${1,,}" in
    preprocessed.tsv|merged_profiles.tsv|combined_profiles.tsv|contrastive_learning_latent.tsv|contrastive_learning_neighbours.tsv|contrastive_learning_validation_to_train_neighbours.tsv|nearest_neighbours.tsv|selected_neighbours.tsv) return 0 ;;
    *) return 1 ;;
  esac
}

section "Collect CPATK v0.2.37 ${DATASET_NAME} review outputs"
printf 'Result directory: %s\nBundle: %s\n' "${RESULT_DIR}" "${BUNDLE_TAR}"
{
  printf 'item\tvalue\n'
  printf 'collector_version\tcpatk_v0_2_37_individual_collector_v1\n'
  printf 'dataset\t%s\n' "${DATASET_NAME}"
  printf 'result_dir\t%s\n' "${RESULT_DIR}"
  printf 'collection_time\t%s\n' "$(date -Is)"
  printf 'hostname\t%s\n' "$(hostname 2>/dev/null || printf unknown)"
} > "${BUNDLE_DIR}/collector_summary.tsv"

while IFS= read -r source_file; do
  if [[ "${INCLUDE_REPORT_ASSETS}" != "1" && "${source_file}" == "${RESULT_DIR}/report_assets/"* ]]; then
    continue
  fi
  relative_path="${source_file#${RESULT_DIR}/}"
  target_rel="${DATASET_NAME}/${relative_path}"
  base_name="$(basename "${source_file}")"
  if [[ "${source_file}" == *.tsv.gz || "${source_file}" == *.csv.gz ]]; then
    if [[ "${INCLUDE_FULL_GZ}" == "1" ]]; then
      copy_file "${source_file}" "${target_rel}"
    else
      preview_gz "${source_file}" "${target_rel%.gz}.preview.tsv"
    fi
    continue
  fi
  is_review_file "${source_file}" || continue
  size_bytes="$(stat -c '%s' "${source_file}" 2>/dev/null || printf 0)"
  if is_large_table "${base_name}" && [[ "${size_bytes}" -gt "${MAX_SMALL_FILE_BYTES}" ]]; then
    preview_text "${source_file}" "${target_rel}.preview.tsv"
  elif [[ "${size_bytes}" -le "${MAX_SMALL_FILE_BYTES}" ]]; then
    copy_file "${source_file}" "${target_rel}"
  else
    printf 'skipped_large\t%s\t%s\n' "${source_file}" "${target_rel}" >> "${MISSING_LOG}"
  fi
done < <(find "${RESULT_DIR}" -maxdepth 6 -type f -print | sort)

(
  cd "${RESULT_DIR}"
  printf 'relative_path\tsize_bytes\tmodified_time\n'
  find . -maxdepth 6 -type f -printf '%P\t%s\t%TY-%Tm-%TdT%TH:%TM:%TS\n' | sort
) > "${BUNDLE_DIR}/${DATASET_NAME}/source_file_inventory.tsv"

ESSENTIAL=(
  run_configuration.tsv
  normalisation_strategy_comparison.tsv
  12_contrastive_learning/contrastive_learning_run_status.tsv
  12_contrastive_learning/contrastive_learning_training_summary.tsv
  12_contrastive_learning/contrastive_learning_validation_to_train_summary.tsv
  12_contrastive_learning/compound_holdout_validation_summary.tsv
)
for relative_file in "${ESSENTIAL[@]}"; do
  [[ -s "${RESULT_DIR}/${relative_file}" ]] || printf 'missing_expected_result\t%s\t%s\n' "${RESULT_DIR}/${relative_file}" "${DATASET_NAME}/${relative_file}" >> "${MISSING_LOG}"
done

if command -v squeue >/dev/null 2>&1; then
  squeue -u "${USER}" > "${BUNDLE_DIR}/slurm_squeue_user.txt" 2>&1 || true
fi
if command -v sacct >/dev/null 2>&1; then
  sacct -u "${USER}" --starttime "$(date -d '30 days ago' +%F)" \
    --format=JobID,JobName,Partition,Account,State,Elapsed,Timelimit,AllocCPUS,ReqMem,NodeList \
    > "${BUNDLE_DIR}/slurm_sacct_recent.txt" 2>&1 || true
fi

(
  cd "${BUNDLE_DIR}"
  printf 'relative_path\tsize_bytes\n'
  find . -type f -printf '%P\t%s\n' | sort
) > "${BUNDLE_DIR}/bundle_file_manifest.tsv"

section "Compress review bundle"
(
  cd "${BUNDLE_OUT_DIR}"
  tar -czf "${BUNDLE_TAR}" "${BUNDLE_NAME}"
)
sha256sum "${BUNDLE_TAR}" > "${BUNDLE_TAR}.sha256"
ls -lh "${BUNDLE_TAR}" "${BUNDLE_TAR}.sha256"
printf 'Review bundle created: %s\n' "${BUNDLE_TAR}"
