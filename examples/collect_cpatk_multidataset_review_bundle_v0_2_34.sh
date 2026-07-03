#!/usr/bin/env bash
set -Eeuo pipefail
IFS=$'\n\t'

RUN_DIR="${1:-${RUN_DIR:-}}"
BASE_DIR="${BASE_DIR:-/home/${USER}/data/2025_jason_cell_painting/data}"
BUNDLE_OUT_DIR="${BUNDLE_OUT_DIR:-${BASE_DIR}/review_bundles}"
STAMP="$(date +%Y%m%d_%H%M%S)"

if [[ -z "${RUN_DIR}" ]]; then
  RUN_DIR="$(find "${BASE_DIR}" -maxdepth 1 -type d -name 'cpatk_v0_2_34_multidataset_preprocess_first_*' -printf '%T@\t%p\n' | sort -nr | awk -F '\t' 'NR==1 {print $2}')"
fi

if [[ -z "${RUN_DIR}" || ! -d "${RUN_DIR}" ]]; then
  echo "ERROR: could not find a v0.2.34 multi-dataset preprocess-first run directory." >&2
  exit 1
fi

mkdir -p "${BUNDLE_OUT_DIR}"
BUNDLE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/${USER:-cpatk}_cpatk_v034_multi_bundle.XXXXXX")"
DEST="${BUNDLE_ROOT}/$(basename "${RUN_DIR}")"
mkdir -p "${DEST}"

copy_if_present() {
  local src="$1"
  local rel="${src#${RUN_DIR}/}"
  if [[ -e "${src}" ]]; then
    mkdir -p "${DEST}/$(dirname "${rel}")"
    cp -a "${src}" "${DEST}/${rel}"
  fi
}

preview_table_if_present() {
  local src="$1"
  local rel="${src#${RUN_DIR}/}"
  if [[ -s "${src}" ]]; then
    mkdir -p "${DEST}/previews/$(dirname "${rel}")"
    if [[ "${src}" == *.gz ]]; then
      gzip -cd "${src}" | head -200 > "${DEST}/previews/${rel%.gz}.head200.tsv" || true
    else
      head -200 "${src}" > "${DEST}/previews/${rel}.head200.tsv" || true
    fi
  fi
}

{
  echo -e "item\tvalue"
  echo -e "run_dir\t${RUN_DIR}"
  echo -e "collection_time\t$(date -Is)"
  echo -e "hostname\t$(hostname)"
} > "${DEST}/collection_manifest.tsv"

# Top-level files and reports.
for path in \
  "${RUN_DIR}/run_configuration.tsv" \
  "${RUN_DIR}/CPATK_multidataset_v0_2_34_preprocess_first_full_report.html" \
  "${RUN_DIR}/.final_report.done"; do
  copy_if_present "${path}"
done

# Logs, summaries and key small tables.
find "${RUN_DIR}" -type f \
  \( -name '*.log' -o -name '*summary.tsv' -o -name '*report.tsv' -o -name '*warnings.tsv' \
     -o -name '*provenance.tsv' -o -name '*diagnostic*.tsv' -o -name '*decision*.tsv' \
     -o -name 'feature_presence_matrix.tsv' -o -name 'retained_combined_features.tsv' \
     -o -name 'combine_profile_summary.tsv' -o -name 'analysis_matrix_summary.tsv' \
     -o -name 'clipn_training_loss.tsv' -o -name 'clipn_run_status.tsv' \) \
  -print | sort | while read -r file; do
    copy_if_present "${file}"
  done

# Preview large matrices without copying the full data.
for path in \
  "${RUN_DIR}/03_combined_preprocessed/combined_profiles.tsv.gz" \
  "${RUN_DIR}/03b_analysis_matrix/compound_source_median_profiles.tsv.gz" \
  "${RUN_DIR}/12_clipn/clipn_latent.tsv.gz"; do
  preview_table_if_present "${path}"
done

# Include qsub logs from likely locations.
find "${BASE_DIR}" "$(pwd)" -maxdepth 2 -type f \
  \( -name 'cpatk_multi_cp.o*' -o -name '*cpatk*multi*.o*' -o -name '*multidataset*.o*' \) \
  -printf '%T@\t%p\n' 2>/dev/null | sort -nr | head -20 | cut -f2- | while read -r log; do
    mkdir -p "${DEST}/qsub_logs"
    cp -a "${log}" "${DEST}/qsub_logs/$(basename "${log}")" || true
  done

TAR_PATH="${BUNDLE_OUT_DIR}/cpatk_multidataset_v0_2_34_review_bundle_${STAMP}.tar.gz"
tar -czf "${TAR_PATH}" -C "${BUNDLE_ROOT}" "$(basename "${RUN_DIR}")"
rm -rf "${BUNDLE_ROOT}"
echo "Created bundle: ${TAR_PATH}"
