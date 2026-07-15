#!/usr/bin/env bash
set -Eeuo pipefail
IFS=$'\n\t'

RUN_DIR="${1:-${RUN_DIR:-}}"
BASE_DIR="${BASE_DIR:-/home/${USER}/data/2025_jason_cell_painting/data}"
BUNDLE_OUT_DIR="${BUNDLE_OUT_DIR:-${BASE_DIR}/review_bundles}"
STAMP="$(date +%Y%m%d_%H%M%S)"

if [[ -z "${RUN_DIR}" ]]; then
  RUN_DIR="$(
    find "${BASE_DIR}" -maxdepth 1 -type d \
      -name 'cpatk_v0_2_37_multidataset_preprocess_first_*' \
      -printf '%T@\t%p\n' 2>/dev/null \
      | sort -nr | awk -F '\t' 'NR==1 {print $2}'
  )"
fi
if [[ -z "${RUN_DIR}" || ! -d "${RUN_DIR}" ]]; then
  echo "ERROR: could not find a CPATK v0.2.37 multi-dataset run directory." >&2
  exit 1
fi

mkdir -p "${BUNDLE_OUT_DIR}"
BUNDLE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/${USER:-cpatk}_cpatk_v037_bundle.XXXXXX")"
DEST="${BUNDLE_ROOT}/$(basename "${RUN_DIR}")"
mkdir -p "${DEST}"
trap 'rm -rf "${BUNDLE_ROOT}"' EXIT

copy_if_present() {
  local src="$1"
  local rel="${src#${RUN_DIR}/}"
  if [[ -e "${src}" ]]; then
    mkdir -p "${DEST}/$(dirname "${rel}")"
    cp -a "${src}" "${DEST}/${rel}"
    printf 'copied\t%s\n' "${rel}" >> "${DEST}/collection_file_manifest.tsv"
  else
    printf 'missing\t%s\n' "${rel}" >> "${DEST}/collection_file_manifest.tsv"
  fi
}

preview_table_if_present() {
  local src="$1"
  local rel="${src#${RUN_DIR}/}"
  if [[ -s "${src}" ]]; then
    local preview_rel="previews/${rel%.gz}.head200.tsv"
    mkdir -p "${DEST}/$(dirname "${preview_rel}")"
    if [[ "${src}" == *.gz ]]; then
      gzip -cd "${src}" | head -200 > "${DEST}/${preview_rel}" || true
    else
      head -200 "${src}" > "${DEST}/${preview_rel}" || true
    fi
    printf 'previewed\t%s\n' "${rel}" >> "${DEST}/collection_file_manifest.tsv"
  fi
}

printf 'action\tpath\n' > "${DEST}/collection_file_manifest.tsv"
{
  printf 'item\tvalue\n'
  printf 'run_dir\t%s\n' "${RUN_DIR}"
  printf 'collection_time\t%s\n' "$(date --iso-8601=seconds)"
  printf 'collector_hostname\t%s\n' "$(hostname)"
  printf 'collector_scheduler\tSlurm\n'
} > "${DEST}/collection_manifest.tsv"

for path in \
  "${RUN_DIR}/run_configuration.tsv" \
  "${RUN_DIR}/runtime_environment.txt" \
  "${RUN_DIR}/slurm_job_details.txt" \
  "${RUN_DIR}/CPATK_multidataset_v0_2_37_production_full_report.html" \
  "${RUN_DIR}/.final_report.done"; do
  copy_if_present "${path}"
done

# Keep report assets so links in the HTML remain usable.
if [[ -d "${RUN_DIR}/report_assets" ]]; then
  cp -a "${RUN_DIR}/report_assets" "${DEST}/report_assets"
  printf 'copied\treport_assets\n' >> "${DEST}/collection_file_manifest.tsv"
fi
if [[ -d "${RUN_DIR}/method_guides" ]]; then
  cp -a "${RUN_DIR}/method_guides" "${DEST}/method_guides"
  printf 'copied\tmethod_guides\n' >> "${DEST}/collection_file_manifest.tsv"
fi

# Small and medium audit/report tables, including PCA/batch/explainability outputs.
find "${RUN_DIR}" -type f \
  \( -name '*.log' -o -name '*summary.tsv' -o -name '*report.tsv' \
     -o -name '*warnings.tsv' -o -name '*provenance.tsv' \
     -o -name '*diagnostic*.tsv' -o -name '*decision*.tsv' \
     -o -name '*audit*.tsv' -o -name '*status.tsv' \
     -o -name 'pca_explained_variance.tsv' \
     -o -name 'metadata_pc_association.tsv' \
     -o -name 'batch_prediction.tsv' \
     -o -name 'pc_metadata_association.tsv' \
     -o -name 'batch_centroid_distances.tsv' \
     -o -name 'feature_presence_matrix.tsv' \
     -o -name 'retained_combined_features.tsv' \
     -o -name 'combine_profile_summary.tsv' \
     -o -name 'contrastive_learning_training_loss.tsv' \
     -o -name 'compound_holdout_validation_selection_report.tsv' \
     -o -name 'query_neighbourhood_summary.tsv' \
     -o -name 'selected_neighbours.tsv' \
     -o -name 'neighbour_selection_audit.tsv' \) \
  -print | sort | while read -r file; do
    copy_if_present "${file}"
  done

# Preview large profile/latent tables without copying them in full.
for path in \
  "${RUN_DIR}/03_combined_preprocessed/combined_profiles.tsv.gz" \
  "${RUN_DIR}/03b_analysis_matrix/aggregated_profiles.tsv.gz" \
  "${RUN_DIR}/03c_latent_replicate_matrix/aggregated_profiles.tsv.gz" \
  "${RUN_DIR}/12_contrastive_learning/contrastive_learning_latent.tsv.gz" \
  "${RUN_DIR}/12_contrastive_learning/contrastive_learning_nearest_neighbours.tsv" \
  "${RUN_DIR}/12_contrastive_learning/compound_holdout_validation_neighbours.tsv"; do
  preview_table_if_present "${path}"
done

# Collect matching Slurm stdout/stderr logs from likely submission locations.
RUN_JOB_ID="$(awk -F '\t' '$1=="slurm_job_id" {print $2}' "${RUN_DIR}/run_configuration.tsv" 2>/dev/null | tail -1 || true)"
mkdir -p "${DEST}/slurm_logs"
if [[ -n "${RUN_JOB_ID}" && "${RUN_JOB_ID}" != "not_set" ]]; then
  find "${BASE_DIR}" "$(pwd)" -maxdepth 4 -type f \
    \( -name "*${RUN_JOB_ID}*.out" -o -name "*${RUN_JOB_ID}*.err" \
       -o -name "slurm-${RUN_JOB_ID}.out" \) \
    -print 2>/dev/null | while read -r log; do
      cp -a "${log}" "${DEST}/slurm_logs/$(basename "${log}")" || true
    done
fi
find "${BASE_DIR}" "$(pwd)" -maxdepth 3 -type f \
  \( -name 'cpatk_multi_cp.*.out' -o -name 'cpatk_multi_cp.*.err' \
     -o -name 'slurm-*.out' \) \
  -printf '%T@\t%p\n' 2>/dev/null | sort -nr | head -20 | cut -f2- \
  | while read -r log; do
      cp -a "${log}" "${DEST}/slurm_logs/$(basename "${log}")" || true
    done

# Inventory the source run so missing collector coverage is obvious.
find "${RUN_DIR}" -type f -printf '%s\t%TY-%Tm-%TdT%TH:%TM:%TS\t%P\n' \
  | sort -k3,3 > "${DEST}/source_run_file_inventory.tsv"

TAR_PATH="${BUNDLE_OUT_DIR}/cpatk_multidataset_v0_2_37_review_bundle_${STAMP}.tar.gz"
tar -czf "${TAR_PATH}" -C "${BUNDLE_ROOT}" "$(basename "${RUN_DIR}")"
echo "Created bundle: ${TAR_PATH}"
