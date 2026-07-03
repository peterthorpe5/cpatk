#!/usr/bin/env bash
set -Eeuo pipefail
IFS=$'\n\t'

OUT_DIR="${1:-${MULTI_OUT_DIR:-${OUT_DIR:-}}}"
if [[ -z "${OUT_DIR}" ]]; then
  echo "Usage: bash collect_cpatk_multidataset_review_bundle_v0_2_33.sh /path/to/cpatk_v0_2_33_multidataset_<run_tag>" >&2
  echo "or set MULTI_OUT_DIR=/path/to/output" >&2
  exit 1
fi
if [[ ! -d "${OUT_DIR}" ]]; then
  echo "ERROR: output directory not found: ${OUT_DIR}" >&2
  exit 1
fi

BUNDLE_OUT_DIR="${BUNDLE_OUT_DIR:-$(pwd)}"
RUN_ID="$(basename "${OUT_DIR}")"
STAMP="$(date +%Y%m%d_%H%M%S)"
WORK_DIR="${BUNDLE_OUT_DIR}/cpatk_multidataset_v0_2_33_review_bundle_${STAMP}"
BUNDLE="${BUNDLE_OUT_DIR}/cpatk_multidataset_v0_2_33_review_bundle_${STAMP}.tar.gz"
mkdir -p "${WORK_DIR}"

MANIFEST="${WORK_DIR}/collection_manifest.tsv"
MISSING="${WORK_DIR}/missing_files.tsv"
printf 'status\tsource\tdestination\n' > "${MANIFEST}"
printf 'missing_path\n' > "${MISSING}"

copy_file() {
  local src="$1"
  local dest_rel="$2"
  if [[ -s "${src}" ]]; then
    mkdir -p "$(dirname "${WORK_DIR}/${dest_rel}")"
    cp "${src}" "${WORK_DIR}/${dest_rel}"
    printf 'copied\t%s\t%s\n' "${src}" "${dest_rel}" >> "${MANIFEST}"
  else
    printf '%s\n' "${src}" >> "${MISSING}"
  fi
}

copy_dir_glob() {
  local pattern="$1"
  local dest_dir="$2"
  shopt -s nullglob
  local matched=0
  for src in ${pattern}; do
    [[ -f "${src}" ]] || continue
    matched=1
    copy_file "${src}" "${dest_dir}/$(basename "${src}")"
  done
  shopt -u nullglob
  if [[ "${matched}" -eq 0 ]]; then
    printf '%s\n' "${pattern}" >> "${MISSING}"
  fi
}

preview_gz() {
  local src="$1"
  local dest_rel="$2"
  local n="${3:-200}"
  if [[ -s "${src}" ]]; then
    mkdir -p "$(dirname "${WORK_DIR}/${dest_rel}")"
    gzip -cd "${src}" | head -n "${n}" > "${WORK_DIR}/${dest_rel}"
    printf 'preview\t%s\t%s\n' "${src}" "${dest_rel}" >> "${MANIFEST}"
  else
    printf '%s\n' "${src}" >> "${MISSING}"
  fi
}

# Top-level and final report.
copy_file "${OUT_DIR}/run_configuration.tsv" "run_configuration.tsv"
copy_file "${OUT_DIR}/CPATK_multidataset_v0_2_33_full_report.html" "CPATK_multidataset_v0_2_33_full_report.html"
copy_file "${OUT_DIR}/00_inputs/cpatk_multidataset_manifest.tsv" "00_inputs/cpatk_multidataset_manifest.tsv"
copy_file "${OUT_DIR}/00_inputs/cpatk_multidataset_master_metadata.tsv" "00_inputs/cpatk_multidataset_master_metadata.tsv"

# Metadata and per-dataset build summaries.
copy_dir_glob "${OUT_DIR}/00_metadata_validation/*.tsv" "00_metadata_validation"
copy_dir_glob "${OUT_DIR}/01_profile_build/*/profile_build_summary.tsv" "01_profile_build_summaries"
copy_dir_glob "${OUT_DIR}/01_profile_build/*/metadata_merge_report.tsv" "01_profile_build_metadata_merge"
copy_dir_glob "${OUT_DIR}/01_profile_build/*/object_key_propagation_report.tsv" "01_profile_build_object_key_propagation"
copy_dir_glob "${OUT_DIR}/01_profile_build/*/object_aggregation_report.tsv" "01_profile_build_object_aggregation"
copy_dir_glob "${OUT_DIR}/01_profile_build/*/dataset_build_configuration.tsv" "01_profile_build_dataset_configs"

# Combine and preprocessing summaries.
copy_dir_glob "${OUT_DIR}/02_combined_profiles/*.tsv" "02_combined_profiles"
preview_gz "${OUT_DIR}/02_combined_profiles/combined_profiles.tsv.gz" "02_combined_profiles/combined_profiles.preview.tsv" 100
copy_dir_glob "${OUT_DIR}/03_preprocess_strategy_comparison/*.tsv" "03_preprocess_strategy_comparison"
copy_dir_glob "${OUT_DIR}/03_preprocess_strategy_comparison/*/*.tsv" "03_preprocess_strategy_comparison/by_strategy"
copy_dir_glob "${OUT_DIR}/03b_analysis_matrix/*.tsv" "03b_analysis_matrix"
preview_gz "${OUT_DIR}/03b_analysis_matrix/compound_source_median_profiles.tsv.gz" "03b_analysis_matrix/compound_source_median_profiles.preview.tsv" 100

# Downstream summaries.
copy_dir_glob "${OUT_DIR}/04_classical/*.tsv" "04_classical"
copy_dir_glob "${OUT_DIR}/05_visualisation/*.tsv" "05_visualisation"
copy_dir_glob "${OUT_DIR}/06_stability/*.tsv" "06_stability"
copy_dir_glob "${OUT_DIR}/07_batch/*.tsv" "07_batch"
copy_dir_glob "${OUT_DIR}/08_neighbours/*.tsv" "08_neighbours"
copy_dir_glob "${OUT_DIR}/09_moa/*.tsv" "09_moa"
copy_dir_glob "${OUT_DIR}/10_ml/*.tsv" "10_ml"
copy_dir_glob "${OUT_DIR}/11_explain/*.tsv" "11_explain"

# Latent outputs. Keep summaries, not full latent table unless requested.
copy_dir_glob "${OUT_DIR}/12_latent_datasets/*.tsv" "12_latent_datasets"
copy_dir_glob "${OUT_DIR}/12_clipn/*.tsv" "12_clipn"
copy_dir_glob "${OUT_DIR}/12_clipn/*.xlsx" "12_clipn"
preview_gz "${OUT_DIR}/12_clipn/clipn_latent.tsv.gz" "12_clipn/clipn_latent.preview.tsv" 200
copy_dir_glob "${OUT_DIR}/13_clipn_latent_moa/*.tsv" "13_clipn_latent_moa"

if [[ "${INCLUDE_FULL_GZ:-0}" == "1" ]]; then
  copy_dir_glob "${OUT_DIR}/12_clipn/*.tsv.gz" "12_clipn/full_gz"
  copy_dir_glob "${OUT_DIR}/04_classical/*.tsv.gz" "04_classical/full_gz"
fi

# Logs around the output location and current directory.
copy_dir_glob "$(dirname "${OUT_DIR}")/cpatk_multi_cp.o*" "logs"
copy_dir_glob "$(pwd)/cpatk_multi_cp.o*" "logs"

# Inventory helps when paths differ.
find "${OUT_DIR}" -maxdepth 3 -type f -printf '%TY-%Tm-%Td %TH:%TM\t%s\t%p\n' | sort > "${WORK_DIR}/output_inventory.tsv"

(
  cd "${BUNDLE_OUT_DIR}"
  tar -czf "${BUNDLE}" "$(basename "${WORK_DIR}")"
)

echo "Wrote bundle: ${BUNDLE}"
echo "Collection manifest: ${WORK_DIR}/collection_manifest.tsv"
echo "Missing-file report: ${WORK_DIR}/missing_files.tsv"
