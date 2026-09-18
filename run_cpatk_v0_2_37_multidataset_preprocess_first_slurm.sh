#!/usr/bin/env bash
#SBATCH --job-name=cpatk_multi_cp
#SBATCH --output=cpatk_multi_cp.%j.out
#SBATCH --error=cpatk_multi_cp.%j.err
#SBATCH --account=barton
#SBATCH --partition=general
#SBATCH --qos=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=3-00:00:00
#SBATCH --gpus=a40:1

# CPATK v0.2.37 production multi-dataset Slurm stress test.
#
# This workflow builds profiles per export, preprocesses each source before
# combining shared features, creates separate classical and replicate-preserving
# latent matrices, and writes defensive numerical, replicate and holdout audits.
# University of Dundee Slurm allocation: barton account, general partition, normal QoS.

set -Eeuo pipefail
IFS=$'\n\t'

############################################
# User-editable configuration
############################################

INPUT_CONFIG_DIR="${INPUT_CONFIG_DIR:-${PWD}}"
MANIFEST="${MANIFEST:-${INPUT_CONFIG_DIR}/cpatk_multidataset_manifest.tsv}"
MASTER_METADATA="${MASTER_METADATA:-${INPUT_CONFIG_DIR}/cpatk_multidataset_master_metadata.tsv}"

RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
PROJECT_OUT_DIR="${PROJECT_OUT_DIR:-${OUT_DIR:-/home/${USER}/data/2025_jason_cell_painting/data/cpatk_v0_2_37_multidataset_preprocess_first_${RUN_TAG}}}"
OUT_DIR="${PROJECT_OUT_DIR}"

THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-16}}"
LOG_LEVEL="${LOG_LEVEL:-INFO}"
FORCE_RERUN="${FORCE_RERUN:-0}"
ALLOW_OPTIONAL_FAILURES="${ALLOW_OPTIONAL_FAILURES:-1}"

USE_LOCAL_SCRATCH="${USE_LOCAL_SCRATCH:-1}"
COPY_EACH_RAW_TO_SCRATCH="${COPY_EACH_RAW_TO_SCRATCH:-1}"
COPY_BACK_ON_EXIT="${COPY_BACK_ON_EXIT:-1}"
KEEP_SCRATCH="${KEEP_SCRATCH:-0}"
SCRATCH_ROOT="${SCRATCH_ROOT:-${SLURM_TMPDIR:-${TMPDIR:-/tmp/${USER:-cpatk}}}}"
WORK_ROOT=""
WORK_OUT_DIR=""

STAGE_COMMON_COMPARTMENTS_ONLY="${STAGE_COMMON_COMPARTMENTS_ONLY:-1}"
NORMALISE_AROSOME_TO_ACROSOME="${NORMALISE_AROSOME_TO_ACROSOME:-1}"

RUN_METADATA="${RUN_METADATA:-1}"
RUN_PROFILE_BUILD="${RUN_PROFILE_BUILD:-1}"
RUN_PER_SOURCE_PREPROCESS="${RUN_PER_SOURCE_PREPROCESS:-1}"
RUN_COMBINE_PREPROCESSED="${RUN_COMBINE_PREPROCESSED:-1}"
RUN_ANALYSIS_SUMMARY_MATRIX="${RUN_ANALYSIS_SUMMARY_MATRIX:-1}"
RUN_CLASSICAL="${RUN_CLASSICAL:-1}"
RUN_VISUALISE="${RUN_VISUALISE:-1}"
RUN_STABILITY="${RUN_STABILITY:-1}"
RUN_BATCH="${RUN_BATCH:-1}"
RUN_NEIGHBOURS="${RUN_NEIGHBOURS:-1}"
RUN_MOA="${RUN_MOA:-1}"
RUN_ML="${RUN_ML:-0}"
RUN_EXPLAIN="${RUN_EXPLAIN:-1}"
RUN_LATENT="${RUN_LATENT:-1}"
RUN_LATENT_MOA="${RUN_LATENT_MOA:-1}"
RUN_FINAL_REPORT="${RUN_FINAL_REPORT:-1}"

# Preprocess-first controls.
PREPROCESSED_FEATURE_JOIN="${PREPROCESSED_FEATURE_JOIN:-intersection}"
PER_SOURCE_PREPROCESS_STRATEGY_NAME="${PER_SOURCE_PREPROCESS_STRATEGY_NAME:-dmso_robust_z_by_plate}"
REFERENCE_MINIMUM_SCALE_ABSOLUTE="${REFERENCE_MINIMUM_SCALE_ABSOLUTE:-0.000001}"
REFERENCE_MINIMUM_SCALE_FRACTION="${REFERENCE_MINIMUM_SCALE_FRACTION:-0.001}"
REFERENCE_SCALE_FLOOR_POLICY="${REFERENCE_SCALE_FLOOR_POLICY:-clip}"
REFERENCE_NORMALISED_VALUE_CLIP="${REFERENCE_NORMALISED_VALUE_CLIP:-50}"
REPLICATE_EXCLUDED_GROUP_VALUES="${REPLICATE_EXCLUDED_GROUP_VALUES:-empty,blank,missing,none,na,nan}"
REPLICATE_MAX_PAIRS_PER_GROUP="${REPLICATE_MAX_PAIRS_PER_GROUP:-10000}"
PCA_DOMINANCE_WARNING_THRESHOLD="${PCA_DOMINANCE_WARNING_THRESHOLD:-0.90}"

# Latent embedding settings.
LATENT_BACKEND_MODULE="${LATENT_BACKEND_MODULE:-cpatk_contrastive}"
LATENT_POSITIVE_COLUMN="${LATENT_POSITIVE_COLUMN:-cpd_id}"
RUN_COMPOUND_HOLDOUT_VALIDATION="${RUN_COMPOUND_HOLDOUT_VALIDATION:-1}"
COMPOUND_HOLDOUT_FRACTION="${COMPOUND_HOLDOUT_FRACTION:-0.20}"
COMPOUND_HOLDOUT_REPEATS="${COMPOUND_HOLDOUT_REPEATS:-3}"
COMPOUND_HOLDOUT_MIN_PROFILES="${COMPOUND_HOLDOUT_MIN_PROFILES:-4}"
COMPOUND_HOLDOUT_MAX_PROFILES_PER_GROUP="${COMPOUND_HOLDOUT_MAX_PROFILES_PER_GROUP:-250}"
COMPOUND_HOLDOUT_EXCLUDED_VALUES="${COMPOUND_HOLDOUT_EXCLUDED_VALUES:-DMSO,empty,blank,missing,none,na,nan,control,negative_control,vehicle}"
NATIVE_DOMAIN_COLUMN="${NATIVE_DOMAIN_COLUMN:-Dataset}"
NATIVE_CROSS_DOMAIN_POSITIVE_FRACTION="${NATIVE_CROSS_DOMAIN_POSITIVE_FRACTION:-1.0}"
NATIVE_LEARNING_RATE="${NATIVE_LEARNING_RATE:-0.001}"
NATIVE_FEATURE_DROPOUT_FRACTION="${NATIVE_FEATURE_DROPOUT_FRACTION:-0.0}"
NATIVE_GAUSSIAN_NOISE_STD="${NATIVE_GAUSSIAN_NOISE_STD:-0.0}"
NATIVE_IGNORE_POSITIVE_VALUES="${NATIVE_IGNORE_POSITIVE_VALUES:-empty,blank,missing,none,na,nan}"
CONTRASTIVE_LATENT_DIM="${CONTRASTIVE_LATENT_DIM:-10}"
CONTRASTIVE_EPOCHS="${CONTRASTIVE_EPOCHS:-120}"
CONTRASTIVE_EARLY_STOPPING="${CONTRASTIVE_EARLY_STOPPING:-1}"
CONTRASTIVE_PATIENCE="${CONTRASTIVE_PATIENCE:-20}"
CONTRASTIVE_MIN_DELTA="${CONTRASTIVE_MIN_DELTA:-0.0001}"
CONTRASTIVE_EPOCH_CHUNK_SIZE="${CONTRASTIVE_EPOCH_CHUNK_SIZE:-10}"
CONTRASTIVE_VALIDATION_FRACTION="${CONTRASTIVE_VALIDATION_FRACTION:-0.15}"
CONTRASTIVE_ALLOW_PCA_FALLBACK="${CONTRASTIVE_ALLOW_PCA_FALLBACK:-0}"
LATENT_ZERO_POLICY="${LATENT_ZERO_POLICY:-keep}"

PROTECTED_FEATURES="${PROTECTED_FEATURES:-}"
PROTECTED_FEATURES_FILE="${PROTECTED_FEATURES_FILE:-}"

N_CLUSTERS="${N_CLUSTERS:-12}"
N_NEIGHBOURS="${N_NEIGHBOURS:-15}"
STABILITY_BOOTSTRAPS="${STABILITY_BOOTSTRAPS:-20}"
STABILITY_PERMUTATIONS="${STABILITY_PERMUTATIONS:-20}"
MOA_BOOTSTRAPS="${MOA_BOOTSTRAPS:-20}"
MOA_PERMUTATIONS="${MOA_PERMUTATIONS:-100}"
ML_CV_SPLITS="${ML_CV_SPLITS:-3}"

METADATA_COLUMNS="${METADATA_COLUMNS:-Metadata_Profile_Source,Metadata_Plate,ImageNumber,Metadata_Well,Metadata_Assay_Family,Metadata_Input_Group,Metadata_Source_Dataset,Metadata_Batch,Metadata_Compound,cpd_id,cpd_type,Library,compound_name,Metadata_Concentration}"
ID_COLUMN="${ID_COLUMN:-Metadata_Compound}"
REFERENCE_COLUMN="${REFERENCE_COLUMN:-cpd_type}"
REFERENCE_VALUES="${REFERENCE_VALUES:-DMSO}"
REFERENCE_GROUP_COLUMNS="${REFERENCE_GROUP_COLUMNS:-Metadata_Plate}"
REPLICATE_GROUP_COLUMNS="${REPLICATE_GROUP_COLUMNS:-Metadata_Compound}"
BATCH_COLUMN="${BATCH_COLUMN:-Metadata_Profile_Source}"
BATCH_REPORT_COLUMNS="${BATCH_REPORT_COLUMNS:-Metadata_Profile_Source,Metadata_Assay_Family,Metadata_Plate,cpd_type,Library}"
BATCH_PROTECT_COLUMNS="${BATCH_PROTECT_COLUMNS:-Metadata_Compound,cpd_type,Library}"
QUERY_IDS="${QUERY_IDS:-DMSO,A23187,Tafenoquine,DDD02443214,CCCP,Rotenone,Oligomycine,Antimycine,Disulfiram}"
ANALYSIS_GROUP_COLUMNS="${ANALYSIS_GROUP_COLUMNS:-Metadata_Profile_Source,Metadata_Compound,cpd_id,cpd_type,Library,compound_name,Metadata_Concentration}"
LATENT_GROUP_COLUMNS="${LATENT_GROUP_COLUMNS:-Metadata_Profile_Source,Metadata_Plate,Metadata_Well,Metadata_Compound,cpd_id}"
LATENT_PRESERVE_METADATA_COLUMNS="${LATENT_PRESERVE_METADATA_COLUMNS:-cpd_type,Library,compound_name,Metadata_Concentration,Metadata_Assay_Family,Metadata_Source_Dataset,Metadata_Batch}"

############################################
# Optional environment setup
############################################

activate_conda_environment() {
  local environment_name="$1"
  local conda_base=""
  local conda_sh="${CPATK_CONDA_SH:-}"
  local candidate=""
  local -a candidates=()
  [[ -n "${environment_name}" ]] || return 0

  if [[ "$(type -t conda || true)" == "function" ]]; then
    conda activate "${environment_name}"
    return 0
  fi
  if [[ -n "${conda_sh}" && ! -f "${conda_sh}" ]]; then
    echo "ERROR: CPATK_CONDA_SH is not a file: ${conda_sh}" >&2
    return 1
  fi
  if [[ -z "${conda_sh}" && -n "${CONDA_EXE:-}" ]]; then
    candidates+=("${CONDA_EXE%/bin/conda}/etc/profile.d/conda.sh")
  fi
  candidates+=(
    "${HOME}/miniforge3/etc/profile.d/conda.sh"
    "${HOME}/mambaforge/etc/profile.d/conda.sh"
    "${HOME}/miniconda3/etc/profile.d/conda.sh"
    "${HOME}/anaconda3/etc/profile.d/conda.sh"
    "${HOME}/conda/etc/profile.d/conda.sh"
  )
  if [[ -z "${conda_sh}" ]]; then
    for candidate in "${candidates[@]}"; do
      if [[ -f "${candidate}" ]]; then
        conda_sh="${candidate}"
        break
      fi
    done
  fi
  if [[ -z "${conda_sh}" ]] && command -v conda >/dev/null 2>&1; then
    conda_base="$(conda info --base 2>/dev/null || true)"
    if [[ -f "${conda_base}/etc/profile.d/conda.sh" ]]; then
      conda_sh="${conda_base}/etc/profile.d/conda.sh"
    fi
  fi
  if [[ -z "${conda_sh}" ]]; then
    echo "ERROR: conda.sh was not found. Set CPATK_CONDA_SH explicitly." >&2
    return 1
  fi
  # shellcheck source=/dev/null
  source "${conda_sh}"
  conda activate "${environment_name}"
}

activate_conda_environment "${CONDA_ENV_NAME:-}"

if [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
  if [[ -s "${CONDA_PREFIX}/lib/libstdc++.so.6" ]]; then
    export LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"
  fi
fi

if [[ -n "${CPATK_SOURCE_DIR:-}" ]]; then
  python -m pip install -e "${CPATK_SOURCE_DIR}"
fi

export OMP_NUM_THREADS="${THREADS}"
export OPENBLAS_NUM_THREADS="${THREADS}"
export MKL_NUM_THREADS="${THREADS}"
export NUMEXPR_NUM_THREADS="${THREADS}"
export VECLIB_MAXIMUM_THREADS="${THREADS}"
export BLIS_NUM_THREADS="${THREADS}"
export POLARS_MAX_THREADS="${THREADS}"

############################################
# Helpers
############################################

section() { printf '\n==== %s ====\n\n' "$*"; }

run() {
  printf '+ '; printf '%q ' "$@"; printf '\n'
  "$@"
}

run_soft() {
  set +e
  printf '+ '; printf '%q ' "$@"; printf '\n'
  "$@"
  local status=$?
  set -e
  if [[ "${status}" -ne 0 ]]; then
    if [[ "${ALLOW_OPTIONAL_FAILURES}" == "1" ]]; then
      echo "WARN: optional command failed with status ${status}; continuing." >&2
      return 0
    fi
    return "${status}"
  fi
}

run_step() {
  local sentinel="$1"; shift
  if [[ -s "${sentinel}" && "${FORCE_RERUN}" != "1" ]]; then
    echo "Skipping completed step: ${sentinel}"
    return 0
  fi
  mkdir -p "$(dirname "${sentinel}")"
  run "$@"
  date > "${sentinel}"
}

run_soft_step() {
  local sentinel="$1"; shift
  if [[ -s "${sentinel}" && "${FORCE_RERUN}" != "1" ]]; then
    echo "Skipping completed optional step: ${sentinel}"
    return 0
  fi
  mkdir -p "$(dirname "${sentinel}")"
  run_soft "$@"
  date > "${sentinel}"
}

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "ERROR: required command not found: $1" >&2
    exit 1
  fi
}

safe_label() { printf '%s' "$1" | tr -cs 'A-Za-z0-9_.-' '_'; }

csv_join() { local IFS=,; echo "$*"; }

copy_back() {
  local status=$?
  if [[ "${COPY_BACK_ON_EXIT}" == "1" && -n "${WORK_OUT_DIR}" && -d "${WORK_OUT_DIR}" && "${WORK_OUT_DIR}" != "${OUT_DIR}" ]]; then
    section "Copying results back to ${OUT_DIR}"
    mkdir -p "${OUT_DIR}"
    rsync -a "${WORK_OUT_DIR}/" "${OUT_DIR}/"
  fi
  if [[ "${KEEP_SCRATCH}" != "1" && -n "${WORK_ROOT}" && -d "${WORK_ROOT}" ]]; then
    rm -rf "${WORK_ROOT}"
  fi
  exit "${status}"
}
trap copy_back EXIT

find_profile_table() {
  local profile_dir="$1"
  for candidate in \
    "${profile_dir}/merged_profiles.tsv.gz" \
    "${profile_dir}/merged_profiles.tsv" \
    "${profile_dir}/merged_profiles.parquet"; do
    if [[ -s "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  echo "ERROR: no merged profile table found in ${profile_dir}" >&2
  return 1
}

find_preprocessed_table() {
  local preprocess_dir="$1"
  for candidate in \
    "${preprocess_dir}/preprocessed.parquet" \
    "${preprocess_dir}/preprocessed.tsv.gz" \
    "${preprocess_dir}/preprocessed.tsv"; do
    if [[ -s "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  echo "ERROR: no preprocessed table found in ${preprocess_dir}" >&2
  return 1
}

stage_common_raw_files() {
  local src_dir="$1"
  local dest_dir="$2"
  mkdir -p "${dest_dir}"
  shopt -s nullglob
  local copied=0 file base dest_base
  local patterns=(
    "*Image.csv.gz" "*Image.csv"
    "*Acrosome.csv.gz" "*Acrosome.csv"
    "*Arosome.csv.gz" "*Arosome.csv"
    "*FilteredNuclei.csv.gz" "*FilteredNuclei.csv"
    "*Mitochondria.csv.gz" "*Mitochondria.csv"
  )
  for pattern in "${patterns[@]}"; do
    for file in "${src_dir}"/${pattern}; do
      [[ -f "${file}" ]] || continue
      base="$(basename "${file}")"
      [[ "${base}" == ._* ]] && continue
      dest_base="${base}"
      if [[ "${NORMALISE_AROSOME_TO_ACROSOME}" == "1" ]]; then
        dest_base="${dest_base//Arosome/Acrosome}"
        dest_base="${dest_base//arosome/acrosome}"
      fi
      cp -L "${file}" "${dest_dir}/${dest_base}"
      copied=$((copied + 1))
    done
  done
  shopt -u nullglob
  if [[ "${copied}" -eq 0 ]]; then
    echo "ERROR: no common CellProfiler tables were staged from ${src_dir}" >&2
    return 1
  fi
  find "${dest_dir}" -maxdepth 1 -type f -printf '%f\n' | sort > "${dest_dir}/staged_file_list.txt"
}

add_table_if_present() {
  local label="$1" path="$2"
  if [[ -s "${path}" ]]; then REPORT_ARGS+=(--table "${label}=${path}"); fi
}

############################################
# Setup
############################################

section "Initial checks"
for command in \
  cpatk-metadata cpatk-build-profiles cpatk-combine-profiles cpatk-preprocess cpatk-aggregate \
  cpatk-classical cpatk-visualise cpatk-stability cpatk-batch cpatk-neighbours \
  cpatk-moa cpatk-explain cpatk-contrastive cpatk-report cpatk-runtime-info; do
  require_command "${command}"
done

[[ -s "${MANIFEST}" ]] || { echo "ERROR: manifest not found: ${MANIFEST}" >&2; exit 1; }
[[ -s "${MASTER_METADATA}" ]] || { echo "ERROR: master metadata not found: ${MASTER_METADATA}" >&2; exit 1; }

if [[ "${USE_LOCAL_SCRATCH}" == "1" ]]; then
  WORK_ROOT="$(mktemp -d "${SCRATCH_ROOT%/}/cpatk_multidataset_v035_${RUN_TAG}.XXXXXX")"
  WORK_OUT_DIR="${WORK_ROOT}/results"
else
  WORK_ROOT="${OUT_DIR}"
  WORK_OUT_DIR="${OUT_DIR}"
fi
mkdir -p "${OUT_DIR}" "${WORK_OUT_DIR}" "${WORK_OUT_DIR}/00_inputs"

cp "${MANIFEST}" "${WORK_OUT_DIR}/00_inputs/cpatk_multidataset_manifest.tsv"
cp "${MASTER_METADATA}" "${WORK_OUT_DIR}/00_inputs/cpatk_multidataset_master_metadata.tsv"
MASTER_METADATA_WORK="${WORK_OUT_DIR}/00_inputs/cpatk_multidataset_master_metadata.tsv"
MANIFEST_WORK="${WORK_OUT_DIR}/00_inputs/cpatk_multidataset_manifest.tsv"

{
  echo -e "item\tvalue"
  echo -e "run_tag\t${RUN_TAG}"
  echo -e "out_dir\t${OUT_DIR}"
  echo -e "work_out_dir\t${WORK_OUT_DIR}"
  echo -e "manifest\t${MANIFEST}"
  echo -e "master_metadata\t${MASTER_METADATA}"
  echo -e "threads\t${THREADS}"
  echo -e "scheduler\tSlurm"
  echo -e "slurm_job_id\t${SLURM_JOB_ID:-not_set}"
  echo -e "slurm_partition\t${SLURM_JOB_PARTITION:-not_set}"
  echo -e "slurm_job_gpus\t${SLURM_JOB_GPUS:-not_set}"
  echo -e "slurm_gpus_on_node\t${SLURM_GPUS_ON_NODE:-not_set}"
  echo -e "slurm_step_gpus\t${SLURM_STEP_GPUS:-not_set}"
  echo -e "cuda_visible_devices\t${CUDA_VISIBLE_DEVICES:-not_set}"
  echo -e "reference_minimum_scale_absolute\t${REFERENCE_MINIMUM_SCALE_ABSOLUTE}"
  echo -e "reference_minimum_scale_fraction\t${REFERENCE_MINIMUM_SCALE_FRACTION}"
  echo -e "reference_normalised_value_clip\t${REFERENCE_NORMALISED_VALUE_CLIP}"
  echo -e "replicate_max_pairs_per_group\t${REPLICATE_MAX_PAIRS_PER_GROUP}"
  echo -e "workflow_mode\tper_source_preprocess_then_intersection_combine"
  echo -e "preprocessed_feature_join\t${PREPROCESSED_FEATURE_JOIN}"
  echo -e "latent_backend_module\t${LATENT_BACKEND_MODULE}"
  echo -e "latent_positive_column\t${LATENT_POSITIVE_COLUMN}"
  echo -e "native_ignore_positive_values\t${NATIVE_IGNORE_POSITIVE_VALUES}"
  echo -e "run_compound_holdout_validation\t${RUN_COMPOUND_HOLDOUT_VALIDATION}"
  echo -e "compound_holdout_repeats\t${COMPOUND_HOLDOUT_REPEATS}"
  echo -e "stage_common_compartments_only\t${STAGE_COMMON_COMPARTMENTS_ONLY}"
  echo -e "normalise_arosome_to_acrosome\t${NORMALISE_AROSOME_TO_ACROSOME}"
} > "${WORK_OUT_DIR}/run_configuration.tsv"

if command -v scontrol >/dev/null 2>&1 && [[ -n "${SLURM_JOB_ID:-}" ]]; then
  scontrol show job "${SLURM_JOB_ID}" > "${WORK_OUT_DIR}/slurm_job_details.txt" || true
fi
{
  echo "hostname=$(hostname)"
  echo "started_at=$(date --iso-8601=seconds)"
  echo "slurm_job_id=${SLURM_JOB_ID:-not_set}"
  echo "slurm_cpus_per_task=${SLURM_CPUS_PER_TASK:-not_set}"
  echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-not_set}"
  command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L || true
} > "${WORK_OUT_DIR}/runtime_environment.txt"
cpatk-runtime-info --output "${WORK_OUT_DIR}/runtime_info.tsv" --log_level "${LOG_LEVEL}"

############################################
# 00. Metadata validation
############################################

if [[ "${RUN_METADATA}" == "1" ]]; then
  section "Metadata validation"
  run_step "${WORK_OUT_DIR}/00_metadata_validation/.metadata.done" \
    cpatk-metadata \
      --metadata_table "${MASTER_METADATA_WORK}" \
      --output_dir "${WORK_OUT_DIR}/00_metadata_validation" \
      --plate_column Metadata_Plate \
      --well_column Metadata_Well \
      --duplicate_policy error \
      --log_level "${LOG_LEVEL}"
  FORMATTED_METADATA="${WORK_OUT_DIR}/00_metadata_validation/formatted_metadata.tsv"
else
  FORMATTED_METADATA="${MASTER_METADATA_WORK}"
fi

############################################
# 01. Build profiles per dataset/export
############################################

PROFILE_TABLES=()
SOURCE_LABELS=()

if [[ "${RUN_PROFILE_BUILD}" == "1" ]]; then
  section "Per-dataset profile building"
  tail -n +2 "${MANIFEST_WORK}" | while IFS=$'\t' read -r dataset raw_path metadata_table assay_family batch_hint notes; do
    [[ -n "${dataset}" ]] || continue
    label="$(safe_label "${dataset}")"
    build_dir="${WORK_OUT_DIR}/01_profile_build/${label}"
    mkdir -p "${build_dir}"
    echo -e "dataset\t${dataset}\nraw_path\t${raw_path}\nassay_family\t${assay_family}\nbatch_hint\t${batch_hint}" > "${build_dir}/dataset_build_configuration.tsv"
    input_dir="${raw_path}"
    staged_dir=""
    if [[ "${COPY_EACH_RAW_TO_SCRATCH}" == "1" ]]; then
      staged_dir="${WORK_ROOT}/raw_inputs/${label}"
      rm -rf "${staged_dir}"
      mkdir -p "${staged_dir}"
      if [[ "${STAGE_COMMON_COMPARTMENTS_ONLY}" == "1" ]]; then
        stage_common_raw_files "${raw_path}" "${staged_dir}"
      else
        rsync -a --exclude='._*' --exclude='.DS_Store' --exclude='~$*' "${raw_path%/}/" "${staged_dir}/"
      fi
      input_dir="${staged_dir}"
    fi
    run_step "${build_dir}/.build.done" \
      cpatk-build-profiles \
        --input_dir "${input_dir}" \
        --output_dir "${build_dir}" \
        --metadata_table "${FORMATTED_METADATA}" \
        --aggregate_statistic median \
        --image_merge_keys Metadata_Plate,ImageNumber \
        --duplicate_image_policy error \
        --metadata_duplicate_policy error \
        --log_level "${LOG_LEVEL}"
    profile_table="$(find_profile_table "${build_dir}")"
    echo -e "dataset\tprofile_table" > "${build_dir}/profile_table_location.tsv"
    echo -e "${dataset}\t${profile_table}" >> "${build_dir}/profile_table_location.tsv"
    if [[ -n "${staged_dir}" && "${KEEP_SCRATCH}" != "1" ]]; then rm -rf "${staged_dir}"; fi
  done
fi

while IFS=$'\t' read -r dataset raw_path metadata_table assay_family batch_hint notes; do
  [[ "${dataset}" == "dataset" ]] && continue
  [[ -n "${dataset}" ]] || continue
  label="$(safe_label "${dataset}")"
  profile_table="$(find_profile_table "${WORK_OUT_DIR}/01_profile_build/${label}")"
  PROFILE_TABLES+=("${profile_table}")
  SOURCE_LABELS+=("${dataset}")
done < "${MANIFEST_WORK}"

############################################
# 02. Preprocess each source before combining
############################################

PREPROCESSED_TABLES=()
if [[ "${RUN_PER_SOURCE_PREPROCESS}" == "1" ]]; then
  section "Per-source preprocessing before multi-dataset merge"
  for idx in "${!PROFILE_TABLES[@]}"; do
    source_label="${SOURCE_LABELS[${idx}]}"
    safe_source="$(safe_label "${source_label}")"
    source_table="${PROFILE_TABLES[${idx}]}"
    source_dir="${WORK_OUT_DIR}/02_per_source_preprocess/${safe_source}/${PER_SOURCE_PREPROCESS_STRATEGY_NAME}"
    args=(
      cpatk-preprocess
      --input_table "${source_table}"
      --output_dir "${source_dir}"
      --metadata_columns "${METADATA_COLUMNS}"
      --imputation_method median
      --scaling_method robust
      --max_feature_missing_fraction 0.30
      --max_sample_missing_fraction 0.60
      --min_feature_variance 1e-12
      --max_absolute_correlation 0.95
      --correlation_method spearman
      --correlation_filter_strategy variance
      --max_features_for_correlation 5000
      --max_zero_fraction 1.0
      --reference_normalisation_method robust_z
      --reference_column "${REFERENCE_COLUMN}"
      --reference_values "${REFERENCE_VALUES}"
      --reference_group_columns "${REFERENCE_GROUP_COLUMNS}"
      --reference_minimum_scale_absolute "${REFERENCE_MINIMUM_SCALE_ABSOLUTE}"
      --reference_minimum_scale_fraction "${REFERENCE_MINIMUM_SCALE_FRACTION}"
      --reference_scale_floor_policy "${REFERENCE_SCALE_FLOOR_POLICY}"
      --reference_normalised_value_clip "${REFERENCE_NORMALISED_VALUE_CLIP}"
      --batch_correction_method none
      --replicate_group_columns "${REPLICATE_GROUP_COLUMNS}"
      --replicate_excluded_group_values "${REPLICATE_EXCLUDED_GROUP_VALUES}"
      --replicate_max_pairs_per_group "${REPLICATE_MAX_PAIRS_PER_GROUP}"
      --batch_report_columns "${BATCH_REPORT_COLUMNS}"
      --disable_plots
      --disable_html_report
      --log_level "${LOG_LEVEL}"
    )
    if [[ -n "${PROTECTED_FEATURES}" ]]; then args+=(--protected_features "${PROTECTED_FEATURES}"); fi
    if [[ -n "${PROTECTED_FEATURES_FILE}" ]]; then args+=(--protected_features_file "${PROTECTED_FEATURES_FILE}"); fi
    run_step "${source_dir}/.preprocess.done" "${args[@]}"
    PREPROCESSED_TABLES+=("$(find_preprocessed_table "${source_dir}")")
  done
fi

if [[ "${#PREPROCESSED_TABLES[@]}" -eq 0 ]]; then
  echo "ERROR: no per-source preprocessed tables were created." >&2
  exit 1
fi

PREPROCESSED_TABLES_CSV="$(csv_join "${PREPROCESSED_TABLES[@]}")"
SOURCE_LABELS_CSV="$(csv_join "${SOURCE_LABELS[@]}")"

############################################
# 03. Combine already-preprocessed tables
############################################

if [[ "${RUN_COMBINE_PREPROCESSED}" == "1" ]]; then
  section "Combining preprocessed source tables"
  run_step "${WORK_OUT_DIR}/03_combined_preprocessed/.combine.done" \
    cpatk-combine-profiles \
      --profile_tables "${PREPROCESSED_TABLES_CSV}" \
      --output_dir "${WORK_OUT_DIR}/03_combined_preprocessed" \
      --source_labels "${SOURCE_LABELS_CSV}" \
      --key_columns Metadata_Profile_Source,Metadata_Plate,ImageNumber,Metadata_Well \
      --feature_join "${PREPROCESSED_FEATURE_JOIN}" \
      --duplicate_policy error \
      --log_level "${LOG_LEVEL}"
fi

COMBINED_MATRIX="${WORK_OUT_DIR}/03_combined_preprocessed/combined_profiles.tsv.gz"
[[ -s "${COMBINED_MATRIX}" ]] || { echo "ERROR: combined preprocessed matrix not found: ${COMBINED_MATRIX}" >&2; exit 1; }
PRIMARY_MATRIX="${COMBINED_MATRIX}"

############################################
# 03b. Classical and replicate-preserving latent matrices
############################################

ANALYSIS_MATRIX="${PRIMARY_MATRIX}"
LATENT_MATRIX="${PRIMARY_MATRIX}"
if [[ "${RUN_ANALYSIS_SUMMARY_MATRIX}" == "1" ]]; then
  section "Create dedicated classical and latent analysis matrices"
  ANALYSIS_DIR="${WORK_OUT_DIR}/03b_analysis_matrix"
  LATENT_MATRIX_DIR="${WORK_OUT_DIR}/03c_latent_replicate_matrix"
  run_step "${ANALYSIS_DIR}/.analysis_matrix.done" \
    cpatk-aggregate \
      --input_table "${PRIMARY_MATRIX}" \
      --output_dir "${ANALYSIS_DIR}" \
      --group_columns "${ANALYSIS_GROUP_COLUMNS}" \
      --preserve_metadata_columns "${METADATA_COLUMNS}" \
      --metadata_preservation_policy drop_nonconstant_columns \
      --statistic median \
      --positive_column "${LATENT_POSITIVE_COLUMN}" \
      --ignored_positive_values "${NATIVE_IGNORE_POSITIVE_VALUES}" \
      --output_format tsv.gz \
      --log_level "${LOG_LEVEL}"
  ANALYSIS_MATRIX="${ANALYSIS_DIR}/aggregated_profiles.tsv.gz"

  run_step "${LATENT_MATRIX_DIR}/.latent_matrix.done" \
    cpatk-aggregate \
      --input_table "${PRIMARY_MATRIX}" \
      --output_dir "${LATENT_MATRIX_DIR}" \
      --group_columns "${LATENT_GROUP_COLUMNS}" \
      --preserve_metadata_columns "${LATENT_PRESERVE_METADATA_COLUMNS}" \
      --metadata_preservation_policy drop_nonconstant_columns \
      --statistic median \
      --positive_column "${LATENT_POSITIVE_COLUMN}" \
      --ignored_positive_values "${NATIVE_IGNORE_POSITIVE_VALUES}" \
      --output_format tsv.gz \
      --log_level "${LOG_LEVEL}"
  LATENT_MATRIX="${LATENT_MATRIX_DIR}/aggregated_profiles.tsv.gz"
fi

############################################
# 04+. Downstream analysis
############################################

if [[ "${RUN_CLASSICAL}" == "1" ]]; then
  section "Classical analysis"
  run_step "${WORK_OUT_DIR}/04_classical/.classical.done" \
    cpatk-classical \
      --input_table "${ANALYSIS_MATRIX}" \
      --output_dir "${WORK_OUT_DIR}/04_classical" \
      --metadata_columns "${METADATA_COLUMNS}" \
      --id_column "${ID_COLUMN}" \
      --colour_column "${BATCH_COLUMN}" \
      --cluster_group_columns "${REPLICATE_GROUP_COLUMNS}" \
      --n_neighbours "${N_NEIGHBOURS}" \
      --n_clusters "${N_CLUSTERS}" \
      --threads "${THREADS}" \
      --pca_dominance_warning_threshold "${PCA_DOMINANCE_WARNING_THRESHOLD}" \
      --log_level "${LOG_LEVEL}"
fi

if [[ "${RUN_VISUALISE}" == "1" ]]; then
  section "Visualisation"
  run_soft_step "${WORK_OUT_DIR}/05_visualisation/.visualise.done" \
    cpatk-visualise \
      --input_table "${ANALYSIS_MATRIX}" \
      --output_dir "${WORK_OUT_DIR}/05_visualisation" \
      --metadata_columns "${METADATA_COLUMNS}" \
      --id_column "${ID_COLUMN}" \
      --colour_columns "${BATCH_REPORT_COLUMNS}" \
      --aggregate_by_id \
      --log_level "${LOG_LEVEL}"
fi

if [[ "${RUN_STABILITY}" == "1" ]]; then
  section "Replicate/stability QC"
  run_soft_step "${WORK_OUT_DIR}/06_stability/.stability.done" \
    cpatk-stability \
      --input_table "${ANALYSIS_MATRIX}" \
      --output_dir "${WORK_OUT_DIR}/06_stability" \
      --metadata_columns "${METADATA_COLUMNS}" \
      --replicate_group_columns "${REPLICATE_GROUP_COLUMNS}" \
      --replicate_excluded_group_values "${REPLICATE_EXCLUDED_GROUP_VALUES}" \
      --replicate_max_pairs_per_group "${REPLICATE_MAX_PAIRS_PER_GROUP}" \
      --n_clusters "${N_CLUSTERS}" \
      --n_bootstraps "${STABILITY_BOOTSTRAPS}" \
      --n_permutations "${STABILITY_PERMUTATIONS}" \
      --n_neighbours "${N_NEIGHBOURS}" \
      --k_values 2,3,4,5,6,7,8,9,10 \
      --log_level "${LOG_LEVEL}"
fi

if [[ "${RUN_BATCH}" == "1" ]]; then
  section "Batch/domain diagnostics"
  run_soft_step "${WORK_OUT_DIR}/07_batch/.batch.done" \
    cpatk-batch \
      --input_table "${ANALYSIS_MATRIX}" \
      --output_dir "${WORK_OUT_DIR}/07_batch" \
      --metadata_columns "${METADATA_COLUMNS}" \
      --batch_column "${BATCH_COLUMN}" \
      --columns_to_test "${BATCH_REPORT_COLUMNS},${ID_COLUMN}" \
      --threads "${THREADS}" \
      --log_level "${LOG_LEVEL}"
fi

if [[ "${RUN_NEIGHBOURS}" == "1" ]]; then
  section "Neighbour analysis"
  NN_FILE="${WORK_OUT_DIR}/04_classical/nearest_neighbours.tsv"
  if [[ -s "${NN_FILE}" ]]; then
    run_soft_step "${WORK_OUT_DIR}/08_neighbours/.neighbours.done" \
      cpatk-neighbours \
        --input_neighbours "${NN_FILE}" \
        --output_dir "${WORK_OUT_DIR}/08_neighbours" \
        --compounds "${QUERY_IDS}" \
        --top_n 20 \
        --log_level "${LOG_LEVEL}"
  else
    echo "WARN: nearest-neighbour file not found; skipping cpatk-neighbours" >&2
  fi
fi

if [[ "${RUN_MOA}" == "1" ]]; then
  section "MOA / pseudo-anchor analysis"
  run_soft_step "${WORK_OUT_DIR}/09_moa/.moa.done" \
    cpatk-moa \
      --input_table "${ANALYSIS_MATRIX}" \
      --output_dir "${WORK_OUT_DIR}/09_moa" \
      --id_column "${ID_COLUMN}" \
      --metadata_columns "${METADATA_COLUMNS}" \
      --metric cosine \
      --top_n 10 \
      --run_knn \
      --n_neighbors "${N_NEIGHBOURS}" \
      --make_pseudo_anchors \
      --auto_k \
      --n_clusters 30 \
      --n_bootstraps "${MOA_BOOTSTRAPS}" \
      --n_permutations "${MOA_PERMUTATIONS}" \
      --distance_metrics cosine,spearman \
      --make_projection_plots \
      --interactive \
      --log_level "${LOG_LEVEL}"
fi

if [[ "${RUN_ML}" == "1" ]]; then
  section "Optional ML"
  run_soft_step "${WORK_OUT_DIR}/10_ml/.ml.done" \
    cpatk-ml \
      --input_table "${ANALYSIS_MATRIX}" \
      --output_dir "${WORK_OUT_DIR}/10_ml" \
      --class_column cpd_type \
      --metadata_columns "${METADATA_COLUMNS}" \
      --compare_models \
      --n_splits "${ML_CV_SPLITS}" \
      --threads "${THREADS}" \
      --log_level "${LOG_LEVEL}"
fi

if [[ "${RUN_EXPLAIN}" == "1" ]]; then
  section "Explainability"
  run_soft_step "${WORK_OUT_DIR}/11_explain/.explain.done" \
    cpatk-explain \
      --input_table "${ANALYSIS_MATRIX}" \
      --output_dir "${WORK_OUT_DIR}/11_explain" \
      --class_column cpd_type \
      --metadata_columns "${METADATA_COLUMNS}" \
      --id_column "${ID_COLUMN}" \
      --query_ids "${QUERY_IDS}" \
      --nn_file "${WORK_OUT_DIR}/04_classical/nearest_neighbours.tsv" \
      --run_neighbourhood_shap \
      --run_feature_tests \
      --background_column cpd_type \
      --background_values DMSO,control,negative_control \
      --include_shap \
      --max_shap_background 200 \
      --max_shap_explain 200 \
      --threads "${THREADS}" \
      --log_level "${LOG_LEVEL}"
fi

if [[ "${RUN_LATENT}" == "1" ]]; then
  section "CPATK-native latent multi-dataset integration"
  LATENT_DATASET_DIR="${WORK_OUT_DIR}/12_latent_datasets"
  mkdir -p "${LATENT_DATASET_DIR}"
  if [[ -s "${LATENT_DATASET_DIR}/.split.done" && "${FORCE_RERUN}" != "1" ]]; then
    echo "Skipping completed latent dataset split: ${LATENT_DATASET_DIR}/.split.done"
  else
    python - "${LATENT_MATRIX}" "${LATENT_DATASET_DIR}" <<'PY'
from pathlib import Path
import re
import sys
import pandas as pd

matrix = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
if matrix.suffix == ".parquet":
    df = pd.read_parquet(matrix)
else:
    df = pd.read_csv(matrix, sep="\t", low_memory=False)
source_col = "Metadata_Profile_Source"
if source_col not in df.columns:
    raise SystemExit(f"{source_col} is missing from {matrix}")
records = []
for source, group in df.groupby(source_col, dropna=False, sort=False):
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(source)).strip("_") or "unknown_source"
    path = out_dir / f"{label}.tsv.gz"
    group.to_csv(path, sep="\t", index=False, compression="gzip")
    records.append({"dataset": label, "path": str(path), "n_rows": int(group.shape[0])})
manifest = pd.DataFrame.from_records(records)
manifest[["dataset", "path"]].to_csv(out_dir / "contrastive_learning_datasets.tsv", sep="\t", index=False)
manifest.to_csv(out_dir / "contrastive_learning_dataset_split_summary.tsv", sep="\t", index=False)
print(manifest.to_string(index=False))
PY
    date > "${LATENT_DATASET_DIR}/.split.done"
  fi

  LATENT_ARGS=(
    cpatk-contrastive
    --datasets_csv "${LATENT_DATASET_DIR}/contrastive_learning_datasets.tsv"
    --output_dir "${WORK_OUT_DIR}/12_contrastive_learning"
    --experiment cpatk_multidataset_v0_2_37_replicate_preserving_contrastive_learning
    --mode integrate_all
    --latent_dim "${CONTRASTIVE_LATENT_DIM}"
    --native_learning_rate "${NATIVE_LEARNING_RATE}"
    --native_domain_column "${NATIVE_DOMAIN_COLUMN}"
    --native_cross_domain_positive_fraction "${NATIVE_CROSS_DOMAIN_POSITIVE_FRACTION}"
    --native_feature_dropout_fraction "${NATIVE_FEATURE_DROPOUT_FRACTION}"
    --native_gaussian_noise_std "${NATIVE_GAUSSIAN_NOISE_STD}"
    --epochs "${CONTRASTIVE_EPOCHS}"
    --patience "${CONTRASTIVE_PATIENCE}"
    --min_delta "${CONTRASTIVE_MIN_DELTA}"
    --epoch_chunk_size "${CONTRASTIVE_EPOCH_CHUNK_SIZE}"
    --validation_fraction "${CONTRASTIVE_VALIDATION_FRACTION}"
    --backend_module "${LATENT_BACKEND_MODULE}"
    --native_positive_column "${LATENT_POSITIVE_COLUMN}"
    --native_ignore_positive_values "${NATIVE_IGNORE_POSITIVE_VALUES}"
    --threads "${THREADS}"
    --metadata_columns "${METADATA_COLUMNS}"
    --id_column "${ID_COLUMN}"
    --label_column cpd_type
    --n_neighbours "${N_NEIGHBOURS}"
    --zero_policy "${LATENT_ZERO_POLICY}"
    --log_level "${LOG_LEVEL}"
  )
  if [[ "${CONTRASTIVE_EARLY_STOPPING}" == "1" ]]; then LATENT_ARGS+=(--early_stopping); fi
  if [[ "${CONTRASTIVE_ALLOW_PCA_FALLBACK}" == "1" ]]; then LATENT_ARGS+=(--allow_pca_fallback); fi
  if [[ "${RUN_COMPOUND_HOLDOUT_VALIDATION}" == "1" && "${LATENT_BACKEND_MODULE}" == "cpatk_contrastive" ]]; then
    LATENT_ARGS+=(
      --run_compound_holdout_validation
      --compound_holdout_column "${LATENT_POSITIVE_COLUMN}"
      --compound_holdout_fraction "${COMPOUND_HOLDOUT_FRACTION}"
      --compound_holdout_repeats "${COMPOUND_HOLDOUT_REPEATS}"
      --compound_holdout_min_profiles "${COMPOUND_HOLDOUT_MIN_PROFILES}"
      --compound_holdout_max_profiles_per_group "${COMPOUND_HOLDOUT_MAX_PROFILES_PER_GROUP}"
      --compound_holdout_excluded_values "${COMPOUND_HOLDOUT_EXCLUDED_VALUES}"
    )
  fi
  run_soft_step "${WORK_OUT_DIR}/12_contrastive_learning/.contrastive_learning.done" "${LATENT_ARGS[@]}"
fi

if [[ "${RUN_LATENT_MOA}" == "1" ]]; then
  section "Latent-space MOA"
  LATENT_TABLE="${WORK_OUT_DIR}/12_contrastive_learning/contrastive_learning_latent.tsv.gz"
  LATENT_STATUS="${WORK_OUT_DIR}/12_contrastive_learning/contrastive_learning_run_status.tsv"
  LATENT_SUCCESS=0
  if [[ -s "${LATENT_TABLE}" && -s "${LATENT_STATUS}" ]]; then
    if python - "${LATENT_STATUS}" <<'PY'
from pathlib import Path
import sys
import pandas as pd
from cpatk.clipn_adapter import backend_run_succeeded

status = pd.read_csv(Path(sys.argv[1]), sep="\t")
raise SystemExit(0 if backend_run_succeeded(run_status=status) else 1)
PY
    then
      LATENT_SUCCESS=1
    fi
  fi
  if [[ "${LATENT_SUCCESS}" == "1" ]]; then
    LATENT_FEATURE_COLUMNS="$(python - "${CONTRASTIVE_LATENT_DIM}" <<'PY_FEATURES'
import sys

dimension = int(sys.argv[1])
print(",".join(f"latent_{index}" for index in range(1, dimension + 1)))
PY_FEATURES
)"
    run_soft_step "${WORK_OUT_DIR}/13_contrastive_learning_moa/.contrastive_learning_moa.done" \
      cpatk-moa \
        --input_table "${LATENT_TABLE}" \
        --output_dir "${WORK_OUT_DIR}/13_contrastive_learning_moa" \
        --id_column "${ID_COLUMN}" \
        --metadata_columns "Dataset,Sample,${METADATA_COLUMNS}" \
        --feature_columns "${LATENT_FEATURE_COLUMNS}" \
        --metric cosine \
        --top_n 10 \
        --run_knn \
        --n_neighbors "${N_NEIGHBOURS}" \
        --make_pseudo_anchors \
        --auto_k \
        --n_clusters 30 \
        --n_bootstraps "${MOA_BOOTSTRAPS}" \
        --n_permutations "${MOA_PERMUTATIONS}" \
        --distance_metrics cosine,spearman \
        --log_level "${LOG_LEVEL}"
  else
    echo "Skipping latent MOA: latent backend success was not recorded." >&2
  fi
fi

############################################
# Final report
############################################

if [[ "${RUN_FINAL_REPORT}" == "1" ]]; then
  section "Final report"
  REPORT_ARGS=(
    --output_html "${WORK_OUT_DIR}/CPATK_multidataset_v0_2_37_production_full_report.html"
    --title "CPATK v0.2.37 production multi-dataset stress test"
    --narrative "Large CPATK v0.2.37 multi-dataset stress test across STB1/STB2, six SelleckChem batches and mitotox. Sources were preprocessed independently with guarded reference scaling, then combined by shared feature intersection. Classical analyses used a compact compound/source matrix, while native contrastive learning used a separate plate/well replicate-preserving matrix."
    --warning "This is a preprocess-first stress test designed to avoid large union-feature imputation bottlenecks. Interpret results alongside per-source feature-selection and feature-intersection reports."
    --auto_plot_root "${WORK_OUT_DIR}"
    --max_auto_plots 250
    --max_table_rows 40
    --log_level "${LOG_LEVEL}"
  )
  add_table_if_present "Run configuration" "${WORK_OUT_DIR}/run_configuration.tsv"
  add_table_if_present "Input manifest" "${WORK_OUT_DIR}/00_inputs/cpatk_multidataset_manifest.tsv"
  add_table_if_present "Metadata validation summary" "${WORK_OUT_DIR}/00_metadata_validation/metadata_validation_summary.tsv"
  add_table_if_present "Combined preprocessed profile summary" "${WORK_OUT_DIR}/03_combined_preprocessed/combine_profile_summary.tsv"
  add_table_if_present "Feature presence matrix" "${WORK_OUT_DIR}/03_combined_preprocessed/feature_presence_matrix.tsv"
  add_table_if_present "Classical aggregation summary" "${WORK_OUT_DIR}/03b_analysis_matrix/aggregation_summary.tsv"
  add_table_if_present "Classical replicate structure" "${WORK_OUT_DIR}/03b_analysis_matrix/replicate_structure_report.tsv"
  add_table_if_present "Latent aggregation summary" "${WORK_OUT_DIR}/03c_latent_replicate_matrix/aggregation_summary.tsv"
  add_table_if_present "Latent replicate structure" "${WORK_OUT_DIR}/03c_latent_replicate_matrix/replicate_structure_report.tsv"
  add_table_if_present "Classical PCA variance" "${WORK_OUT_DIR}/04_classical/pca_explained_variance.tsv"
  add_table_if_present "Classical PCA warnings" "${WORK_OUT_DIR}/04_classical/pca_quality_warnings.tsv"
  add_table_if_present "Classical matrix diagnostics" "${WORK_OUT_DIR}/04_classical/classical_matrix_diagnostics.tsv"
  add_table_if_present "Classical cluster summary" "${WORK_OUT_DIR}/04_classical/cluster_summary.tsv"
  add_table_if_present "Batch association" "${WORK_OUT_DIR}/07_batch/metadata_pc_association.tsv"
  add_table_if_present "Batch prediction" "${WORK_OUT_DIR}/07_batch/batch_prediction.tsv"
  add_table_if_present "Batch PC association" "${WORK_OUT_DIR}/07_batch/pc_metadata_association.tsv"
  add_table_if_present "Batch centroid distances" "${WORK_OUT_DIR}/07_batch/batch_centroid_distances.tsv"
  add_table_if_present "MOA predictions" "${WORK_OUT_DIR}/09_moa/advanced_moa_top_predictions.tsv"
  add_table_if_present "Explainability summary" "${WORK_OUT_DIR}/11_explain/explainability_summary.tsv"
  add_table_if_present "Neighbour selection summary" "${WORK_OUT_DIR}/11_explain/query_neighbourhoods/query_neighbourhood_summary.tsv"
  add_table_if_present "Latent backend provenance" "${WORK_OUT_DIR}/12_contrastive_learning/contrastive_learning_backend_provenance.tsv"
  add_table_if_present "Latent training summary" "${WORK_OUT_DIR}/12_contrastive_learning/contrastive_learning_training_summary.tsv"
  add_table_if_present "Compound holdout validation summary" "${WORK_OUT_DIR}/12_contrastive_learning/compound_holdout_validation_summary.tsv"
  add_table_if_present "Latent diagnostics" "${WORK_OUT_DIR}/12_contrastive_learning/contrastive_learning_diagnostic_summary.tsv"
  add_table_if_present "Latent MOA predictions" "${WORK_OUT_DIR}/13_contrastive_learning_moa/advanced_moa_top_predictions.tsv"
  run_soft_step "${WORK_OUT_DIR}/.final_report.done" cpatk-report "${REPORT_ARGS[@]}"
fi

section "Workflow complete"
echo "Project output directory: ${OUT_DIR}"
echo "Working output directory: ${WORK_OUT_DIR}"
