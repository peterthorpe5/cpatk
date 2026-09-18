#!/usr/bin/env bash
#SBATCH --job-name=cpatk-synth-v037
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --account=barton
#SBATCH --partition=general
#SBATCH --qos=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=3-00:00:00
#SBATCH --gpus=a40:1

# CPATK v0.2.37 comprehensive synthetic latent validation.
# This is deliberately more demanding than the v0.2.30 smoke benchmark. It runs
# repeated random seeds across clean, weak, confounded, noisy-label, missingness,
# missing-compartment, outlier and negative-control scenarios. The primary metric
# is held-out validation-to-train compound retrieval, not all-row retrieval.

set -Eeuo pipefail
IFS=$'\n\t'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AUTO_COLLECT_REVIEW_BUNDLE="${AUTO_COLLECT_REVIEW_BUNDLE:-1}"
REVIEW_COLLECTOR="${REVIEW_COLLECTOR:-${SCRIPT_DIR}/collect_cpatk_v0_2_37_synthetic_validation_bundle.sh}"

RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
BASE_DIR="${BASE_DIR:-/home/${USER}/data/2025_jason_cell_painting/data/cpatk_synthetic_benchmarks}"
OUT_DIR="${OUT_DIR:-${BASE_DIR}/cpatk_v0_2_37_comprehensive_synthetic_latent_${RUN_TAG}}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-cpatk}"
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-16}}"
SLURM_JOB_ID_VALUE="${SLURM_JOB_ID:-not_submitted_with_slurm}"
SLURM_NODELIST_VALUE="${SLURM_JOB_NODELIST:-unknown}"
LOG_LEVEL="${LOG_LEVEL:-INFO}"

BENCHMARK_MODE="${BENCHMARK_MODE:-comprehensive}"
# Leave SCENARIOS empty to use the v0.2.37 comprehensive preset.
SCENARIOS="${SCENARIOS:-}"
SEED_VALUES="${SEED_VALUES:-42,101,202,303,404}"
N_COMPOUNDS="${N_COMPOUNDS:-48}"
N_MOA_CLASSES="${N_MOA_CLASSES:-8}"
N_BATCHES="${N_BATCHES:-4}"
N_DATASETS="${N_DATASETS:-2}"
REPLICATES_PER_COMPOUND_DATASET="${REPLICATES_PER_COMPOUND_DATASET:-4}"
N_FEATURES="${N_FEATURES:-240}"
N_INFORMATIVE_FEATURES="${N_INFORMATIVE_FEATURES:-80}"
LATENT_DIM="${LATENT_DIM:-16}"
EPOCHS="${EPOCHS:-80}"
BATCH_SIZE="${BATCH_SIZE:-256}"
STEPS_PER_EPOCH="${STEPS_PER_EPOCH:-0}"
VALIDATION_FRACTION="${VALIDATION_FRACTION:-0.15}"
LEARNING_RATE="${LEARNING_RATE:-0.001}"
TEMPERATURE="${TEMPERATURE:-0.10}"
HIDDEN_DIMS="${HIDDEN_DIMS:-512,256}"
DROPOUT="${DROPOUT:-0.10}"
CROSS_DOMAIN_POSITIVE_FRACTION="${CROSS_DOMAIN_POSITIVE_FRACTION:-1.0}"
FEATURE_DROPOUT_FRACTION="${FEATURE_DROPOUT_FRACTION:-0.0}"
GAUSSIAN_NOISE_STD="${GAUSSIAN_NOISE_STD:-0.0}"
N_NEIGHBOURS="${N_NEIGHBOURS:-5}"
RANDOM_STATE="${RANDOM_STATE:-42}"

section() {
  printf '\n==== %s ====\n\n' "$*"
}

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

section "Comprehensive synthetic latent validation configuration"
mkdir -p "${OUT_DIR}"
{
  printf 'item\tvalue\n'
  printf 'run_tag\t%s\n' "${RUN_TAG}"
  printf 'out_dir\t%s\n' "${OUT_DIR}"
  printf 'threads\t%s\n' "${THREADS}"
  printf 'slurm_job_id\t%s\n' "${SLURM_JOB_ID_VALUE}"
  printf 'slurm_nodelist\t%s\n' "${SLURM_NODELIST_VALUE}"
  printf 'benchmark_mode\t%s\n' "${BENCHMARK_MODE}"
  printf 'scenarios\t%s\n' "${SCENARIOS:-v0.2.37_comprehensive_preset}"
  printf 'seed_values\t%s\n' "${SEED_VALUES}"
  printf 'n_compounds\t%s\n' "${N_COMPOUNDS}"
  printf 'n_moa_classes\t%s\n' "${N_MOA_CLASSES}"
  printf 'n_batches\t%s\n' "${N_BATCHES}"
  printf 'n_datasets\t%s\n' "${N_DATASETS}"
  printf 'replicates_per_compound_dataset\t%s\n' "${REPLICATES_PER_COMPOUND_DATASET}"
  printf 'n_features\t%s\n' "${N_FEATURES}"
  printf 'n_informative_features\t%s\n' "${N_INFORMATIVE_FEATURES}"
  printf 'latent_dim\t%s\n' "${LATENT_DIM}"
  printf 'epochs\t%s\n' "${EPOCHS}"
  printf 'batch_size\t%s\n' "${BATCH_SIZE}"
  printf 'steps_per_epoch\t%s\n' "${STEPS_PER_EPOCH}"
  printf 'validation_fraction\t%s\n' "${VALIDATION_FRACTION}"
  printf 'learning_rate\t%s\n' "${LEARNING_RATE}"
  printf 'temperature\t%s\n' "${TEMPERATURE}"
  printf 'hidden_dims\t%s\n' "${HIDDEN_DIMS}"
  printf 'dropout\t%s\n' "${DROPOUT}"
  printf 'cross_domain_positive_fraction\t%s\n' "${CROSS_DOMAIN_POSITIVE_FRACTION}"
  printf 'feature_dropout_fraction\t%s\n' "${FEATURE_DROPOUT_FRACTION}"
  printf 'gaussian_noise_std\t%s\n' "${GAUSSIAN_NOISE_STD}"
  printf 'n_neighbours\t%s\n' "${N_NEIGHBOURS}"
  printf 'random_state\t%s\n' "${RANDOM_STATE}"
} > "${OUT_DIR}/run_configuration.tsv"
cpatk-runtime-info --output "${OUT_DIR}/runtime_info.tsv" --log_level "${LOG_LEVEL}"

section "Run CPATK comprehensive synthetic latent validation"
CMD=(
  cpatk-synthetic-latent-benchmark
  --output_dir "${OUT_DIR}"
  --benchmark_mode "${BENCHMARK_MODE}"
  --seed_values "${SEED_VALUES}"
  --n_compounds "${N_COMPOUNDS}"
  --n_moa_classes "${N_MOA_CLASSES}"
  --n_batches "${N_BATCHES}"
  --n_datasets "${N_DATASETS}"
  --replicates_per_compound_dataset "${REPLICATES_PER_COMPOUND_DATASET}"
  --n_features "${N_FEATURES}"
  --n_informative_features "${N_INFORMATIVE_FEATURES}"
  --latent_dim "${LATENT_DIM}"
  --epochs "${EPOCHS}"
  --batch_size "${BATCH_SIZE}"
  --steps_per_epoch "${STEPS_PER_EPOCH}"
  --validation_fraction "${VALIDATION_FRACTION}"
  --learning_rate "${LEARNING_RATE}"
  --temperature "${TEMPERATURE}"
  --hidden_dims "${HIDDEN_DIMS}"
  --dropout "${DROPOUT}"
  --cross_domain_positive_fraction "${CROSS_DOMAIN_POSITIVE_FRACTION}"
  --feature_dropout_fraction "${FEATURE_DROPOUT_FRACTION}"
  --gaussian_noise_std "${GAUSSIAN_NOISE_STD}"
  --random_state "${RANDOM_STATE}"
  --n_neighbours "${N_NEIGHBOURS}"
  --threads "${THREADS}"
  --log_level "${LOG_LEVEL}"
)
if [[ -n "${SCENARIOS}" ]]; then
  CMD+=(--scenarios "${SCENARIOS}")
fi
set -x
"${CMD[@]}"
set +x

section "Comprehensive synthetic latent validation complete"
echo "Output directory: ${OUT_DIR}"
echo "Metric summary: ${OUT_DIR}/synthetic_metric_summary.tsv"
echo "Pass/fail summary: ${OUT_DIR}/synthetic_pass_fail_summary.tsv"
echo "Decision summary: ${OUT_DIR}/synthetic_validation_decision_summary.tsv"
echo "Excel summary: ${OUT_DIR}/synthetic_latent_benchmark_summary.xlsx"

if [[ "${AUTO_COLLECT_REVIEW_BUNDLE}" == "1" ]]; then
  section "Collect synthetic validation review bundle"
  if [[ -x "${REVIEW_COLLECTOR}" ]]; then
    if ! BUNDLE_OUT_DIR="${BUNDLE_OUT_DIR:-${BASE_DIR}/review_bundles}" \
      bash "${REVIEW_COLLECTOR}" "${OUT_DIR}"; then
      echo "WARN: synthetic review collection failed after a successful benchmark." >&2
    fi
  else
    echo "WARN: review collector is missing or not executable: ${REVIEW_COLLECTOR}" >&2
  fi
fi
