#!/usr/bin/env bash
# Collect a compact CPATK v0.2.37 comprehensive synthetic-validation bundle.
#
# The collector preserves the top-level decision tables and compact per-scenario
# diagnostics while previewing large latent and neighbour tables. It recognises
# the v0.2.37 `contrastive_learning` namespace and records Slurm provenance.
#
# Usage:
#   bash collect_cpatk_v0_2_37_synthetic_validation_bundle.sh \
#     /path/to/cpatk_v0_2_37_comprehensive_synthetic_latent_<run_tag>
#
# With no argument, the newest matching v0.2.37 directory is selected under
# BASE_DIR.
#
# Optional environment variables:
#   BASE_DIR=/home/.../data/cpatk_synthetic_benchmarks
#   BENCHMARK_DIR=/explicit/result/directory
#   BUNDLE_OUT_DIR=/where/to/write/the/bundle
#   BUNDLE_NAME=custom_bundle_name
#   PREVIEW_LINES=250
#   MAX_SMALL_FILE_BYTES=8388608
#   INCLUDE_FULL_GZ=0
#   INCLUDE_LEGACY_ALIASES=0

set -Eeuo pipefail
IFS=$'\n\t'

BASE_DIR="${BASE_DIR:-/home/pthorpe001/data/2025_jason_cell_painting/data/cpatk_synthetic_benchmarks}"
BENCHMARK_DIR="${1:-${BENCHMARK_DIR:-}}"
BUNDLE_OUT_DIR="${BUNDLE_OUT_DIR:-${BASE_DIR}/review_bundles}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
BUNDLE_NAME="${BUNDLE_NAME:-cpatk_v0_2_37_synthetic_validation_review_bundle_${RUN_TAG}}"
PREVIEW_LINES="${PREVIEW_LINES:-250}"
MAX_SMALL_FILE_BYTES="${MAX_SMALL_FILE_BYTES:-8388608}"
INCLUDE_FULL_GZ="${INCLUDE_FULL_GZ:-0}"
INCLUDE_LEGACY_ALIASES="${INCLUDE_LEGACY_ALIASES:-0}"

section() {
  printf '\n==== %s ====\n\n' "$*"
}

fail() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

warn() {
  printf 'WARN: %s\n' "$*" >&2
}

latest_matching_dir() {
  local root_dir="$1"
  local pattern="$2"

  find "${root_dir}" -maxdepth 1 -type d -name "${pattern}" \
    -printf '%T@\t%p\n' 2>/dev/null \
    | sort -nr \
    | awk -F '\t' 'NR == 1 {print $2}'
}

record_missing() {
  local status="$1"
  local source_path="$2"
  local relative_target="$3"

  printf '%s\t%s\t%s\n' \
    "${status}" "${source_path}" "${relative_target}" >> "${MISSING_LOG}"
}

copy_if_present() {
  local source_file="$1"
  local relative_target="$2"
  local target_file="${BUNDLE_DIR}/${relative_target}"

  if [[ -f "${source_file}" && -s "${source_file}" ]]; then
    mkdir -p "$(dirname "${target_file}")"
    cp -Lp "${source_file}" "${target_file}"
    printf 'copied\t%s\t%s\n' \
      "${source_file}" "${relative_target}" >> "${COPY_LOG}"
  else
    record_missing "missing_or_empty" "${source_file}" "${relative_target}"
  fi
}

copy_small_file() {
  local source_file="$1"
  local relative_target="$2"
  local size_bytes

  [[ -f "${source_file}" ]] || return 0
  size_bytes="$(stat -c '%s' "${source_file}" 2>/dev/null || printf '0')"
  if [[ "${size_bytes}" -le "${MAX_SMALL_FILE_BYTES}" ]]; then
    copy_if_present "${source_file}" "${relative_target}"
  else
    record_missing "skipped_large" "${source_file}" "${relative_target}"
  fi
}

preview_gz_table() {
  local source_file="$1"
  local relative_target="$2"
  local target_file="${BUNDLE_DIR}/${relative_target}"

  if [[ ! -f "${source_file}" || ! -s "${source_file}" ]]; then
    record_missing "missing_or_empty" "${source_file}" "${relative_target}"
    return 0
  fi

  mkdir -p "$(dirname "${target_file}")"
  if python - "${source_file}" "${target_file}" "${PREVIEW_LINES}" <<'PY'
"""Write the first requested lines from a gzip-compressed text table."""
from __future__ import annotations

import gzip
import sys
from pathlib import Path

source = Path(sys.argv[1])
target = Path(sys.argv[2])
line_limit = int(sys.argv[3])

with gzip.open(source, "rt", encoding="utf-8", errors="replace") as handle:
    with target.open("w", encoding="utf-8") as output:
        for line_number, line in enumerate(handle):
            if line_number >= line_limit:
                break
            output.write(line)
PY
  then
    printf 'previewed_gz\t%s\t%s\n' \
      "${source_file}" "${relative_target}" >> "${COPY_LOG}"
  else
    warn "Could not preview gzip table: ${source_file}"
    record_missing "gzip_preview_failed" "${source_file}" "${relative_target}"
  fi
}

write_file_manifest() {
  local root_dir="$1"
  local output_file="$2"

  (
    cd "${root_dir}"
    printf 'relative_path\tsize_bytes\n'
    find . -type f -printf '%P\t%s\n' | sort
  ) > "${output_file}"
}

if [[ -z "${BENCHMARK_DIR}" ]]; then
  BENCHMARK_DIR="$(latest_matching_dir \
    "${BASE_DIR}" \
    'cpatk_v0_2_37_comprehensive_synthetic_latent_*')"
fi

[[ -n "${BENCHMARK_DIR}" ]] || fail \
  "No v0.2.37 synthetic benchmark directory was found under ${BASE_DIR}."
[[ -d "${BENCHMARK_DIR}" ]] || fail \
  "Benchmark directory does not exist: ${BENCHMARK_DIR}"

BENCHMARK_DIR="$(cd "${BENCHMARK_DIR}" && pwd)"
mkdir -p "${BUNDLE_OUT_DIR}"
BUNDLE_OUT_DIR="$(cd "${BUNDLE_OUT_DIR}" && pwd)"
BUNDLE_DIR="${BUNDLE_OUT_DIR}/${BUNDLE_NAME}"
BUNDLE_TAR="${BUNDLE_OUT_DIR}/${BUNDLE_NAME}.tar.gz"

if [[ -e "${BUNDLE_DIR}" || -e "${BUNDLE_TAR}" ]]; then
  fail "Bundle already exists: ${BUNDLE_DIR} or ${BUNDLE_TAR}"
fi

mkdir -p "${BUNDLE_DIR}"
COPY_LOG="${BUNDLE_DIR}/collector_copy_log.tsv"
MISSING_LOG="${BUNDLE_DIR}/collector_missing_expected_files.tsv"
printf 'status\tsource_path\tbundle_relative_path\n' > "${COPY_LOG}"
printf 'status\tsource_path\tbundle_relative_path\n' > "${MISSING_LOG}"

section "Collect CPATK v0.2.37 synthetic validation"
printf 'Benchmark directory: %s\n' "${BENCHMARK_DIR}"
printf 'Bundle tarball: %s\n' "${BUNDLE_TAR}"

TOP_LEVEL_FILES=(
  run_configuration.tsv
  synthetic_latent_benchmark.log
  synthetic_benchmark_configuration.tsv
  synthetic_scenario_configs.tsv
  synthetic_metric_summary.tsv
  synthetic_pass_fail_summary.tsv
  synthetic_validation_decision_summary.tsv
  synthetic_benchmark_manifest.tsv
  contrastive_learning_training_summary.tsv
  contrastive_learning_quality_summary.tsv
  native_contrastive_training_summary.tsv
  native_contrastive_quality_summary.tsv
  synthetic_latent_benchmark_summary.xlsx
)

section "Copy top-level summaries"
for file_name in "${TOP_LEVEL_FILES[@]}"; do
  copy_if_present \
    "${BENCHMARK_DIR}/${file_name}" \
    "top_level/${file_name}"
done

section "Collect benchmark logs and Slurm provenance"
while IFS= read -r source_file; do
  [[ -f "${source_file}" && -s "${source_file}" ]] || continue
  copy_small_file \
    "${source_file}" \
    "logs/$(basename "${source_file}")"
done < <(
  find "${BENCHMARK_DIR}" -maxdepth 1 -type f \
    \( -name '*.log' -o -name '*.txt' -o -name 'slurm-*.out' \
       -o -name 'slurm-*.err' \) -print | sort
)

if [[ -s "${BENCHMARK_DIR}/synthetic_latent_benchmark.log" ]]; then
  tail -n 500 "${BENCHMARK_DIR}/synthetic_latent_benchmark.log" \
    > "${BUNDLE_DIR}/logs/synthetic_latent_benchmark_tail_500.txt"
fi

for search_root in "${PWD}" "${BASE_DIR}" "$(dirname "${BENCHMARK_DIR}")"; do
  [[ -d "${search_root}" ]] || continue
  while IFS= read -r source_file; do
    [[ -f "${source_file}" && -s "${source_file}" ]] || continue
    safe_name="$(printf '%s' "${source_file}" \
      | sed 's#^/##; s#[^A-Za-z0-9_.-]#_#g')"
    copy_small_file "${source_file}" "slurm_logs/${safe_name}"
  done < <(
    find "${search_root}" -maxdepth 2 -type f \
      \( -name 'slurm-*cpatk*synth*.out' -o -name 'slurm-*cpatk*synth*.err' \
         -o -name 'slurm-*.out' -o -name 'slurm-*.err' \) \
      -mtime -30 -print 2>/dev/null | sort | tail -40
  )
done

if command -v squeue >/dev/null 2>&1; then
  squeue -u "${USER}" > "${BUNDLE_DIR}/slurm_squeue_user.txt" 2>&1 || true
fi
if command -v sacct >/dev/null 2>&1; then
  sacct -u "${USER}" --starttime "$(date -d '30 days ago' +%F)" \
    --format=JobID,JobName,Partition,Account,State,Elapsed,Timelimit,AllocCPUS,ReqMem,NodeList \
    > "${BUNDLE_DIR}/slurm_sacct_recent.txt" 2>&1 || true
fi

section "Discover and collect scenario summaries"
mapfile -t SCENARIO_DIRS < <(
  find "${BENCHMARK_DIR}" -mindepth 1 -maxdepth 1 -type d \
    -exec test -s '{}/scenario_metric_summary.tsv' ';' -print | sort
)

printf 'scenario_dir\n' > "${BUNDLE_DIR}/scenario_directory_index.tsv"
for scenario_dir in "${SCENARIO_DIRS[@]}"; do
  printf '%s\n' "$(basename "${scenario_dir}")" \
    >> "${BUNDLE_DIR}/scenario_directory_index.tsv"
done

for scenario_dir in "${SCENARIO_DIRS[@]}"; do
  scenario_name="$(basename "${scenario_dir}")"

  while IFS= read -r source_file; do
    relative_name="$(basename "${source_file}")"
    if [[ "${INCLUDE_LEGACY_ALIASES}" != "1" \
          && "${relative_name}" == cpatk_contrastive_* ]]; then
      continue
    fi
    copy_small_file \
      "${source_file}" \
      "scenario_summaries/${scenario_name}/${relative_name}"
  done < <(
    find "${scenario_dir}" -maxdepth 1 -type f \
      \( -name '*.tsv' -o -name '*.xlsx' -o -name '*.json' \
         -o -name '*.yaml' -o -name '*.yml' -o -name '*.log' \
         -o -name '*.txt' \) -print | sort
  )

  LARGE_TABLES=(
    raw_feature_validation_to_train_neighbours.tsv.gz
    pca_validation_to_train_neighbours.tsv.gz
    contrastive_learning_validation_to_train_neighbours.tsv.gz
    contrastive_learning_posthoc_embedding_split_neighbours.tsv.gz
    contrastive_learning_split_membership.tsv.gz
    contrastive_learning_neighbours.tsv.gz
    contrastive_learning_latent.tsv.gz
  )
  if [[ "${INCLUDE_LEGACY_ALIASES}" == "1" ]]; then
    LARGE_TABLES+=(
      cpatk_contrastive_validation_to_train_neighbours.tsv.gz
      cpatk_contrastive_latent.tsv.gz
    )
  fi

  for file_name in "${LARGE_TABLES[@]}"; do
    source_file="${scenario_dir}/${file_name}"
    [[ -f "${source_file}" ]] || continue
    if [[ "${INCLUDE_FULL_GZ}" == "1" ]]; then
      copy_if_present \
        "${source_file}" \
        "optional_full_gz/${scenario_name}/${file_name}"
    else
      preview_gz_table \
        "${source_file}" \
        "large_table_previews/${scenario_name}/${file_name%.gz}.preview.tsv"
    fi
  done
done

section "Build combined review tables"
python - "${BENCHMARK_DIR}" "${BUNDLE_DIR}" <<'PY'
"""Build cross-scenario CPATK synthetic-validation review tables."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

benchmark_dir = Path(sys.argv[1])
bundle_dir = Path(sys.argv[2])
combined_dir = bundle_dir / "combined_tables"
combined_dir.mkdir(parents=True, exist_ok=True)

file_map = {
    "scenario_metric_summary.tsv": "all_scenario_metric_summary.tsv",
    "scenario_pass_fail.tsv": "all_scenario_pass_fail.tsv",
    "contrastive_learning_training_summary.tsv": (
        "all_contrastive_learning_training_summary.tsv"
    ),
    "contrastive_learning_latent_diagnostics.tsv": (
        "all_contrastive_learning_latent_diagnostics.tsv"
    ),
    "contrastive_learning_positive_label_report.tsv": (
        "all_contrastive_learning_positive_label_reports.tsv"
    ),
    "contrastive_learning_split_report.tsv": (
        "all_contrastive_learning_split_reports.tsv"
    ),
}

scenario_dirs = sorted(
    path
    for path in benchmark_dir.iterdir()
    if path.is_dir() and (path / "scenario_metric_summary.tsv").is_file()
)

for source_name, target_name in file_map.items():
    tables: list[pd.DataFrame] = []
    for scenario_dir in scenario_dirs:
        source_path = scenario_dir / source_name
        if not source_path.is_file() or source_path.stat().st_size == 0:
            continue
        table = pd.read_csv(source_path, sep="\t", low_memory=False)
        table.insert(0, "scenario_dir", scenario_dir.name)
        tables.append(table)
    if tables:
        pd.concat(tables, ignore_index=True, sort=False).to_csv(
            combined_dir / target_name,
            sep="\t",
            index=False,
        )

decision_path = benchmark_dir / "synthetic_validation_decision_summary.tsv"
if decision_path.is_file() and decision_path.stat().st_size > 0:
    decision = pd.read_csv(decision_path, sep="\t", low_memory=False)
    primary_tokens = (
        "scenario",
        "decision",
        "status",
        "warning",
        "failed",
        "overfit",
        "leak",
        "compound",
        "dataset",
        "batch",
        "native",
        "raw",
        "pca",
        "chance",
        "fold",
    )
    selected = [
        column
        for column in decision.columns
        if any(token in column.lower() for token in primary_tokens)
    ]
    if selected:
        decision.loc[:, selected].to_csv(
            combined_dir / "decision_summary_compact.tsv",
            sep="\t",
            index=False,
        )
PY

section "Write inventories and collector metadata"
{
  printf 'item\tvalue\n'
  printf 'collector_version\t%s\n' 'cpatk_v0_2_37_synthetic_collector_v1'
  printf 'benchmark_dir\t%s\n' "${BENCHMARK_DIR}"
  printf 'bundle_dir\t%s\n' "${BUNDLE_DIR}"
  printf 'bundle_tar\t%s\n' "${BUNDLE_TAR}"
  printf 'run_tag\t%s\n' "${RUN_TAG}"
  printf 'preview_lines\t%s\n' "${PREVIEW_LINES}"
  printf 'max_small_file_bytes\t%s\n' "${MAX_SMALL_FILE_BYTES}"
  printf 'include_full_gz\t%s\n' "${INCLUDE_FULL_GZ}"
  printf 'include_legacy_aliases\t%s\n' "${INCLUDE_LEGACY_ALIASES}"
  printf 'n_scenario_dirs_detected\t%s\n' "${#SCENARIO_DIRS[@]}"
  printf 'hostname\t%s\n' "$(hostname 2>/dev/null || printf 'unknown')"
  printf 'collection_time\t%s\n' "$(date -Is)"
} > "${BUNDLE_DIR}/collector_summary.tsv"

(
  cd "${BENCHMARK_DIR}"
  printf 'relative_path\tsize_bytes\n'
  find . -maxdepth 3 -type f -printf '%P\t%s\n' | sort
) > "${BUNDLE_DIR}/source_file_manifest_depth3.tsv"

(
  cd "${BENCHMARK_DIR}"
  find . -maxdepth 2 -type d | sort
) > "${BUNDLE_DIR}/source_directory_tree_depth2.txt"

write_file_manifest "${BUNDLE_DIR}" "${BUNDLE_DIR}/bundle_file_manifest.tsv"

section "Compress bundle"
(
  cd "${BUNDLE_OUT_DIR}"
  tar -czf "${BUNDLE_TAR}" "${BUNDLE_NAME}"
)
sha256sum "${BUNDLE_TAR}" > "${BUNDLE_TAR}.sha256"

section "Done"
ls -lh "${BUNDLE_TAR}" "${BUNDLE_TAR}.sha256"
printf 'Upload this file for review:\n%s\n' "${BUNDLE_TAR}"
