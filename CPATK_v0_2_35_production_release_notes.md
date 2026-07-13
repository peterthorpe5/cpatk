# CPATK v0.2.35 production release notes

## Scope

CPATK v0.2.35 is a production-hardening release driven by the completed
nine-source multi-dataset stress test. That workflow processed approximately
51 million object rows into 117,504 image profiles and exposed several issues
that were not visible in smaller runs: unstable control-derived scales,
replicate-pair expansion, loss of positive-pair structure during aggregation,
repeated holdout selections, brittle latent-status parsing, and insufficient
neighbour-selection auditing.

This release addresses those issues without changing the underlying raw-profile
key policy or the default CPATK-native contrastive architecture.

## Numerical stability and reference normalisation

`cpatk-preprocess` now applies defensive scale handling during reference-based
normalisation. The new options are:

```text
--reference_minimum_scale_absolute
--reference_minimum_scale_fraction
--reference_scale_floor_policy {clip,replace_one,error}
--reference_normalised_value_clip
--numerical_warning_abs_value
--numerical_warning_profile_norm_ratio
```

For each feature and reference group, CPATK calculates an effective scale floor
from the configured absolute floor and a fraction of the corresponding full
profile-group dispersion. A raw scale below that floor can be clipped, replaced
with one, or treated as an error. Z-like values can also be clipped after
normalisation. These controls prevent nearly invariant DMSO/reference features
from producing extreme values that dominate PCA and distance analyses.

New output:

```text
transformation_value_diagnostics.tsv
```

This records non-finite values, feature-value tails, absolute maxima, profile
vector norms, and warning status after reference normalisation and final
scaling.

`cpatk-classical` now writes:

```text
classical_matrix_diagnostics.tsv
pca_quality_warnings.tsv
```

The PCA warning explicitly flags cases where PC1 exceeds the configured
explained-variance threshold.

## Scalable replicate-quality control

Replicate correlation calculations no longer need to enumerate every possible
pair in very large groups. New options in `cpatk-preprocess` and
`cpatk-stability` are:

```text
--replicate_excluded_group_values
--replicate_max_pairs_per_group
--replicate_random_state
```

The default production scripts exclude control-like values such as `empty`,
`blank`, `missing`, `none`, `na`, and `nan`, and reproducibly sample up to
100,000 pairs per group. CPATK records the number of possible and selected
pairs, whether a group was excluded, and the selection mode.

New output:

```text
replicate_group_audit.tsv
```

When no batch correction has been applied, CPATK no longer recalculates an
identical post-correction replicate table. The after-correction stage is instead
recorded as not applicable.

## Explicit analysis-unit aggregation

A new command, `cpatk-aggregate`, creates analysis matrices with explicit group
units:

```bash
cpatk-aggregate \
  --input_table preprocessed.tsv.gz \
  --output_dir latent_replicates \
  --group_columns Metadata_Profile_Source,Metadata_Plate,Metadata_Well,cpd_id \
  --positive_label_column cpd_id
```

The command supports median or mean aggregation, minimum group sizes, explicit
feature columns, preservation of constant metadata, and a positive-label audit.
It writes:

```text
aggregated_profiles.tsv.gz or aggregated_profiles.parquet
aggregation_summary.tsv
replicate_structure_report.tsv
```

The v0.2.35 multi-dataset workflow now creates two separate matrices:

1. a compact compound/source matrix for classical screening and visualisation;
2. a plate/well replicate-preserving matrix for supervised contrastive learning.

This prevents the latent model from receiving one row for almost every unique
compound, which would remove the repeated positive examples required for
supervised contrastive training.

## Latent validation and whole-compound holdout

Whole-compound holdout selection is now deterministic but distinct across
repeats where the number of eligible groups allows it. The selection report
records the repeat seed and whether the selected set is unique relative to
previous repeats.

Latent workflows now warn when the supplied matrix has too few repeated positive
labels or too few profiles in trainable repeated groups. Backend status is
parsed from the status table rather than by relying on a fixed row position.
The Slurm workflow also derives latent feature names from the configured latent
dimension rather than assuming ten latent columns.

## Explainability audit

`cpatk-explain` now writes a per-query neighbour-selection audit:

```text
neighbour_selection_audit.tsv
selected_neighbours.tsv
```

The audit distinguishes missing nearest-neighbour input, missing identifier
columns, absent queries, self-only neighbours, missing distance fields, and
successful selection. Zero-neighbour results therefore have an explicit cause
rather than silently producing no neighbourhood model.

## Slurm migration

University of Dundee production scripts now use Slurm only. The v0.2.35 release
contains:

```text
run_malaria_cpatk_v0_2_35_fast_tmp_parquet_slurm.sh
run_mitotox_cpatk_v0_2_35_fast_tmp_parquet_slurm.sh
run_cpatk_v0_2_35_multidataset_preprocess_first_slurm.sh
run_cpatk_v0_2_35_comprehensive_synthetic_latent_validation_slurm.sh
collect_cpatk_multidataset_review_bundle_v0_2_35.sh
examples/check_cpatk_slurm_environment.sh
```

The scripts use `#SBATCH`, `SLURM_CPUS_PER_TASK`, `SLURM_TMPDIR`, Slurm job IDs,
and A40 GPU requests. They do not set a Slurm account or QoS because these are
association-specific. Check the current configuration with:

```bash
scontrol show part
sacctmgr show assoc where user=$USER
sacctmgr show user $USER
```

Submit with, for example:

```bash
sbatch run_cpatk_v0_2_35_multidataset_preprocess_first_slurm.sh
```

Override local association details on submission where needed, for example:

```bash
sbatch --account=<account> --qos=<qos> \
  run_cpatk_v0_2_35_multidataset_preprocess_first_slurm.sh
```

Legacy SGE/UGE production examples have been removed from this release bundle to
avoid accidental submission with the retired scheduler.

## Testing and quality checks

The release includes unit tests for every new helper and modified production
pathway, including numerical diagnostics, scale-floor policies, clipping,
replicate-pair sampling, group audits, aggregation, latent replicate structure,
unique holdout selection, backend-status parsing, neighbour-selection auditing,
and file-based CLI integration.

A file-based end-to-end test runs:

```text
cpatk-preprocess -> cpatk-aggregate -> cpatk-classical
```

Validation completed successfully:

```text
269 full unittest tests passed
20 v0.2.35 focused tests passed
33 combined v0.2.32-v0.2.35 regression tests passed
compileall passed
wheel build and wheel import passed
all v0.2.35 Slurm/collector scripts passed bash -n
synthetic latent operational smoke run completed
```

Newly added Python lines were checked for tabs, trailing whitespace, and line
length. Existing package behaviour remains covered by the full historical test
suite.

## Interpretation

These changes make the large multi-dataset workflow safer and faster, but they
do not guarantee biological integration. Source prediction, compound retrieval,
PCA dominance, holdout retrieval, and numerical diagnostics must still be
reviewed. Missing compartments or source-specific feature blocks remain a major
risk and should be treated as a data-design issue rather than something a latent
model can automatically correct.
