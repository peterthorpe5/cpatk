# CPATK v0.2.37 production release notes

## Purpose

CPATK v0.2.37 corrects a synthetic-benchmark validation-integrity issue found
while reviewing the v0.2.36 comprehensive benchmark. The native contrastive
backend itself had already created a genuine train/validation split before
model fitting, but the synthetic benchmark summary evaluated the completed
embedding using a second post-training split. Some rows treated as
"validation" by that second split had contributed to model fitting, inflating
scenario-level retrieval estimates.

## Corrected synthetic validation

The synthetic benchmark now:

1. Uses the native backend's genuine pre-training validation-to-training
   neighbours for native scenario metrics.
2. Evaluates ground-truth `cpd_id`, MOA, dataset and batch labels on those
   genuine held-out queries.
3. Writes `metric_source=native_internal_split` with the native benchmark
   metrics.
4. Calculates random expectations from the actual native training candidate
   pool.
5. Calculates fold-over-random and chance-adjusted retrieval for compound, MOA,
   dataset and batch labels.
6. Writes row-level split membership to
   `contrastive_learning_split_membership.tsv.gz`.
7. Retains the old second split only as explicitly labelled descriptive output:
   `contrastive_learning_posthoc_embedding_split_*`.
8. Excludes post-hoc split metrics from scenario pass/warn/fail decisions.
9. Uses a random-expectation-aware threshold for no-biology negative controls.

This changes reporting and benchmark decisions; it does not change the neural
network fitted by the v0.2.36 native contrastive backend.

## Automatic review-bundle collection

The v0.2.37 synthetic, malaria and mitotox Slurm scripts automatically run their
matching review collector after a successful workflow:

- `run_cpatk_v0_2_37_comprehensive_synthetic_latent_validation_slurm.sh`
- `run_malaria_cpatk_v0_2_37_fast_tmp_parquet_slurm.sh`
- `run_mitotox_cpatk_v0_2_37_fast_tmp_parquet_slurm.sh`

Automatic collection is enabled by default. Set:

```bash
AUTO_COLLECT_REVIEW_BUNDLE=0 sbatch <script>
```

to disable it. A collector failure is logged as a warning and does not erase or
invalidate a successfully completed analysis.

New collectors:

- `collect_cpatk_v0_2_37_synthetic_validation_bundle.sh`
- `collect_cpatk_v0_2_37_individual_review_bundle.sh`
- `collect_cpatk_multidataset_review_bundle_v0_2_37.sh`

## Compatibility

Legacy top-level files `native_contrastive_training_summary.tsv` and
`native_contrastive_quality_summary.tsv` are retained as small compatibility
copies. New code should use:

- `contrastive_learning_training_summary.tsv`
- `contrastive_learning_quality_summary.tsv`

The external published CLIPn implementation remains optional and is not used by
the supplied production validation scripts.

## Verification

- 286 historical and current unit/integration tests passed in four bounded
  batches.
- 4 dedicated v0.2.37 tests passed.
- The v0.2.37 end-to-end test runs a native no-biology synthetic benchmark from
  CLI invocation through scenario and decision outputs.
- The test asserts that the top-level native metric comes from
  `native_internal_split` and that post-hoc metrics are excluded.
- Python `compileall` passed.
- Ruff formatting and lint checks passed for all package source and v0.2.37
  tests.
- NumPy-style pydocstyle passed for all package source.
- `bash -n` passed for all v0.2.37 Slurm scripts and collectors.
- Both new collector types completed functional smoke tests and created valid
  tar.gz archives with SHA-256 files.
