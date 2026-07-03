# CPATK v0.2.32 — compound-holdout latent validation and benchmark hardening

Date: 2026-06-30

## Summary

CPATK v0.2.32 builds on v0.2.31 after the comprehensive synthetic validation exposed three important issues:

1. missing-compartment/source-linked feature blocks can break the native contrastive backend;
2. no-biology high-batch negative controls need clearer decision wording and leakage warnings;
3. real datasets would benefit from a stricter validation mode where whole compounds/positive groups are held out from native contrastive training.

This release adds a new optional whole-compound holdout validation mode for `cpatk-latent` / `cpatk-clipn` when using the CPATK-native contrastive backend.

## Important method note

There are two different validation questions:

- **row-level validation within compounds**: hold out some profiles/images from compounds that remain in training. This asks whether replicate profiles generalise for known compounds.
- **whole-compound holdout validation**: exclude all profiles for selected compounds from supervised contrastive training, then encode those held-out compounds. This asks whether the learned representation still gives coherent embeddings for unseen compounds.

Whole-compound holdout is stricter, but it cannot use same-compound retrieval against the training set because those compounds are absent from training. Therefore v0.2.32 reports:

- held-out internal same-compound nearest-neighbour rate;
- held-out internal same-label/MOA nearest-neighbour rate, when labels exist;
- held-out internal same-dataset and same-batch rates;
- held-out-to-train same-label/MOA rate, when labels exist;
- held-out-to-train same-dataset and same-batch rates.

High same-dataset or same-batch rates are treated as leakage warnings.

## New `cpatk-latent` / `cpatk-clipn` options

```bash
--run_compound_holdout_validation
--compound_holdout_column cpd_id
--compound_holdout_fraction 0.20
--compound_holdout_repeats 5
--compound_holdout_seed 42
--compound_holdout_min_profiles 4
```

The holdout column defaults to `--native_positive_column` if set, otherwise `--id_column`.

## New latent outputs

When `--run_compound_holdout_validation` is enabled, CPATK writes:

```text
compound_holdout_validation_group_report.tsv
compound_holdout_validation_selection_report.tsv
compound_holdout_validation_summary.tsv
compound_holdout_validation_neighbours.tsv
compound_holdout_validation_training_summary.tsv
compound_holdout_validation_split_report.tsv
```

## Missing-compartment / feature-block warnings

v0.2.32 adds feature-alignment warnings to the latent workflow:

```text
clipn_feature_alignment_warnings.tsv
```

This flags cases where:

- the shared feature intersection is a small fraction of the apparent feature union;
- one or more datasets are missing a large fraction of the apparent feature union.

This is important because the v0.2.31 synthetic validation showed that missing compartments/source-linked feature blocks can make native contrastive embeddings collapse towards dataset/source structure.

## Synthetic benchmark decision updates

The synthetic benchmark decision logic now:

- avoids describing no-biology high-batch negative controls as biology-present scenarios;
- warns when no-biology high-batch negative controls have high dataset/batch leakage even if compound retrieval remains low;
- adds a specific missing-compartment check for source domination and underperformance relative to raw features.

## Thread default hardening

The latent and synthetic benchmark CLIs now default `--threads` from `NSLOTS` or `THREADS` when available, rather than always defaulting to 1. Explicit `--threads` still takes precedence.

## Updated shells

This release includes:

```text
run_cpatk_v0_2_32_comprehensive_synthetic_latent_validation.sh
run_malaria_cpatk_v0_2_32_fast_tmp_parquet.sh
run_mitotox_cpatk_v0_2_32_fast_tmp_parquet.sh
```

The malaria and mitotox shells enable compound-holdout validation by default with three repeats. Override as needed:

```bash
RUN_COMPOUND_HOLDOUT_VALIDATION=0 qsub run_malaria_cpatk_v0_2_32_fast_tmp_parquet.sh
```

or increase repeats for a stronger run:

```bash
COMPOUND_HOLDOUT_REPEATS=10 qsub run_mitotox_cpatk_v0_2_32_fast_tmp_parquet.sh
```

## Validation performed

Focused validation passed:

```text
python -m compileall -q cpatk tests
python -m unittest tests.test_cpatk_v0_2_32 -v
python -m unittest tests.test_cpatk_v0_2_31 tests.test_cpatk_v0_2_32 -v
cpatk-latent compound-holdout CLI smoke test
bash -n run_cpatk_v0_2_32_comprehensive_synthetic_latent_validation.sh
bash -n run_malaria_cpatk_v0_2_32_fast_tmp_parquet.sh
bash -n run_mitotox_cpatk_v0_2_32_fast_tmp_parquet.sh
```

A full package-wide `unittest discover` is not claimed; older long-running/joblib tests have timed out in the sandbox environment.
