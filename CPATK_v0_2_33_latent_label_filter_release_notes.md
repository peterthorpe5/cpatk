# CPATK v0.2.33 release notes

## Purpose

CPATK v0.2.33 is a targeted hardening release after reviewing the v0.2.32 mitotox native-contrastive run. The main issue was that non-biological labels, especially `empty`, could be treated as ordinary supervised contrastive positive classes. In the mitotox data this label dominated the training set and could distort latent diagnostics.

## Main changes

### Native contrastive label filtering

The CPATK-native contrastive backend now supports ignored positive labels. These rows are still encoded and retained in the latent table, but they are excluded from supervised contrastive training and from whole-compound holdout selection.

Default ignored labels are:

```text
empty,blank,missing,none,na,nan
```

New `cpatk-latent` options:

```bash
--native_ignore_positive_values empty,blank,missing,none,na,nan
--native_ignore_positive_values_file labels_to_ignore.txt
--native_train_on_all_positive_values
```

The final option disables the default ignore filter and trains on every repeated label.

### Improved audit outputs

The positive-label report now records:

```text
normalised_positive_label
excluded_from_contrastive_training
exclusion_reason
usable_for_contrastive_training
```

The native training summary now records:

```text
n_profiles_excluded_ignored_positive_values
ignored_positive_values
nearest_neighbour_same_trainable_positive_label_rate
```

### Compound-holdout validation update

Whole-compound holdout validation now excludes ignored labels from the candidate holdout groups. This prevents categories such as `empty` from being selected as if they were biological compounds.

### Real-compound diagnostics

Latent diagnostics now include a non-ignored same-ID retrieval metric when ignored labels are configured:

```text
nearest_neighbour_same_id_rate_non_ignored
n_non_ignored_top1_pairs
```

### Shell updates

The malaria, mitotox and multi-dataset v0.2.33 shells now pass:

```bash
--native_ignore_positive_values "${NATIVE_IGNORE_POSITIVE_VALUES}"
```

with a default of:

```bash
NATIVE_IGNORE_POSITIVE_VALUES="empty,blank,missing,none,na,nan"
```

This is most important for mitotox and the large multi-dataset run.

## Validation performed

The following checks passed in the sandbox:

```text
python -m compileall -q cpatk tests
python -m unittest tests.test_cpatk_v0_2_33 -v
python -m unittest tests.test_cpatk_v0_2_26 tests.test_cpatk_v0_2_32 tests.test_cpatk_v0_2_33 -v
bash -n run_mitotox_cpatk_v0_2_33_fast_tmp_parquet.sh
bash -n run_malaria_cpatk_v0_2_33_fast_tmp_parquet.sh
bash -n run_cpatk_v0_2_33_multidataset_stb_selleck_mitotox_full_sge.sh
bash -n collect_cpatk_multidataset_review_bundle_v0_2_33.sh
```

The focused regression test set contained 15 tests and passed. I am not claiming a clean full-package `unittest discover` run because older long-running tests have previously timed out in the sandbox.

## Recommended use

For mitotox and the multi-dataset run, use v0.2.33 rather than v0.2.32 if possible. The change is specifically designed to prevent `empty` wells from dominating supervised contrastive training while preserving those rows for reporting and QC.
