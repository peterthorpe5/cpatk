# CPATK v0.2.36 production release notes

## Purpose

CPATK v0.2.36 is a focused production, contrastive-learning, naming, and
source-documentation release. It follows the v0.2.35 nine-source stress test,
which processed 51.1 million object rows and 117,504 image profiles but showed
that native output names could be confused with published CLIPn and that latent
validation and reporting could be strengthened further.

## Clear separation from published CLIPn

The CPATK-native method is now presented as **CPATK native contrastive
learning**. Its default command and result namespace are:

```text
cpatk-contrastive
12_contrastive_learning/
contrastive_learning_*.tsv
```

`cpatk-latent` remains a general alias that selects the native backend by
default. `cpatk-clipn` is reserved for an explicitly requested external
published CLIPn implementation and writes `external_clipn_*` outputs.

The internal method identifier `cpatk_contrastive` is retained for provenance
and continuity with the existing synthetic benchmarks. It is not presented as
CLIPn. The deprecated Python function `run_clipn_workflow` creates legacy
in-memory aliases and hard links only when that old API is explicitly called;
normal v0.2.36 workflows write only the new namespace.

## Native contrastive-learning improvements

### Domain-aware positive sampling

Positive-pair mini-batches can now preferentially sample profiles of the same
compound from different datasets, plates, or batches. The domain is configured
with `--native_domain_column`; `Dataset` remains the default. The requested and
achieved cross-domain positive-group fractions are recorded per epoch.

This does not pretend to solve study-design confounding. When compounds occur in
only one source, compound and source identity remain inseparable and CPATK
reports that limitation through leakage diagnostics.

### Domain-aware validation splitting

Repeated positive labels are divided between training and validation while
retaining domain diversity in training where possible. The split report records
profile counts, domain counts, the selection strategy, and whether domain-aware
selection was possible for every label.

### Strict validation-to-training retrieval

After best-model restoration, validation profiles query training profiles only.
The diagnostic cannot be inflated by self-neighbours or by validation-to-
validation retrieval. New tables are:

```text
contrastive_learning_validation_to_train_summary.tsv
contrastive_learning_validation_to_train_neighbours.tsv
```

Reported metrics include top-one and mean top-k same-label retrieval, random
expectation under the observed label distribution, fold enrichment over random,
chance-adjusted retrieval, same-domain leakage, and cross-domain same-label
retrieval.

### Chance-normalised diagnostics

Raw retrieval percentages can be misleading when thousands of labels are
present or when one class dominates. CPATK now reports:

- observed same-label rate;
- label-frequency-matched random expectation;
- observed/random fold enrichment;
- chance-adjusted rate;
- corresponding domain-retrieval expectations;
- cross-domain retrieval when candidates exist in other domains.

### Optional training augmentation

Two conservative, training-only options are available:

```text
--native_feature_dropout_fraction
--native_gaussian_noise_std
```

Both default to zero. They are provided for controlled sensitivity analyses and
are not assumed to improve every Cell Painting dataset.

### Defensive configuration validation

The native configuration is validated before model allocation. Invalid latent
dimensions, layer sizes, dropout, temperature, learning rate, batch structure,
validation fraction, augmentation values, thread counts, and sampling fractions
fail with explicit errors.

Mini-batch samplers and augmentation helpers also validate their inputs directly
rather than relying only on upstream CLI validation.

### Control-aware whole-compound holdout

Whole-compound holdout excludes DMSO, empty, blank, missing, vehicle, control,
and negative-control groups by default. Very large groups can be excluded using
`--compound_holdout_max_profiles_per_group`, preventing one large control from
dominating a repeat. Repeat selections remain deterministic and distinct where
combinatorially possible.

Row-level validation-to-training retrieval remains the primary diagnostic.
Whole-compound holdout is a stricter secondary test of unseen-group cohesion.

## Aggregation and metadata safety

`cpatk-aggregate` now provides explicit metadata preservation policies:

```text
drop_nonconstant_columns
preserve_constant_groups
error
```

The production default drops a requested metadata column when it is not constant
within aggregation groups and records the decision. This prevents plate, well,
or image identifiers from being silently copied into a compound/source summary
where they have no unique value.

## Slurm and review-bundle updates

All current production scripts use University of Dundee Slurm directives:

```text
#SBATCH --account=barton
#SBATCH --partition=general
#SBATCH --qos=normal
#SBATCH --time=3-00:00:00
```

The scripts record `SLURM_JOB_GPUS`, `SLURM_GPUS_ON_NODE`, `SLURM_STEP_GPUS`,
and `CUDA_VISIBLE_DEVICES`, avoiding the incorrect zero-GPU provenance seen in
an earlier run. Current Slurm scripts are provided for the multi-dataset stress
test, malaria, mitotox, and comprehensive synthetic validation.

The v0.2.36 collector includes report assets and the principal batch-prediction,
PC-association, distance, contrastive-learning, holdout, and warning tables.

## Complete function documentation

Every function and method in the Python package now has a NumPy-style docstring.
The audit covers 490 functions and methods and requires:

- an imperative summary describing the function's purpose;
- a typed `Parameters` entry for every argument;
- `Returns` or `Yields` with the output type and meaning;
- `Raises` for explicitly raised exceptions;
- contextual descriptions of returned tables, arrays, masks, models and paths;
- no generic placeholder descriptions.

Documentation quality is enforced by `tests/test_cpatk_v0_2_36.py`. The package
also passes `pydocstyle --convention=numpy` and a full Ruff source check and Ruff formatting check.

## Tests and verification

The historical and current suite contains 283 tests. All passed when executed in
four bounded batches. This includes:

- all existing CPATK regression tests from the earliest package tests through
  v0.2.35;
- 13 dedicated v0.2.36 tests;
- documentation coverage across the complete package;
- native configuration and augmentation validation;
- domain-aware sampling and validation splitting;
- chance-corrected retrieval calculations;
- strict validation-to-training retrieval;
- control-aware holdout filtering;
- aggregation metadata policies;
- backend namespace separation;
- a real subprocess end-to-end test from two TSV inputs through
  `cpatk-contrastive` to latent tables, diagnostics, and HTML report.

Additional checks passed:

```text
python -m compileall
ruff check
pydocstyle --convention=numpy
bash -n for all v0.2.36 Slurm and collector scripts
wheel build
wheel installation and command-line import checks
```

## Interpretation policy

Native contrastive learning remains an optional analysis layer. CPATK does not
claim that a learned representation is superior merely because training
completed. Validation-to-training retrieval, chance expectations, domain
leakage, positive-label replication, holdout results, numerical diagnostics,
and agreement with classical analyses must be reviewed together.

The external published CLIPn implementation remains available for explicit
comparison. It is not the default because the reviewed implementation lacked
several safeguards used in CPATK, including a genuinely nonlinear encoder in
the inspected path, robust repeated mini-batch iteration, held-out validation,
best-model restoration, detailed input validation, comprehensive logging, and
unit-test coverage.
