# CPATK native contrastive-learning guide

## Scope

CPATK includes a native supervised contrastive-learning backend for integrating
preprocessed Cell Painting profiles. It is implemented in CPATK and is not the
published external CLIPn package. From v0.2.36, native outputs use the
`contrastive_learning` namespace. The `clipn` name is reserved for runs that
explicitly request the external published implementation.

Contrastive learning is optional. Metadata validation, profile construction,
preprocessing, replicate QC, numerical diagnostics, PCA, neighbourhood analysis
and batch/source diagnostics should be reviewed first. A latent representation
should be treated as exploratory when biological retrieval is weak, source
retrieval is strong, or the input does not contain repeated biological labels.

## Commands and namespaces

Use either of these commands for CPATK-native learning:

```bash
cpatk-contrastive --datasets_csv datasets.tsv --output_dir results/12_contrastive_learning
cpatk-latent --datasets_csv datasets.tsv --output_dir results/12_contrastive_learning
```

Both select `cpatk_contrastive` by default. Use the following only when the
external published package is installed and deliberately requested:

```bash
cpatk-clipn --backend_module clipn --datasets_csv datasets.tsv --output_dir results/12_external_clipn
```

Native files include:

```text
contrastive_learning_latent.tsv.gz
contrastive_learning_training_loss.tsv
contrastive_learning_training_summary.tsv
contrastive_learning_positive_label_report.tsv
contrastive_learning_split_report.tsv
contrastive_learning_validation_to_train_summary.tsv
contrastive_learning_validation_to_train_neighbours.tsv
contrastive_learning_diagnostic_summary.tsv
contrastive_learning_quality_warnings.tsv
contrastive_learning_backend_provenance.tsv
contrastive_learning_report.html
```

## Input design

The input should be a preprocessed, finite numeric profile matrix. Each dataset
must use the same ordered feature set. CPATK aligns the shared feature
intersection defensively and records feature-presence and preprocessing audits.

Supervised contrastive learning needs repeated positive labels. For Cell
Painting, `cpd_id` is normally the positive-pair column. A compound represented
by only one profile cannot provide a supervised positive pair. Use a
replicate-preserving input unit, such as plate/well or plate/compound profiles,
rather than collapsing every compound to a single row before training.

Control-like labels such as `empty` and `blank` are encoded and reported but are
excluded from supervised training by default. This prevents a very large empty
class from dominating the loss. Change this only for a clearly justified assay.

## Native model

The native encoder is a configurable multilayer perceptron with nonlinear
activation, layer or batch normalisation, dropout and a row-normalised latent
output. Training uses a supervised contrastive objective and AdamW optimisation.
The implementation includes:

- label-balanced mini-batches with at least two profiles per sampled label;
- cross-domain positive sampling when the same label appears in several
  datasets, plates or batches;
- optional training-only feature dropout and Gaussian jitter;
- a reproducible train/validation split that preserves domain diversity where
  possible;
- early stopping on sampled validation loss when validation positive pairs are
  available;
- best-model restoration before final encoding;
- finite-value and configuration validation before model allocation;
- CPU or CUDA execution with recorded software and device provenance.

Feature dropout and Gaussian jitter are disabled by default. They are useful
sensitivity options, not assumptions that augmentation must improve every Cell
Painting dataset.

## Domain-aware training

`--native_domain_column` identifies the technical or acquisition domain used by
sampling and diagnostics. `Dataset` is the default. When a positive label is
represented in multiple domains, CPATK can sample its positive profiles from
different domains. This reduces the incentive to solve the contrastive task by
memorising source-specific structure.

```bash
--native_domain_column Dataset \
--native_cross_domain_positive_fraction 1.0
```

Cross-domain sampling cannot remove confounding that is inherent in the study
design. If compounds occur in only one dataset, their compound identity and
dataset identity cannot be separated statistically. CPATK reports this rather
than presenting domain mixing as proven biological integration.

## Validation and retrieval metrics

The primary native validation is validation-to-training retrieval. Held-out
validation profiles query only training profiles; they cannot retrieve
themselves or another validation profile. CPATK reports:

- top-one same-positive-label retrieval;
- mean top-k same-positive-label fraction;
- the random expectation implied by the observed label frequencies;
- fold enrichment over random expectation;
- chance-adjusted retrieval;
- same-domain retrieval and its random expectation;
- cross-domain same-label retrieval where another domain is available.

All-row nearest-neighbour metrics remain useful descriptive diagnostics, but can
be optimistic because training profiles participated in optimisation.

## Whole-compound holdout

Whole-compound holdout is a separate stress test. Entire positive-label groups
are excluded from training and then encoded to assess their internal cohesion.
It does not test retrieval of a held-out compound against a training profile of
the same compound, because no such profile exists in training.

By default, DMSO, empty, blank, missing, control-like labels and very large
groups are excluded from holdout selection. This prevents a holdout repeat from
being dominated by a large vehicle-control group.

```bash
--run_compound_holdout_validation \
--compound_holdout_repeats 3 \
--compound_holdout_excluded_values DMSO,empty,blank,control,negative_control,vehicle \
--compound_holdout_max_profiles_per_group 250
```

Use row-level validation as the primary model diagnostic and whole-compound
holdout as a stricter secondary assessment.

## Interpretation

A useful latent representation should show biological retrieval above its
label-frequency-matched random expectation without stronger technical-domain
retrieval. Review at least:

1. validation-to-training same-label fold enrichment and chance-adjusted rate;
2. cross-domain same-label retrieval;
3. same-dataset and same-batch retrieval relative to chance;
4. training/validation loss and stopping reason;
5. positive-label replication and exclusions;
6. whole-compound holdout results;
7. agreement with classical PCA, replicate QC and feature-space neighbours.

A low raw retrieval percentage can still be meaningful when thousands of
labels make random retrieval extremely unlikely. Conversely, a high raw
percentage can be misleading when one class dominates the dataset. Chance-
normalised metrics are therefore reported alongside raw rates.

## Known limitations

The native method cannot resolve study-design confounding when biological labels
and datasets are inseparable. Missing whole compartments or source-specific
feature blocks can also make dataset identity the easiest signal to learn.
Weak biological signal can produce a large gap between all-row and held-out
retrieval. These cases should trigger caution, not more aggressive model tuning
until the input design and preprocessing have been reviewed.

The external published CLIPn implementation remains available for explicit
comparison. It is not the default because the inspected implementation lacked
several safeguards used by CPATK, including a genuinely nonlinear encoder in the
reviewed code path, robust mini-batch iteration, held-out validation, early
stopping on validation loss, comprehensive input validation, detailed logging,
and unit-test coverage. CPATK reports external-backend provenance and does not
label PCA fallback as CLIPn output.
