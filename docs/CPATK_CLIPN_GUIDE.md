# CPATK external published CLIPn guide

Version: 0.2.38

## Scope

This guide applies only to the separately installed published CLIPn
implementation. CPATK-native supervised contrastive learning is documented in
`CPATK_CONTRASTIVE_LEARNING_GUIDE.md` and uses the
`contrastive_learning` namespace. The command `cpatk-clipn` and the
`external_clipn` namespace are reserved for an explicit external-backend run.

## Requirements

The external Python module must be importable in the active environment. Inputs
must already have defensible metadata, compatible biological features, finite
numeric values, adequate replicate structure and reviewed batch/source QC. The
external backend is optional and is not installed with CPATK.

## Example

```bash
cpatk-clipn \
  --backend_module clipn \
  --dataset reference1=results/reference1/preprocessed.tsv.gz \
  --dataset reference2=results/reference2/preprocessed.tsv.gz \
  --dataset query=results/query/preprocessed.tsv.gz \
  --output_dir results/12_external_clipn \
  --metadata_columns Metadata_Plate,Metadata_Well,Metadata_Compound,Metadata_MOA,Metadata_Batch,cpd_type \
  --mode integrate_all \
  --imputation_method median \
  --scaling_method robust \
  --n_neighbours 15 \
  --log_level INFO
```

External output tables use names such as:

```text
external_clipn_latent.tsv.gz
external_clipn_training_summary.tsv
external_clipn_training_loss.tsv
external_clipn_backend_provenance.tsv
external_clipn_diagnostic_summary.tsv
external_clipn_quality_warnings.tsv
external_clipn_nearest_neighbours.tsv
```

## Loss provenance

External backends expose different loss-table schemas. Review
`external_clipn_backend_provenance.tsv` rather than inferring semantics from a
generic loss field. v0.2.38 records `training_loss_source_column` plus explicit
train, validation and monitor loss summaries when those columns exist. Legacy
`final_training_loss` and `minimum_training_loss` remain for compatibility; a
generic backend `loss` column is their fallback when no explicit train-loss
column exists.

## Interpretation

Review the external embedding alongside classical PCA and neighbourhoods,
replicate QC, batch diagnostics, known controls and exact biological retrieval.
A visually separated UMAP is not evidence of biological integration. If CPATK
reports stronger dataset/source retrieval than biological-label retrieval, the
external latent result should be treated as source dominated.

## Why it is not the default

The published code path reviewed during CPATK development lacked several
production safeguards now used by the native backend, including a clearly
nonlinear encoder in the inspected model path, repeated mini-batch iteration,
held-out validation with best-model restoration, comprehensive defensive input
validation, detailed logging and unit-test coverage. The external adapter is
retained for transparent comparison, not presented as the preferred method.

## PCA fallback

`--allow_pca_fallback` may be used only to test downstream reporting when the
external dependency is unavailable. Fallback outputs use the
`latent_pca_fallback` namespace and must not be reported as CLIPn results.
