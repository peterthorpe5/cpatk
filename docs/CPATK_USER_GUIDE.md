# CPATK user guide

Version: 0.2.38

## Purpose

CPATK is a reusable Cell Painting and high-content morphology toolkit. Its
primary aim is an auditable chain from identity and metadata checks through
profile construction, preprocessing, replicate/batch diagnostics, analysis and
HTML reporting.

The practical rule is:

```text
establish identity -> build per export -> preprocess defensibly -> combine deliberately -> analyse -> report
```

The commands are schema-flexible. Examples in this guide use conventional
`Metadata_*` names, but projects can supply their own metadata and feature
columns explicitly.

## Suggested result layout

```text
project/
  inputs/
  results/
    00_metadata/
    01_profiles/
    02_preprocess/
    03_combined/
    04_classical/
    05_stability/
    06_batch/
    07_visualisation/
    08_neighbours/
    09_moa/
    10_explain/
    11_contrastive_learning/
    12_report/
```

Independent sources may have their own `01_profiles` and `02_preprocess`
folders before a joint `03_combined` matrix.

## Install and verify

```bash
python -m pip install -e .
cpatk-runtime-info --output runtime_info.tsv
python -m pytest -q
```

Optional extras:

```bash
python -m pip install -e ".[interactive]"   # Plotly HTML
python -m pip install -e ".[parquet]"       # Parquet
python -m pip install -e ".[contrastive]"   # PyTorch/native contrastive
```

The base package does not require PyTorch or Plotly.

## Stage 0: inventory inputs

```bash
cpatk-inspect \
  --input_dir inputs/cellprofiler \
  --output_dir results/00_inspect \
  --recursive
```

Review which table is image level, which are object compartments, whether
`ImageNumber` restarts, and which plate/well fields are actually present.

## Stage 1: validate metadata

```bash
cpatk-metadata \
  --metadata_table inputs/platemap.tsv \
  --output_dir results/00_metadata \
  --plate_column AssayPlate \
  --well_column DestinationWell \
  --source_plate_column SourcePlate \
  --source_well_column SourceWell \
  --duplicate_policy error
```

Use `formatted_metadata.tsv` downstream. Always distinguish the imaged assay
plate/well from source-library plate/well annotations. Keep duplicate handling
at `error` until the duplicate report has been reviewed.

## Stage 2: build profiles

```bash
cpatk-build-profiles \
  --input_dir inputs/cellprofiler/source_a \
  --output_dir results/source_a/01_profiles \
  --metadata_table results/00_metadata/formatted_metadata.tsv \
  --image_merge_keys Metadata_Plate,ImageNumber \
  --aggregate_statistic median \
  --duplicate_image_policy error \
  --metadata_duplicate_policy error
```

CPATK aggregates each object compartment to the selected image key before
joining it to the Image-table backbone. It does not join Cell, Cytoplasm and
Nuclei rows by assuming that their object numbers are equivalent.

For independent exports whose `ImageNumber` restarts, build each export
separately. Composite-key building is supported, including propagation of
plate/well keys from an unambiguous Image-table mapping, but the source-wise
route remains easiest to audit.

## Stage 3: preprocess

A conservative baseline is:

```bash
cpatk-preprocess \
  --input_table results/source_a/01_profiles/merged_profiles.tsv.gz \
  --output_dir results/source_a/02_preprocess_baseline \
  --metadata_columns Metadata_Plate,Metadata_Well,Metadata_Compound,Metadata_Dose \
  --imputation_method median \
  --scaling_method robust \
  --replicate_group_columns Metadata_Compound,Metadata_Dose \
  --batch_report_columns Metadata_Plate
```

When every plate has adequate vehicle controls, compare a reference-normalised
strategy:

```bash
cpatk-preprocess \
  --input_table results/source_a/01_profiles/merged_profiles.tsv.gz \
  --output_dir results/source_a/02_preprocess_dmso \
  --metadata_columns Metadata_Plate,Metadata_Well,Metadata_Compound,Metadata_Dose \
  --reference_normalisation_method robust_z \
  --reference_column Metadata_Compound \
  --reference_values DMSO \
  --reference_group_columns Metadata_Plate \
  --replicate_group_columns Metadata_Compound,Metadata_Dose \
  --batch_report_columns Metadata_Plate
```

Select a strategy by inspecting numerical stability, control behaviour,
replicate consistency and technical association together. The strategy score
is supporting evidence, not an automatic selector.

## Stage 4: combine sources

```bash
cpatk-combine-profiles \
  --profile_tables results/source_a/02_preprocess_dmso/preprocessed.tsv.gz,results/source_b/02_preprocess_dmso/preprocessed.tsv.gz \
  --source_labels source_a,source_b \
  --output_dir results/03_combined \
  --key_columns Metadata_Profile_Source,Metadata_Plate,ImageNumber,Metadata_Well \
  --feature_join intersection \
  --duplicate_policy error
```

Use a shared feature intersection for the main heterogeneous analysis unless
there is a specific reason to retain source-only features.

## Stage 5: classical analysis

```bash
cpatk-classical \
  --input_table results/03_combined/combined_profiles.tsv.gz \
  --output_dir results/04_classical \
  --metadata_columns Metadata_Profile_Source,Metadata_Plate,Metadata_Compound,Metadata_Dose \
  --id_column Metadata_Compound \
  --colour_column Metadata_Compound \
  --cluster_group_columns Metadata_Compound \
  --threads 8
```

Treat PCA/UMAP, clusters and nearest neighbours as exploratory structure. Read
them alongside replicate and batch evidence.

## Stage 6: replicate and batch diagnostics

```bash
cpatk-stability \
  --input_table results/03_combined/combined_profiles.tsv.gz \
  --output_dir results/05_stability \
  --metadata_columns Metadata_Profile_Source,Metadata_Plate,Metadata_Compound,Metadata_Dose \
  --replicate_group_columns Metadata_Compound,Metadata_Dose \
  --n_bootstraps 100 \
  --n_permutations 100

cpatk-batch \
  --input_table results/03_combined/combined_profiles.tsv.gz \
  --output_dir results/06_batch \
  --metadata_columns Metadata_Profile_Source,Metadata_Plate,Metadata_Compound,Metadata_Dose \
  --batch_column Metadata_Profile_Source \
  --columns_to_test Metadata_Profile_Source,Metadata_Plate,Metadata_Compound \
  --threads 8
```

If treatment is nested within batch, CPATK can flag the design problem but no
correction can separate the two effects reliably.

## Optional downstream layers

Use these only when the data and question support them:

- `cpatk-visualise`: additional static and interactive views;
- `cpatk-neighbours`: focused query-neighbour analysis;
- `cpatk-moa`: labelled or anchor-based mechanism-style comparisons;
- `cpatk-ml`: supervised classification with explicit validation;
- `cpatk-explain`: global or local feature attribution;
- `cpatk-contrastive`: CPATK-native supervised contrastive learning;
- `cpatk-clipn --backend_module clipn`: explicit external CLIPn comparison.

Feature importance and neighbourhood similarity are not causal evidence.
Single-class phenotype labels can validate execution but cannot validate
mechanism discrimination.

## Native contrastive learning

Use a replicate-preserving matrix with repeated positive labels:

```bash
cpatk-contrastive \
  --dataset source_a=results/source_a/02_preprocess_dmso/preprocessed.tsv.gz \
  --dataset source_b=results/source_b/02_preprocess_dmso/preprocessed.tsv.gz \
  --output_dir results/11_contrastive_learning \
  --id_column Metadata_Compound \
  --native_positive_column Metadata_Compound \
  --native_domain_column Dataset \
  --validation_fraction 0.15 \
  --early_stopping \
  --run_compound_holdout_validation \
  --threads 8
```

The main validation query is genuine held-out validation profiles retrieving
from the training pool. Interpret observed retrieval beside its chance
expectation and check whether compounds actually cross independent domains.

## Final reporting

Every major CPATK stage writes its own HTML report. Create a project-level
index with:

```bash
cpatk-report \
  --output_html results/12_report/CPATK_analysis_report.html \
  --title "Cell Painting analysis" \
  --auto_plot_root results \
  --table "Preprocessing=results/source_a/02_preprocess_dmso/preprocessing_summary.tsv" \
  --table "Batch diagnostics=results/06_batch/batch_summary.tsv"
```

Keep the report with its `report_assets` and result folders so relative links
remain valid. Archive the full TSV/TSV.GZ tables as well as the HTML; previews
are intentionally bounded.

## Minimum handover record

For each analysis retain:

- CPATK version and `runtime_info.tsv`;
- exact commands or batch script;
- metadata, image and combined profile keys;
- preprocessing settings and selected strategy;
- warning/audit tables, not only successful plots;
- random seeds, thread count and optional dependency versions;
- the stage reports and final HTML index;
- a clear distinction between software execution and biological validation.
