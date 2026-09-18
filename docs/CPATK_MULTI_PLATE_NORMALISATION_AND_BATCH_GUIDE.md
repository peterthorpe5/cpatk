# CPATK multi-plate and multi-source guide

Version: 0.2.38

## Why identity comes first

Independent CellProfiler exports commonly restart `ImageNumber`. A valid image
key must therefore include enough context to remain unique, normally source and
plate as well as image identity. Never concatenate object tables from
independent exports and merge them solely on `ImageNumber`.

Recommended image-level key:

```text
Metadata_Profile_Source,Metadata_Plate,ImageNumber,Metadata_Well
```

Use only the columns available and stable in the project, but retain at least
one image/site identity field. Plate and well alone may not be unique when a
well has several sites.

## Preferred production pattern

For heterogeneous sources:

1. validate shared metadata;
2. inspect each CellProfiler export;
3. build profiles separately per export;
4. preprocess each source separately;
5. combine the preprocessed shared-feature matrices;
6. run joint biological and source/batch diagnostics.

This source-wise preprocessing pattern was used for the nine-source production
stress test. It avoids creating a very large union matrix in which missing
compartments from one source are imputed from unrelated sources.

## Validate metadata

```bash
cpatk-metadata \
  --metadata_table metadata/raw_plate_map.tsv \
  --output_dir results/00_metadata \
  --plate_column Assay_Plate_Barcode \
  --well_column Destination_Well \
  --source_plate_column Source_Plate_Barcode \
  --source_well_column Source_Well \
  --duplicate_policy error
```

The assay/destination plate and well must match the imaged material. Source or
library wells are annotation keys and must not silently replace assay wells.

## Build each export safely

```bash
cpatk-build-profiles \
  --input_dir raw_cellprofiler/source_a \
  --output_dir results/source_a/01_profiles \
  --metadata_table results/00_metadata/formatted_metadata.tsv \
  --image_merge_keys Metadata_Plate,ImageNumber \
  --aggregate_statistic median \
  --duplicate_image_policy error \
  --metadata_duplicate_policy error
```

CPATK uses the Image table as the backbone and aggregates object compartments
before merging. If object tables lack `Metadata_Plate`, CPATK can propagate it
from a unique Image-table `ImageNumber` mapping. An ambiguous mapping is a hard
error because the correct plate cannot be inferred.

Review:

- `profile_build_report.html`;
- `object_key_propagation_report.tsv`;
- `object_aggregation_report.tsv`;
- `metadata_merge_report.tsv`;
- the final duplicate-key audit.

## Preprocess per source

```bash
cpatk-preprocess \
  --input_table results/source_a/01_profiles/merged_profiles.tsv.gz \
  --output_dir results/source_a/02_preprocess \
  --metadata_columns Metadata_Plate,Metadata_Well,Metadata_Compound,Metadata_Dose \
  --reference_normalisation_method robust_z \
  --reference_column Metadata_Compound \
  --reference_values DMSO \
  --reference_group_columns Metadata_Plate \
  --replicate_group_columns Metadata_Compound,Metadata_Dose \
  --batch_report_columns Metadata_Plate
```

Run the same declared policy for every comparable source. Source-specific
deviations should be explicit and retained in the preprocessing reports.

## Combine preprocessed sources

```bash
cpatk-combine-profiles \
  --profile_tables results/source_a/02_preprocess/preprocessed.tsv.gz,results/source_b/02_preprocess/preprocessed.tsv.gz \
  --source_labels source_a,source_b \
  --output_dir results/03_combined \
  --key_columns Metadata_Profile_Source,Metadata_Plate,ImageNumber,Metadata_Well \
  --feature_join intersection \
  --duplicate_policy error
```

Choose feature policy deliberately:

- `intersection` is the conservative default for cross-source comparison;
- `union` preserves source-specific features but introduces structured
  missingness and needs stronger justification.

Do not treat a source-unique compartment as though it had been measured in all
other sources.

## Reference normalisation

Per-plate robust-z normalisation is useful when every plate has sufficient,
representative vehicle controls:

```text
normalised value = (value - control median) / control MAD
```

CPATK applies a configurable lower bound to unstable scale estimates and audits
clipping. Inspect control counts, zero/near-zero scales, numerical extremes and
before/after replicate behaviour. Median centring is a useful alternative when
control spread cannot be estimated reliably.

Avoid control-based scaling when controls are sparse, spatially biased or
measured under different acquisition conditions.

## Batch correction

CPATK supports:

- mean or median batch centring;
- optional `combat_location_scale` correction;
- before/after replicate and principal-component association diagnostics;
- explicit protected biological columns for confounding checks.

Example sensitivity analysis:

```bash
cpatk-preprocess \
  --input_table results/source_a/01_profiles/merged_profiles.tsv.gz \
  --output_dir results/source_a/02_preprocess_combat_sensitivity \
  --metadata_columns Metadata_Plate,Metadata_Well,Metadata_Compound,Metadata_Dose \
  --batch_correction_method combat_location_scale \
  --batch_column Metadata_Plate \
  --batch_protect_columns Metadata_Compound,Metadata_Dose \
  --replicate_group_columns Metadata_Compound,Metadata_Dose \
  --batch_report_columns Metadata_Plate
```

Do not correct a batch variable that is perfectly confounded with the biology
of interest. A method cannot distinguish plate from compound when every
compound occurs on only one plate.

## Diagnostics after combining

At minimum, compare:

- replicate correlations within and across sources;
- PCA/UMAP coloured by compound, plate and source;
- source/batch prediction and principal-component association;
- known negative and positive controls;
- numerical range and non-finite-value audits;
- nearest-neighbour biological recovery versus source recovery.

```bash
cpatk-batch \
  --input_table results/03_combined/combined_profiles.tsv.gz \
  --output_dir results/04_batch \
  --metadata_columns Metadata_Profile_Source,Metadata_Plate,Metadata_Compound \
  --batch_column Metadata_Profile_Source \
  --columns_to_test Metadata_Profile_Source,Metadata_Plate,Metadata_Compound
```

Strong source prediction is not automatically a software failure, especially
when libraries or biology differ by source. It does prevent a claim that the
combined space is source-invariant.

## Acquisition drift

Run object-level drift QC before aggregation when acquisition order is
available:

```bash
cpatk-drift-qc \
  --input_dir raw_cellprofiler/source_a \
  --output_dir results/source_a/00_drift_qc \
  --image_col ImageNumber
```

Plate normalisation does not necessarily remove within-plate temporal or
spatial drift.

## Reporting checklist

Record:

- source and plate counts;
- exact identity keys;
- object rows and image profiles per source;
- feature intersection/union policy;
- control-normalisation method and scale floors;
- batch-correction policy and protected columns;
- replicate and source-association results before and after correction;
- warnings for confounded or untestable designs;
- `runtime_info.tsv` and the CPATK release.
