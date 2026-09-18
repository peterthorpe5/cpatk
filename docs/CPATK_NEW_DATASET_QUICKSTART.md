# Starting a new Cell Painting dataset with CPATK

Version: 0.2.38

This is the start-here guide for an unseen dataset. It assumes that CellProfiler
has produced an Image table and zero or more object-compartment tables. It does
not assume particular compartments, plate names, compounds or metadata labels.

## Before running anything

Answer four questions:

1. What is one analysis row: image/site, well, compound aggregate or another
   unit?
2. Does `ImageNumber` restart in each plate or export?
3. Which columns identify the imaged assay plate and well?
4. Which columns describe biological treatment, controls, dose, batch and
   replicates?

If the first three are unclear, do not merge tables yet.

## 1. Create a simple project layout

```text
my_project/
  inputs/
    cellprofiler/
      source_a/
      source_b/
    metadata/
      metadata.tsv
  results/
```

Keep independent CellProfiler exports in separate folders. This is important
when `ImageNumber` restarts.

## 2. Inspect every export

```bash
cpatk-inspect \
  --input_dir my_project/inputs/cellprofiler/source_a \
  --output_dir my_project/results/source_a/00_inspect \
  --recursive
```

Confirm:

- exactly which file is the Image/profile backbone;
- which files are object compartments;
- row and column counts are plausible;
- `ImageNumber` and any site identifiers exist where expected;
- the Image table contains plate and well fields, or can be matched to them;
- no macOS sidecars or unrelated result tables have been mistaken for inputs.

**Review gate:** do not proceed until image identity can be stated in one
sentence, for example, “an image is uniquely identified by
`Metadata_Plate + ImageNumber` within source A”.

## 3. Format the metadata as TSV

Start from
[`examples/new_dataset_metadata_template.tsv`](../examples/new_dataset_metadata_template.tsv).
A populated illustration is in
[`examples/new_dataset_metadata_example.tsv`](../examples/new_dataset_metadata_example.tsv).

Use one metadata row per unique assay plate/well treatment. Several imaging
sites in the same well normally share this one metadata row; site identity
comes from the CellProfiler Image table.

### Recommended columns

| Column | Status | Meaning |
|---|---|---|
| `Metadata_Plate` | required | Plate that was actually imaged |
| `Metadata_Well` | required | Well that was actually imaged, preferably `A01` form |
| `cpd_id` | strongly recommended | Stable treatment/compound identifier; use the same value for true replicates |
| `compound_name` | recommended | Human-readable name, separate from the stable ID |
| `Metadata_Control_Type` | recommended | Explicit value such as `vehicle`, `positive_control`, `blank` or `treatment` |
| `Metadata_Dose` | recommended | Numeric dose only |
| `Metadata_Dose_Unit` | recommended | Unit such as `uM`; keep it separate from the numeric dose |
| `Metadata_Batch` | recommended | Experimental or acquisition batch, not a biological class |
| `Metadata_Biological_Replicate` | recommended | Independent biological replicate identifier |
| `Metadata_Source_Plate` | optional | Library/robot/source plate used for annotation |
| `Metadata_Source_Well` | optional | Library/robot/source well used for annotation |
| `cpd_type` | optional | Genuine known phenotype/MOA class; leave blank when unknown |

Add separate columns for donor, cell line, timepoint, technical replicate,
acquisition run or other design variables. Do not combine several concepts in
one string if they will need to be tested separately.

### Formatting rules

- Save as UTF-8 tab-separated text (`.tsv`), not an Excel-only workbook.
- Use a single header row and no merged cells, colours-as-data or footnotes.
- Make every `Metadata_Plate + Metadata_Well` pair unique unless there is a
  documented additional key such as timepoint.
- Use canonical wells such as `A01`, not a mixture of `A1`, `a01` and `A-01`.
- Keep identifiers as text; do not allow spreadsheet software to rewrite them
  as dates or scientific notation.
- Put numeric doses in `Metadata_Dose` and units in `Metadata_Dose_Unit`.
- Use blanks for genuinely unavailable optional annotations. Do not write
  invented MOA labels to avoid missing values.
- Remove an optional key column entirely when it does not apply (for example,
  remove both source-plate/source-well columns for a project with no source
  plate map); do not fill it with a fake constant.
- Label controls explicitly. A DMSO well should not have a missing compound ID
  if DMSO is the replicate/control group used downstream.
- Do not use source/library well as the assay well. They answer different
  questions.
- Do not add `ImageNumber` to a well-level plate map unless it is a verified
  image-level mapping.

### Minimum metadata example

```text
Metadata_Plate  Metadata_Well  cpd_id    compound_name       Metadata_Control_Type  Metadata_Dose  Metadata_Dose_Unit  Metadata_Batch
PLATE_001       A01            DMSO      DMSO                vehicle                0              uM                  BATCH_01
PLATE_001       B01            CMPD_001  Example compound A  treatment              0.1            uM                  BATCH_01
```

The real file must contain tab characters. The aligned display above is only
for explanation.

## 4. Validate metadata before profile building

For the canonical template:

```bash
cpatk-metadata \
  --metadata_table my_project/inputs/metadata/metadata.tsv \
  --output_dir my_project/results/00_metadata \
  --plate_column Metadata_Plate \
  --well_column Metadata_Well \
  --source_plate_column Metadata_Source_Plate \
  --source_well_column Metadata_Source_Well \
  --duplicate_policy error
```

If source fields do not exist, omit the two source-column arguments.

Review these outputs:

- `metadata_validation_report.html`;
- `formatted_metadata.tsv`;
- `metadata_key_validation.tsv`;
- `metadata_alias_report.tsv`;
- `explicit_key_column_report.tsv`;
- `metadata_annotation_merge_report.tsv` when annotations were merged.

**Review gate:** the row count is expected, assay plate/well keys are complete
and unique, controls are correctly labelled, and annotation merges have no
unexplained unmatched rows.

Use `formatted_metadata.tsv`, not the original spreadsheet, for profile
building.

## 5. Choose the profile-building route

| Input situation | Recommended route |
|---|---|
| One export; `ImageNumber` globally unique | One build; `ImageNumber` may be sufficient |
| One export; identity is plate-specific | One build with `Metadata_Plate,ImageNumber` |
| Several independent exports; `ImageNumber` restarts | Build each source separately, then combine |
| Object tables lack plate but Image table maps each `ImageNumber` to one plate | Use composite keys; review propagation audit |
| The same `ImageNumber` maps to several plates and objects lack plate | Stop: the object rows cannot be disambiguated safely |

Conservative source-specific command:

```bash
cpatk-build-profiles \
  --input_dir my_project/inputs/cellprofiler/source_a \
  --output_dir my_project/results/source_a/01_profiles \
  --metadata_table my_project/results/00_metadata/formatted_metadata.tsv \
  --image_merge_keys Metadata_Plate,ImageNumber \
  --aggregate_statistic median \
  --duplicate_image_policy error \
  --metadata_duplicate_policy error
```

Review:

- `profile_build_report.html`;
- final profile row count versus Image-table row count;
- unmatched metadata count;
- duplicate combined keys;
- object-key propagation conflicts;
- object rows and retained feature counts per compartment.

**Review gate:** no unexplained row multiplication, key collision or metadata
loss.

## 6. Run a conservative preprocessing baseline

```bash
cpatk-preprocess \
  --input_table my_project/results/source_a/01_profiles/merged_profiles.tsv.gz \
  --output_dir my_project/results/source_a/02_preprocess_baseline \
  --metadata_columns Metadata_Plate,Metadata_Well,cpd_id,compound_name,Metadata_Control_Type,Metadata_Dose,Metadata_Batch \
  --imputation_method median \
  --scaling_method robust \
  --replicate_group_columns cpd_id,Metadata_Dose \
  --batch_report_columns Metadata_Plate,Metadata_Batch
```

This baseline avoids assuming that DMSO normalisation or batch correction is
appropriate. Review `preprocessing_report.html`, removed rows/features,
missingness, replicate summaries, numerical warnings and batch association.

If every plate has enough representative vehicle wells, compare a second run
with:

```text
--reference_normalisation_method robust_z
--reference_column cpd_id
--reference_values DMSO
--reference_group_columns Metadata_Plate
```

Do not choose the more complex strategy only because it has a higher heuristic
score. Confirm that numerical range, replicate consistency and control
behaviour are credible.

## 7. Combine independent sources

After preprocessing every source with the declared policy:

```bash
cpatk-combine-profiles \
  --profile_tables my_project/results/source_a/02_preprocess_baseline/preprocessed.tsv.gz,my_project/results/source_b/02_preprocess_baseline/preprocessed.tsv.gz \
  --source_labels source_a,source_b \
  --output_dir my_project/results/03_combined \
  --key_columns Metadata_Profile_Source,Metadata_Plate,ImageNumber,Metadata_Well \
  --feature_join intersection \
  --duplicate_policy error
```

Use `intersection` as the default for heterogeneous sources. Inspect the HTML
combine report and feature-presence table before analysis.

## 8. Run a first interpretable analysis

Start with classical, replicate and batch diagnostics:

```bash
cpatk-classical \
  --input_table my_project/results/03_combined/combined_profiles.tsv.gz \
  --output_dir my_project/results/04_classical \
  --metadata_columns Metadata_Profile_Source,Metadata_Plate,Metadata_Well,cpd_id,Metadata_Dose,Metadata_Batch \
  --id_column cpd_id \
  --colour_column cpd_id \
  --cluster_group_columns cpd_id \
  --threads 8

cpatk-stability \
  --input_table my_project/results/03_combined/combined_profiles.tsv.gz \
  --output_dir my_project/results/05_stability \
  --metadata_columns Metadata_Profile_Source,Metadata_Plate,Metadata_Well,cpd_id,Metadata_Dose,Metadata_Batch \
  --replicate_group_columns cpd_id,Metadata_Dose \
  --n_bootstraps 100 \
  --n_permutations 100

cpatk-batch \
  --input_table my_project/results/03_combined/combined_profiles.tsv.gz \
  --output_dir my_project/results/06_batch \
  --metadata_columns Metadata_Profile_Source,Metadata_Plate,cpd_id,Metadata_Dose,Metadata_Batch \
  --batch_column Metadata_Profile_Source \
  --columns_to_test Metadata_Profile_Source,Metadata_Plate,Metadata_Batch,cpd_id \
  --threads 8
```

For a one-source project, point these commands at that source's preprocessed
table instead of a combined table.

## 9. Create the project HTML index

```bash
cpatk-report \
  --output_html my_project/results/CPATK_analysis_report.html \
  --title "New Cell Painting dataset" \
  --auto_plot_root my_project/results \
  --table "Metadata validation=my_project/results/00_metadata/metadata_key_validation.tsv" \
  --table "Preprocessing=my_project/results/source_a/02_preprocess_baseline/preprocessing_summary.tsv"
```

Install `.[interactive]` for interactive Plotly assets. Without it, CPATK still
writes the stage HTML reports and static PDF/SVG figures.

## Common metadata mistakes

| Symptom | Likely cause | Action |
|---|---|---|
| Many unmatched wells | `A1`/`A01` mismatch or wrong well type | Validate metadata and inspect raw/canonical well columns |
| Plausible but wrong compounds | Source well used as assay well | Set assay and source columns explicitly |
| Row count grows after merge | Duplicate metadata key | Keep duplicate policy at `error` and fix the plate map |
| Plate looks like compound in PCA | Treatment nested within plate | Report confounding; do not assume correction can recover truth |
| DMSO scaling creates huge values | Too few controls or near-zero MAD | Review scale-floor and clipping audits; prefer baseline/centring if necessary |
| Cross-domain retrieval unavailable | Compounds occur in only one domain | Treat it as structurally untestable, not as zero performance |

## Minimum new-dataset handover

Keep:

- the original and `formatted_metadata.tsv` files;
- an explanation of assay and source plate/well fields;
- the exact image/profile key per source;
- all commands or the batch script;
- `runtime_info.tsv`;
- every stage's warning/audit tables;
- the final HTML report and its assets;
- a note distinguishing completed software execution from validated biological
  interpretation.
