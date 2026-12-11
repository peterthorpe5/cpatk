# Start a new Cell Painting dataset

Start with the table that identifies each imaged site, the object-compartment exports and the plate map. A physical well can have several sites. A segmented object belongs to one site. Decide which experimental block should be independent when measuring retrieval, usually an assay plate or donor.

## 1. Lay out the study

Run these commands from the CPATK checkout. Substitute the paths to your own exports and plate map. Existing CSV or Parquet exports can be used directly.

```bash
STUDY_DIR="$HOME/cpatk_studies/my_assay"
mkdir -p "$STUDY_DIR/raw/source_1"
cp examples/project.json "$STUDY_DIR/project.json"
cp examples/new_dataset_metadata_template.tsv "$STUDY_DIR/metadata.tsv"
```

Copy the matching Image, Cells and Nuclei tables, plus any other measured compartments, into `raw/source_1/`. Put independent exports in separate directories. Keep generated output, ground-truth files and plate maps outside the raw source directories. If two independent exports restart `ImageNumber`, add separate entries to the `sources` object in the configuration. Each name is a short label consisting of letters, digits, underscores or hyphens and must start with a letter or digit. The baseline assumes a physical well belongs to one export. Repeated acquisitions of the same physical well require an explicit acquisition design using the individual tools.

## 2. Fill in the plate map

Use one row per imaged assay plate/well. The [populated eight-well example](../examples/new_dataset_metadata_example.tsv) shows how assay addresses and library transfer addresses can differ. Its class labels are illustrative. Keep unknown classes blank.

| Field | Meaning |
|---|---|
| `Metadata_Plate`, `Metadata_Well` | Physical assay address. Use one consistent plate identifier and canonical wells such as A01. |
| `cpd_id`, `compound_name` | Stable treatment identity and its human-readable label. Use the same identifier for genuine replicates. |
| `Metadata_Control_Type` | Vehicle, positive control, blank or treatment according to the plate plan. |
| `Metadata_Dose`, `Metadata_Dose_Unit` | Numeric dose and unit in separate columns. |
| `Metadata_Batch`, `Metadata_Biological_Replicate` | Experimental batch and independent biological replicate. Imaging fields within a well are technical subsamples. |
| `Metadata_Source_Plate`, `Metadata_Source_Well` | Optional transfer coordinates for linking library or robot annotations. Omit both columns when absent. |
| `cpd_type` | Optional independently established phenotype or mechanism class. |

The baseline requires the canonical assay keys plus the configured label and block. Keep additional donor, time and dose fields separate. To retrieve identities defined by both treatment and dose, add a verified treatment–dose identifier to the plate map and set `label` to that column. Identifiers should remain text when exported from spreadsheets.

## 3. Check the configuration

Edit the JSON file in the study directory. All input paths resolve from the configuration file. These settings are also written into the results.

| Setting | Example | Purpose |
|---|---|---|
| `title` | `"Spring screen"` | Report title |
| `metadata` | `"metadata.tsv"` | Well-level plate map |
| `sources` | `{"run_a": "raw/a", "run_b": "raw/b"}` | Independent CellProfiler exports |
| `image_keys` | `["Metadata_Plate", "ImageNumber"]` | Unique image identity within each export |
| `label` | `"cpd_id"` | Identity retrieved in the cross-block test |
| `block` | `"Metadata_Plate"` | Queries and candidates must have different values |
| `exclude_labels` | `["DMSO", "empty", "blank"]` | Omit these labels from both query and candidate pools |

The builder can propagate a missing plate key into an object table when the Image table uniquely maps its image numbers to plates. If the same image number occurs on two plates and objects carry no distinguishing key, separate the source exports or restore their identifiers from the acquisition records.

## 4. Run and inspect the evidence

```bash
bash START_HERE.sh --config "$STUDY_DIR/project.json" --output-dir "$STUDY_DIR/run_01"
```

Open `run_01/analysis/index.html`. Read the counts and retrieval result first, then inspect the evidence.

1. Compare `source_counts.tsv` with the number of images and wells expected from acquisition. Open each source's `profile_build_report.html` to review the metadata match, object counts and key propagation.
2. Inspect `feature_presence.tsv` for compartments measured in only one source. The baseline retains shared morphology features for comparisons.
3. Compare site, well and post-QC counts. The PCA uses preprocessed wells. The independent retrieval calculation starts from raw well medians and fits its transformations within each candidate block split.
4. Check `retrieval_queries.tsv`. The status distinguishes scored wells, excluded controls, absent labels, missing measurements and candidate sets with no usable features. `n_candidates` and `expected` give the denominator behind each comparison. Keep unscored counts alongside the observed rates.
5. Use `qc/` to trace removed features and imputed values. A shift on a principal component can follow plate layout, donor or treatment composition. Examine the design before choosing a correction.

For custom preprocessing or classical, batch, mechanism and learning tools, see the [analysis reference](ANALYSIS_TOOLS.md). Each standalone command accepts `--help`. Use `cpatk-report --output_html results/index.html --auto_plot_root results --table "QC=results/qc_summary.tsv"` to assemble an existing analysis after substituting an actual QC table path.
