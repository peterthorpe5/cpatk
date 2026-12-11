# Analysis tools and interpretation

A baseline project builds profiles, scores held-out wells and produces an HTML report. The standalone commands below support alternative study designs and analyses. Use the help for each command to see named arguments, defaults and optional outputs for the installed release.

| Tool | Input and purpose | Principal evidence |
|---|---|---|
| `cpatk-run` | JSON design, plate map and one or more exports | Site/well reconciliation, candidate-pool retrieval and HTML |
| `cpatk-inspect` | Directory of raw measurement tables | Table roles, columns, dimensions and file inventory |
| `cpatk-metadata` | Well map and optional transfer annotations | Formatted map and assay/source key audits |
| `cpatk-build-profiles` | Image backbone and compartment object tables | Image-level profiles, per-compartment medians and merge audits |
| `cpatk-combine-profiles` | Two or more separately built matrices | Unique combined keys and feature presence by source |
| `cpatk-aggregate` | Profiles and user-specified grouping columns | Group medians or means, contributing counts and metadata agreement |
| `cpatk-preprocess` | Site or well matrix | Feature/sample QC, imputation, reference normalisation, scaling and retention audits |
| `cpatk-strategy-summary` | Parallel preprocessing runs | Numerical, replicate and batch diagnostics across strategies |
| `cpatk-layout` | Map and selected numeric measurements | Well-address and layout summaries |
| `cpatk-drift-qc` | Raw compartment tables | Measurement trends with image acquisition index |
| `cpatk-classical` | Finite feature matrix | PCA, distances, nearest neighbours and clustering |
| `cpatk-visualise` | Matrix, optional labels and aggregation | Projections, clustered heatmaps and topology figures |
| `cpatk-stability` | Profiles and replicate keys | Resampled cluster stability and permutation summaries |
| `cpatk-batch` | Matrix and plate/source labels | PC associations and batch predictability |
| `cpatk-neighbours` | Neighbour tables | Ranked overlaps and query comparisons |
| `cpatk-moa` | Profiles and independently labelled reference profiles or pseudo-anchors | Class-centroid and neighbour-based assignments |
| `cpatk-ml` | Matrix with known classes | Cross-validated predictions, balanced accuracy and confusion matrices |
| `cpatk-explain` | Labelled matrix or selected query compounds | Model permutation importance, optional SHAP, neighbourhood contrasts |
| `cpatk-contrastive` | Named profile matrices or a dataset manifest | Native supervised encoder, split membership, loss, retrieval and holdout diagnostics |
| `cpatk-latent` | Named profile matrices with a selected backend | Backend status, latent coordinates and related reports |
| `cpatk-clipn` | Compatible external CLIPn installation and named input matrices | External adapter status and output namespace |
| `cpatk-runtime-info` | Active installation | Python executable, CPATK version and dependency versions |
| `cpatk-report` | Named result tables and figure paths or a result directory | Searchable HTML index, table previews, figures and methods |
| `cpatk-generate-assay` | Design name and seed | Raw tables, plate map, truth and project JSON |
| `cpatk-validate-assays` | Designs and seeds | Independent checks on site identity, counts and aggregation |
| `cpatk-synthetic-latent-benchmark` | Signal/noise and modelling parameters | Model comparisons on a common train/validation partition |
| `cpatk-cell-health-example` | Published level-3 profiles | Within-line cross-plate retrieval and well-position sensitivity |

## Run selected tools on the baseline example

```bash
RESULTS=runs/first/analysis
cpatk-classical --input_table "$RESULTS/preprocessed_wells.tsv.gz" \
  --output_dir "$RESULTS/classical" --id_column cpd_id --colour_column cpd_id \
  --cluster_group_columns cpd_id --threads 2
cpatk-batch --input_table "$RESULTS/preprocessed_wells.tsv.gz" \
  --output_dir "$RESULTS/batch" --batch_column Metadata_Plate \
  --columns_to_test Metadata_Plate,cpd_id --threads 2
cpatk-report --output_html "$RESULTS/expanded.html" --title "Well profiles and batch diagnostics" \
  --auto_plot_root "$RESULTS" --table "Run summary=$RESULTS/run_summary.tsv" \
  --table "Retrieval by block=$RESULTS/retrieval_by_block.tsv" \
  --table "Numerical QC=$RESULTS/numerical_qc.tsv" --max_table_rows 40
```

## Preprocessing and model choices

The baseline applies feature and sample missingness limits of 20% and 50%, median imputation, robust scaling and a Spearman redundancy threshold of 0.95 for the descriptive matrix. Filtering also considers near-zero variance, the number of unique values and all-zero profiles. Use `qc/preprocessing_config.tsv.gz` and the retention tables for the applied values. The raw-assay cross-block test uses a separate candidate-only transformation.

For control normalisation, verify the number and distribution of reference wells per plate. The standalone preprocessing command supports reference centring or robust z scores with scale floors and clipping. Its location/scale batch adjustment is an implementation-specific correction. Review numeric range and within-treatment replicate agreement alongside any decrease in plate association. A treatment measured on just one plate cannot be disentangled from that plate by normalising its profiles.

For a trained model, keep track of the unit held out. Stratified profile splits measure recovery of familiar labels in new rows and may put different fields of one well on both sides. The project-level blocked test first aggregates fields and requires different experimental blocks. For unseen-compound or independent-batch claims, use the corresponding experimental holdout. A native validation split also guides early stopping. Reserve a further independent test set for confirmatory prediction. Large full pairwise matrices require a deliberate choice of row unit and memory budget.

Stage outputs use TSV or TSV.GZ, optional Parquet, figures and Excel review workbooks. The profile builder and several existing modules preferentially write Parquet when available and otherwise write TSV.GZ. Confirm the actual output name in the stage log. Pass explicit feature columns for ambiguous matrices. For an existing HTML index, keep stage reports at their original relative locations when moving the run.
