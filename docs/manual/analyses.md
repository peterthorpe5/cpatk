# Analyse profiles and build a report

The examples below start in the checkout, following the [four-plate tutorial](quick-start.md). On your own data, substitute the profile matrix and the exact metadata names in its header. Reuse an output directory only for reading evidence from that run.

## Start with scaled morphology

```bash
RUN=runs/first
TABLE="$RUN/analysis/preprocessed_wells.tsv.gz"
cpatk-classical --input_table "$TABLE" --output_dir "$RUN/classical" \
  --id_column cpd_id --colour_column cpd_id --cluster_group_columns cpd_id --threads 1
cpatk-batch --input_table "$TABLE" --output_dir "$RUN/batch" \
  --batch_column Metadata_Plate --columns_to_test Metadata_Plate,cpd_id --threads 1
cpatk-stability --input_table "$TABLE" --output_dir "$RUN/stability" \
  --replicate_group_columns cpd_id,Metadata_Dose --replicate_excluded_group_values DMSO,empty,blank \
  --n_bootstraps 10 --n_permutations 20
```

The last command is a short teaching run. With 20 permutations the smallest attainable empirical probability is 1/21. Increase the repeat count for a final analysis. Give `cpatk-stability` the combination of identity, dose, time or donor that genuinely defines a replicate in your design.

## Choose preprocessing in a controlled comparison

Use `cpatk-preprocess` on your original matrix to compare choices. Set a separate output directory per strategy. Compare retained rows, retained features, missingness, finite values, replicate agreement and biological recovery on the same units. For predictions, fit the transformations using training samples only. A standalone descriptive preprocessing run uses the supplied table.

| Decision | Why change it? | What to examine before selecting it |
|---|---|---|
| Missingness and imputation | A few missing cells may be estimable. A missing whole compartment often marks a source. | Per-feature coverage, source distributions and all-zero/all-missing rows. A missingness indicator may let a model identify the laboratory. |
| Reference centring or robust z-scores | Correct variation across plates using matched vehicles. | Count controls on every plate. Very small control dispersion can turn small measurement differences into large z-scores. Inspect scale floors and extreme transformed values. |
| Correlation filtering | Multiple related measurements can overweight a single biological process. | Inspect which correlated feature remains and whether informative compartments disappear. |
| Aggregation | A single well may contribute many fields or thousands of cells. | Compare physical well counts and contributing fields. Keep donor and plate during grouping if you need them for validation. |
| Batch correction | A technical acquisition may dominate variation. | Check whether batch predictability falls **and** biological retrieval is preserved. A design with one treatment per batch cannot identify their effects separately. |

The [preprocessing options](reference/cpatk-preprocess.md) distinguish group-wise imputation, control scaling, clipping, all-zero policies and correlation filtering. [Aggregation](reference/cpatk-aggregate.md) supports metadata-consistency policies. [Strategy comparison](reference/cpatk-strategy-summary.md) collects outputs from parallel preprocessing runs.

## Supervised and exploratory routes

For a familiar perturbation on a new plate, keep all wells from that plate outside model fitting. For an unfamiliar drug with a known mechanism class, reserve the whole drug, including its doses, during fitting and evaluation. The [public compound scripts](public-studies.md) implement the latter. Ordinary row-stratified `cpatk-ml` cross-validation and internal encoder validation address different questions. A single-cell or single-field random split is susceptible to near-duplicate information from one well.

Use `cpatk-moa` with independently annotated references for a mechanism assignment. Pseudo-anchors are groups inferred from your data. A useful cluster name can guide follow-up, but needs independent annotations or experiments before it can support a mechanism claim. For a model decision, `cpatk-explain` provides global feature attributions and optional local query contrasts. Check that the discriminating features are measured biology and that controls are appropriate. [Interpret each readout](interpretation.md)

For the automatic profile maps, use the [interactive map walkthrough](experimental-design.md#explore-a-report-offline). A report assembled from arbitrary tables requires an appropriately named latent table with numbered latent columns to produce this view.

## Assemble the final HTML

```bash
cpatk-report --output_html "$RUN/expanded.html" --title "Pilot screen" \
  --auto_plot_root "$RUN" --max_table_rows 40 \
  --table "Cross-plate retrieval=$RUN/analysis/retrieval_by_block.tsv" \
  --table "Query denominators=$RUN/analysis/retrieval_queries.tsv" \
  --table "Batch predictability=$RUN/batch/batch_prediction.tsv" \
  --table "Replicate agreement=$RUN/stability/replicate_summary.tsv"
```

The report preview row limit affects the display. Use the full TSV for numerical analysis. Transfer the entire project directory to preserve relative figure and data links. Each new public compound study additionally writes a standalone HTML with its numerical evidence embedded.
