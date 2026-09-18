# CPATK

CPATK is a defensive, command-line Cell Painting analysis toolkit. It turns
raw CellProfiler exports or analysis-ready profile tables into auditable
profiles, quality-control evidence, classical and optional contrastive
analyses, and polished HTML reports.

Current package version: **0.2.38**.

Version 0.2.38 is a contained engineering release over the scientifically
validated v0.2.37 codebase. It does not add a new biological method or change
the interpretation of the published validation results.

## What CPATK is designed to handle

CPATK is schema-flexible rather than tied to one assay. It supports:

- image- and object-level CellProfiler tables from arbitrary compartments;
- single-plate, multi-plate and independent multi-source projects;
- image identifiers that restart between exports, when composite keys or
  source labels are supplied;
- project-specific plate, well, compound, dose, batch, donor and phenotype
  columns;
- explicit metadata and feature-column overrides when automatic inference is
  not appropriate;
- CSV, TSV, compressed CSV/TSV, Parquet and Excel input tables;
- TSV/TSV.GZ, Parquet, Excel, PDF, SVG and HTML outputs;
- classical workflows without PyTorch, plus optional native contrastive
  learning when PyTorch is installed.

CPATK never makes poor experimental design disappear. It is deliberately
conservative about duplicate keys, confounded batches, unstable reference
scales, non-finite matrices, weak replicate structure and validation designs
that cannot answer the proposed question.

## Principal workflow

1. Validate and standardise metadata.
2. Build one profile table per independent CellProfiler export.
3. Preprocess each source with explicit controls and audit outputs.
4. Combine sources on the intended profile keys and feature intersection or
   union.
5. Run classical, replicate, batch and neighbourhood analyses.
6. Run optional native contrastive learning only when the design supports it.
7. Review the stage-specific HTML reports and create a final report index.

For heterogeneous projects, the preferred production route is **build per
source, preprocess per source, then combine shared features**. This prevents
one source's missing compartments from becoming silently imputed pseudo-data
across the whole project.

## Installation

CPATK requires Python 3.9 or newer.

```bash
git clone https://github.com/peterthorpe5/cpatk.git
cd cpatk
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Install only the optional capabilities you need:

```bash
# Interactive Plotly HTML
python -m pip install -e ".[interactive]"

# Native supervised contrastive learning
python -m pip install -e ".[contrastive]"

# Parquet support
python -m pip install -e ".[parquet]"

# All optional analysis dependencies and release-test tools
python -m pip install -e ".[all,test]"
```

Record the exact runtime before a large analysis:

```bash
cpatk-runtime-info --output results/runtime_info.tsv
```

## A generic first analysis

The following example uses placeholder column names. Replace them with the
identity and biological columns in the project being analysed.

For a completely new project, begin with the dedicated
[new-dataset quick-start](docs/CPATK_NEW_DATASET_QUICKSTART.md) and copy the
[metadata template](examples/new_dataset_metadata_template.tsv).

### 1. Validate metadata

```bash
cpatk-metadata \
  --metadata_table inputs/platemap.tsv \
  --output_dir results/00_metadata \
  --plate_column Plate \
  --well_column Well \
  --duplicate_policy error
```

Review `metadata_validation_report.html`, the formatted metadata and the
duplicate/merge audit tables before building profiles.

### 2. Build profiles

```bash
cpatk-build-profiles \
  --input_dir inputs/cellprofiler_export \
  --metadata_table results/00_metadata/formatted_metadata.tsv \
  --output_dir results/01_profiles \
  --image_merge_keys Metadata_Plate,ImageNumber \
  --duplicate_image_policy error \
  --metadata_duplicate_policy error
```

Object compartments are aggregated to image level before merging. CPATK does
not assume that object numbers are interchangeable across compartments.

If object tables do not carry the plate key, CPATK can propagate it from a
unique Image-table mapping. If that mapping is ambiguous, CPATK stops rather
than guessing. Review `profile_build_report.html`,
`object_key_propagation_report.tsv` and `object_aggregation_report.tsv`.

### 3. Preprocess profiles

```bash
cpatk-preprocess \
  --input_table results/01_profiles/merged_profiles.tsv.gz \
  --output_dir results/02_preprocess \
  --metadata_columns Metadata_Plate,Metadata_Well,Metadata_Compound,Metadata_Dose \
  --reference_normalisation_method robust_z \
  --reference_column Metadata_Compound \
  --reference_values DMSO \
  --reference_group_columns Metadata_Plate \
  --replicate_group_columns Metadata_Compound,Metadata_Dose \
  --batch_report_columns Metadata_Plate
```

Preprocessing audits feature selection, missingness, all-zero rows, imputation,
reference-scale floors, numerical extremes, redundant features, replicate
correlations and metadata association. Batch correction is disabled by
default and should only be enabled after checking confounding.

### 4. Run classical analysis

```bash
cpatk-classical \
  --input_table results/02_preprocess/preprocessed.tsv.gz \
  --output_dir results/03_classical \
  --metadata_columns Metadata_Plate,Metadata_Well,Metadata_Compound,Metadata_Dose \
  --id_column Metadata_Compound \
  --colour_column Metadata_Compound \
  --cluster_group_columns Metadata_Compound \
  --threads 8
```

This writes PCA/UMAP-or-PCA coordinates, distance and neighbour tables,
cluster summaries, static PDF/SVG graphics, optional interactive Plotly HTML
and `classical_analysis_report.html`.

### 5. Add targeted diagnostics

Useful next commands include:

```bash
cpatk-stability --help
cpatk-batch --help
cpatk-neighbours --help
cpatk-visualise --help
cpatk-moa --help
cpatk-explain --help
```

These are separate because not every experimental design supports every
analysis. Run the smallest set that answers the study question.

### 6. Build a final HTML report

```bash
cpatk-report \
  --output_html results/CPATK_analysis_report.html \
  --title "Cell Painting analysis" \
  --auto_plot_root results \
  --table "Preprocessing summary=results/02_preprocess/preprocessing_summary.tsv" \
  --table "Classical summary=results/03_classical/classical_summary.tsv"
```

The final report is a navigable index into the analysis, not a replacement for
the full result tables. Reports can contain summary cards, warnings, methods
text, table previews and download links, embedded SVG figures, and links to
interactive HTML assets. Report paths remain relative when the result folder
is moved as a unit.

## Independent exports and multi-source projects

Do not concatenate raw object tables from independent exports solely on
`ImageNumber`: CellProfiler commonly restarts it. Build and preprocess each
export separately, retain a source label, then combine.

```bash
cpatk-combine-profiles \
  --profile_tables results/source_a/preprocessed.tsv.gz,results/source_b/preprocessed.tsv.gz \
  --source_labels source_a,source_b \
  --output_dir results/combined \
  --key_columns Metadata_Profile_Source,Metadata_Plate,ImageNumber,Metadata_Well \
  --feature_join intersection \
  --duplicate_policy error
```

Use `intersection` for the conservative shared-feature matrix. Use `union`
only when source-specific absence is understood and the resulting missingness
will be handled deliberately. The combine report records source coverage,
duplicate keys and feature presence.

## Optional native contrastive learning

The CPATK-native backend is called `cpatk_contrastive`. The term CLIPn is
reserved for the separate, optional external compatibility backend.

```bash
cpatk-contrastive \
  --dataset source_a=results/source_a/preprocessed.tsv.gz \
  --dataset source_b=results/source_b/preprocessed.tsv.gz \
  --output_dir results/04_contrastive \
  --backend_module cpatk_contrastive \
  --id_column Metadata_Compound \
  --native_positive_column Metadata_Compound \
  --native_domain_column Dataset \
  --validation_fraction 0.15 \
  --early_stopping \
  --run_compound_holdout_validation \
  --threads 8
```

Interpret validation-to-training retrieval with its frequency-derived chance
expectation. Also inspect absolute retrieval, chance-adjusted performance,
whole-compound holdout, same-domain retrieval and whether compounds genuinely
span independent domains. A metric that is structurally impossible is not
evidence for or against biological generalisation.

External CLIPn is never run automatically. PCA fallback output is explicitly
labelled and must not be reported as contrastive learning.

## HTML outputs

HTML reporting is part of the normal workflow, not an afterthought.

| Stage | Principal report |
|---|---|
| Metadata validation | `metadata_validation_report.html` |
| Profile construction | `profile_build_report.html` |
| Source combination | `combine_profiles_report.html` |
| Preprocessing | `preprocessing_report.html` |
| Classical analysis | `classical_analysis_report.html` |
| Stability/replicate QC | `stability_report.html` |
| Batch diagnostics | `batch_report.html` |
| Visualisation | `visualisation_report.html` |
| Neighbour analysis | `neighbour_analysis_report.html` |
| Native contrastive learning | `contrastive_learning_report.html` |
| Final project index | user-selected path from `cpatk-report` |

Without Plotly, CPATK still writes static plots and the main HTML reports.
Install the `interactive` extra to add interactive embeddings and heatmaps.

## Slurm/HPC use

Batch shells do not assume that `conda activate` works in a non-interactive
shell. Supply the environment initialisation script explicitly when the
cluster does not expose it:

```bash
CPATK_CONDA_SH=/path/to/conda/etc/profile.d/conda.sh \
CONDA_ENV_NAME=cpatk \
sbatch run_cpatk_v0_2_37_multidataset_preprocess_first_slurm.sh
```

The current v0.2.37 validation scripts remain named for the validated analyses,
but v0.2.38 hardens their environment setup and adds `runtime_info.tsv`.
Scheduler resources, paths, biological columns and optional stages remain
explicit overrides; the scripts are examples, not universal defaults.

See [CPATK_v0_2_38_SLURM_QUICKSTART.md](CPATK_v0_2_38_SLURM_QUICKSTART.md).

## Validation status

The scientific validation remains attributed to the release that produced it:

- v0.2.37: corrected 65-run synthetic benchmark, with 10 scenario-level
  passes, 3 warnings and no hard failures;
- v0.2.36: latest malaria and mitotox analyses and the nine-source production
  stress test;
- the stress test processed 51.1 million object rows into 117,504 image
  profiles and completed the major workflow stages in about 6 hours 50 minutes;
- v0.2.37 passed 286 historical and current unit/integration tests.

Version 0.2.38 does not relabel those runs. Its own release verification covers
the full regression suite, base installation without optional PyTorch/Plotly,
optional-dependency behaviour, shell syntax, linting, docstrings, package build,
wheel installation and HTML report generation. See
[CPATK_v0_2_38_PRODUCTION_RELEASE_NOTES.md](CPATK_v0_2_38_PRODUCTION_RELEASE_NOTES.md)
and `CPATK_v0_2_38_test_results.txt`.

## Current documentation

- [Start a new dataset](docs/CPATK_NEW_DATASET_QUICKSTART.md)
- [User guide](docs/CPATK_USER_GUIDE.md)
- [Method-selection guide](docs/CPATK_METHOD_SELECTION_GUIDE.md)
- [Multi-plate workflow](docs/CPATK_MULTI_PLATE_NORMALISATION_AND_BATCH_GUIDE.md)
- [Metadata workflow](docs/CPATK_METADATA_AND_ANNOTATION_GUIDE.md)
- [Contrastive-learning guide](docs/CPATK_CONTRASTIVE_LEARNING_GUIDE.md)
- [Replicate QC guide](docs/CPATK_REPLICATE_QC_GUIDE.md)
- [Correlation-filter guide](docs/CPATK_CORRELATION_FILTER_GUIDE.md)
- [Phenotype-labelled MOA guide](docs/CPATK_PHENOTYPE_LABELLED_MOA_GUIDE.md)
- [Mac install, rsync and Git commands](CPATK_v0_2_38_INSTALL_AND_SYNC.md)

Files whose names contain an older version number are retained as historical
release records. They should not override the current README or current guides.

## Development checks

```bash
python -m pip install -e ".[test]"
python -m pytest -q
ruff format --check cpatk tests/test_cpatk_v0_2_37.py tests/test_cpatk_v0_2_38.py
ruff check cpatk tests/test_cpatk_v0_2_37.py tests/test_cpatk_v0_2_38.py
pydocstyle --convention=numpy cpatk
python -m compileall -q cpatk tests
python -m build
find . -type f -name '*.sh' -print0 | xargs -0 -n1 bash -n
```

CI runs the base-install suite on Python 3.9 and 3.12. PyTorch is intentionally
not a base dependency, so classical CPATK remains usable in lighter
environments.

## Licence

MIT. See [LICENSE](LICENSE).
