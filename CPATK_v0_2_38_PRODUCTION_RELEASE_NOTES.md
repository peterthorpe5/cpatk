# CPATK v0.2.38 production release notes

## Release decision

This release follows a critical review of the v0.2.37 repository, manuscript
and handover notes. The scientific architecture remains strong, so v0.2.38 is
deliberately a contained engineering release. It fixes reproducibility and
optional-dependency defects, removes misleading current documentation, and
improves the first-run and HTML-report experience. It does not introduce a new
analysis method or make a new biological claim.

## Correctness fixes

### Base installation no longer requires PyTorch to import contrastive code

PyTorch is optional, but the former `ContrastiveEncoder(nn.Module)` class was
defined even when the optional import failed. Importing the module in a base
installation could therefore fail before a user requested native contrastive
learning.

The encoder now defers its PyTorch requirement until construction. Classical,
metadata, profile-building, preprocessing and reporting workflows import and
run without PyTorch. A native contrastive request in that environment raises a
clear `ImportError`.

### Optional Plotly absence no longer breaks latent static output

The interactive embedding writer correctly returns `None` when Plotly is not
installed. The latent plot collector previously appended that value and then
called `.exists()` on it. Static latent plots now complete normally without
Plotly, while interactive HTML is still produced when the `interactive` extra
is installed.

### Loss provenance is explicit

The handover review identified an ambiguity: fields called
`final_training_loss` and `minimum_training_loss` could be populated from a
monitored or validation-loss column depending on backend table layout.

v0.2.38 retains those legacy fields for compatibility but adds:

- `training_loss_source_column`;
- `final_train_loss` and `minimum_train_loss`;
- `final_validation_loss` and `minimum_validation_loss`;
- `final_monitor_loss` and `minimum_monitor_loss`.

When an explicit `train_loss` column exists, the legacy training-loss fields
now use it. A generic `loss` column remains the fallback for external backends.

## Reporting improvements

`cpatk-batch` now writes `batch_report.html` in addition to its TSV, Excel and
PDF/SVG outputs. The report contains bounded table previews, an embedded batch
centroid heatmap, methods text and warnings about confounding, single-level
batches and source-specific biology.

An end-to-end HTML smoke workflow verified preprocessing, classical, batch and
final project reports, including Plotly assets and every local report link.

## Starting a new dataset

The current documentation has been rewritten around a generic first analysis,
not the chronology of earlier releases. New files include:

- `docs/CPATK_NEW_DATASET_QUICKSTART.md`;
- `examples/new_dataset_metadata_template.tsv`;
- `examples/new_dataset_metadata_example.tsv`;
- a current v0.2.38 user guide;
- a current multi-plate/multi-source guide;
- corrected method-selection and metadata guidance.

The quick-start explains assay versus source wells, required and optional
metadata fields, stable compound IDs, numeric dose/unit separation, image-key
selection, source-wise building/preprocessing and explicit review gates. The
populated metadata example is exercised by the test suite and produces clean
assay and source key validation.

Historical versioned notes remain in the repository as provenance. The old
“next code pass” document is now clearly labelled as a historical record so it
cannot be mistaken for the current roadmap.

## Runtime and Slurm reproducibility

The new `cpatk-runtime-info` command writes a TSV containing:

- CPATK version;
- Python executable, resolved executable and version;
- working directory and active conda/virtual-environment paths;
- NumPy, pandas, SciPy, scikit-learn and Matplotlib versions;
- optional Plotly and PyTorch versions or `not_installed`.

The four current validation Slurm shells now locate and source `conda.sh`
defensively. `CPATK_CONDA_SH` can specify a non-standard installation. A
requested environment that cannot be initialised fails clearly instead of
falling through to an unintended Python. The scripts also write
`runtime_info.tsv`.

## Packaging and continuous integration

- Version metadata is consistently 0.2.38.
- Optional extras now include `contrastive` and `test`.
- Project source/issue URLs and explicit Ruff policy are declared.
- A source manifest includes the documentation, metadata examples and current
  Slurm guidance referenced by the README.
- `.gitignore` covers caches, build output, scheduler logs and macOS sidecars;
  two tracked `.DS_Store` files are removed.
- GitHub Actions tests base installs on Python 3.9 and 3.12, builds release
  artefacts, runs static/shell checks and separately exercises the full CPU
  PyTorch plus Plotly stack.

## Scientific provenance is unchanged

Do not relabel historical results as v0.2.38:

- the corrected comprehensive synthetic benchmark was produced by v0.2.37;
- the latest malaria, mitotox and nine-source stress-test results were produced
  by v0.2.36 and reviewed with the later validation logic;
- the native contrastive implementation used for those v0.2.36 real-data runs
  was unchanged by the v0.2.37 reporting correction;
- the external published CLIPn implementation was not rerun and is not part of
  production validation.

The v0.2.37 manuscript remains the correct scientific record for those runs.
It was not silently updated to v0.2.38. Its reference section still needs to be
completed before journal submission.

## Critical assessment after the review

The strongest parts of CPATK are its defensive profile identity, source-aware
combining, numerical and replicate audits, conservative validation language,
large-scale real-data stress test, and unusually rich HTML evidence trail.

Remaining limitations are mostly experimental rather than architectural:

- no software can separate biology from a perfectly confounded batch design;
- learned embeddings still require repeated labels and genuinely independent
  domains for strong generalisation claims;
- one-class phenotype annotations validate execution but not MOA
  discrimination;
- the dataset-specific validation shells must be configured for a new study;
- v0.2.38 has software regression validation, not a newly rerun biological
  benchmark.

The review did not identify a justified reason to add another scientific
method. Further method development should be driven by new real-data evidence,
not version churn.

## Verification summary

- Base environment without PyTorch/Plotly: 282 passed, 12 correctly skipped.
- Full CPU PyTorch and Plotly environment: 294 passed.
- Dedicated v0.2.38 tests: 5 passed.
- Ruff format/lint, NumPy-style pydocstyle, Python compilation and shell syntax:
  passed.
- Metadata example: 8 rows, clean assay/source key checks, HTML report written.
- HTML smoke workflow: preprocessing, classical, batch and project reports
  written; interactive Plotly assets present; all checked local links resolve.
- Wheel and source archive: built successfully; base wheel installed and
  imported without optional PyTorch/Plotly.

See `CPATK_v0_2_38_test_results.txt` and the release checksum file for exact
release evidence.
