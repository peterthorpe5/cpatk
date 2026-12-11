# CPATK · Cell Painting Analysis Toolkit

CPATK turns CellProfiler image and object tables into site and well profiles, checks assay identity and evaluates treatment retrieval across experimental blocks. Each analysis produces an HTML report with links to its numerical evidence. The individual tools also work on existing profile matrices.

## Quick start with conda

From the repository root, create the Python 3.12 environment once. The supplied [environment.yml](environment.yml) installs the core scientific dependencies from conda-forge. The pip command installs CPATK from this checkout.

```bash
conda env create --file environment.yml
conda activate cpatk-030
python -m pip install -e .
python -m pip check
cpatk-runtime-info
```

**Already installed?** Activate the environment you used for CPATK (`conda activate cpatk-030` for the supplied environment). Run the example from the repository root:

```bash
bash START_HERE.sh --output-dir runs/first
```

Open `runs/first/analysis/index.html` in a browser (`open runs/first/analysis/index.html` on macOS). The example makes four randomised plates, builds image profiles from the Cells and Nuclei tables, aggregates sites to wells and asks whether a well retrieves the same compound on another plate. The report shows the query denominator and its candidate-frequency expectation. Reuse any generated dataset through its saved `data/project.json`. Use a fresh output directory for each run.

For Miniforge setup, optional dependencies, wheel installation and returning to a previous environment, see the [conda guide](docs/CONDA.md). The [Dundee instructions](docs/DUNDEE.md) cover the cluster installation and Slurm jobs.

## Choose an entry point

| Starting material or question | Entry point |
|---|---|
| A new assay, a plate map and one or more raw exports | [New dataset quick start](docs/CPATK_NEW_DATASET_QUICKSTART.md) and [example configuration](examples/project.json) |
| An existing well-profile matrix, a batch question or a supervised model | [Analysis tools and output interpretation](docs/ANALYSIS_TOOLS.md) |
| Generate the ten raw experiments, test latent learning or reproduce the public-data analysis | [Validation protocols](docs/VALIDATION.md) |
| Install at Dundee, submit Slurm jobs, monitor results and retrieve reports | [Dundee instructions](docs/DUNDEE.md) |
| An incompatible compute-node C++ runtime | [Cluster environment troubleshooting](docs/CPATK_CLUSTER_ENVIRONMENT_TROUBLESHOOTING.md) |

## Current release evidence

The [raw assay results](validation/assay_designs.tsv), [model decisions](validation/synthetic_validation_decision_summary.tsv) and [measured guide retrieval](validation/public_retrieval.tsv) contain the numerical evidence for the current release. The [software verification table](validation/software_verification.tsv) gives the test results and coverage denominators. To produce the portable HTML report with embedded downloads, run:

```bash
python scripts/build_validation_report.py --evidence-dir validation --output runs/validation.html
```

## Installation options

To run the tests and enable Parquet and interactive figures, activate your CPATK environment, then run:

```bash
python -m pip install -e ".[test,parquet,interactive]"
python -m pytest -q
```

The core installation writes TSV, TSV.GZ and Excel and uses Matplotlib. The `parquet` extra adds Parquet I/O, `interactive` adds Plotly, `umap` adds UMAP, `shap` adds SHAP and `contrastive` adds PyTorch. The `all` extra includes PHATE and these optional analysis dependencies. The Dundee real-study scripts use Parquet. The external CLIPn backend additionally requires a separately configured installation. Run `cpatk-runtime-info` for the actual interpreter and dependency versions used by the commands.

If you use Python's built-in `venv`, run `python3.12 -m venv .venv`, then `source .venv/bin/activate` and `python -m pip install -e .` from the checkout.

## Results to keep

Keep the whole project results directory to preserve links between the report, its figures and its tables. The project writes `run_config.json`, `run_status.tsv`, `runtime_info.tsv`, `site_profiles.tsv.gz`, `well_profiles.tsv.gz`, `preprocessed_wells.tsv.gz`, `retrieval_queries.tsv` and `retrieval_by_block.tsv`. The source directories contain the object, merge and key audits. Large classical analyses should use well or compound aggregates where appropriate, since a full pairwise distance matrix grows quadratically in the number of rows.

## Development

```bash
ruff check cpatk tests scripts
ruff format --check cpatk tests scripts
pydocstyle --convention=google cpatk scripts
python -m coverage run -m pytest -q
python -m coverage combine
python -m coverage json --show-contexts -o coverage.json
python scripts/check_function_coverage.py --coverage-json coverage.json --output runs/functions.tsv
python -m build
```

The named-test coverage audit is intended for the CPU PyTorch, Plotly and Parquet test environment used by the full CI job. It records which tests entered each function and reports statement counts separately. The software is distributed under the [MIT licence](LICENSE).
