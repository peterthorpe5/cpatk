# CPATK · Cell Painting Analysis Toolkit

CPATK turns CellProfiler image and object tables into site and well profiles, checks assay identity and evaluates treatment retrieval across experimental blocks. Each analysis produces an HTML report with links to its numerical evidence. The individual tools also work on existing profile matrices.

A typical project starts with a plate map and one or more CellProfiler exports, each containing an Image table and the measured compartments. Sites are joined within source, summarised to physical wells and evaluated with independent candidate wells. For existing well profiles, the classical, quality-control and representation tools can be used directly. The benchmark scripts reproduce the measurements and the four simulation and Cell Health figures. A companion script rebuilds the two workflow schemes and the compound comparison from the study tables.

[![CPATK tests](https://github.com/peterthorpe5/cpatk/actions/workflows/ci.yml/badge.svg)](https://github.com/peterthorpe5/cpatk/actions/workflows/ci.yml)
[![Statement coverage](https://img.shields.io/badge/statements-96.09%25-007669)](validation/test_coverage.tsv)
[![Named test coverage](https://img.shields.io/badge/functions-520%2F520-007669)](validation/test_coverage.tsv)

**Local verification of this update** — 564 tests passed. Named tests reached 520 functions. 10,389 of 10,812 statements ran across the package and release scripts. The coverage badges record this measurement. Each [full GitHub Actions run](https://github.com/peterthorpe5/cpatk/actions/workflows/ci.yml) publishes its own summary, HTML report and function audit and enforces a 95% statement threshold. [How to reproduce the checks](#development)

## Start here

The [user manual](docs/manual/index.md) follows an assay from the input plate map to the final HTML and its query-level evidence. The example below works on the installed package without external data. If you already have a well-profile matrix, start with the matrix analysis route.

| Your next task | Read this page |
|---|---|
| Decide which samples to hold out, compare representations and explore clusters | [Design guide and interactive example](docs/manual/experimental-design.md) |
| Install with conda, run a four-plate example and check the numerical answer | [First run and worked result](docs/manual/quick-start.md) |
| Adapt every key in the example project JSON to your assay | [Inputs, keys and controls](docs/manual/inputs.md) |
| Start from profile tables, compare preprocessing choices and assemble the final HTML | [Matrix-to-report walkthrough](docs/manual/analyses.md) |
| Decide which test to use and interpret a high, low or unscoreable result | [Statistical and biological interpretation](docs/manual/interpretation.md) |
| Look up a flag, default, permitted value or optional backend for any of the 27 commands | [Command reference](docs/manual/commands.md) |
| Understand each of the ten raw designs and thirteen profile-level stress tests | [Synthetic validation](docs/manual/validation.md) |
| Repeat the public retrieval and unseen-compound experiments | [Three public studies](docs/manual/public-studies.md) and [Mac–Dundee commands](docs/manual/dundee.md) |
| Work out what a failing unit test checks | [Named software tests](docs/manual/software-tests.md) and [troubleshooting](docs/manual/troubleshooting.md) |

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

![From two segmented fields to one physical well and a comparison against eligible references](docs/manual/images/Scheme_1_workflow.png)

## Run your own plate map and exports

Start with `examples/project.json`. Copy the file into your project and edit the input paths, column names, excluded controls and blocking variable to match your acquisition. The example names below assume you have made that copy and saved it as `my_assay/project.json`.

```bash
conda activate cpatk-030
bash START_HERE.sh --config "$PWD/my_assay/project.json" --output-dir runs/my_assay
```

| Decision in the configuration | How to choose it |
|---|---|
| Source, image and well keys | Identify the export, physical assay plate, well address and field. Different exports can reuse image numbers. A source plate from a transfer log may differ from the assay plate. |
| Profile unit | Keep fields or sites for acquisition QC. Count one physical well per primary retrieval query, so extra fields from one well cannot count as independent replicates. |
| Treatment identity and controls | Specify whether the perturbation, guide or compound–dose combination defines a match. Declare vehicle/EMPTY labels or other controls and keep their counts visible. |
| Independent block | Use the plate, donor or acquisition that will be new in the intended application. A treated label confined to one block has no possible positive reference. |
| Feature availability | Inspect which compartments and features occur in every source. Record imputation and retained-feature counts. A missing compartment can make an acquisition recognisable. |

Read `run_status.tsv` first, then `retrieval_by_block.tsv`. For a low or unexpectedly high rate, look at `retrieval_queries.tsv` to see which queries were scored, how many matches were possible and their chance expectations. Follow the report’s links to the raw counts, well map and QC decisions. [Worked configuration and input schema](docs/CPATK_NEW_DATASET_QUICKSTART.md)

## Read a finished analysis

1. Open `analysis/index.html` and check `run_status.tsv` and `run_summary.tsv`. Reconcile the number of image sites and physical wells with the plate map before interpreting retrieval or PCA.
2. Read `feature_presence.tsv`, `source_counts.tsv` and the source-specific audits. Look for an unexpected compartment, duplicate keys and lost or multiply assigned fields. A numeric plate barcode or well index should never enter the feature matrix.
3. In `retrieval_by_block.tsv` read the **scored count, observed top-one rate and expected rate together**. The seed-42 `dose_series` tutorial has 192 sites, 96 wells, 16 excluded vehicles and 76/80 correct treated wells (95%). The candidate-frequency expectation is 20%. Each scored well asks for the same compound in a different block.
4. In `retrieval_queries.tsv`, distinguish an incorrect match (zero credit on a scored query) from a missing comparison. A label confined to one plate has status `unseen_label`. Counting it as a failed prediction would answer a different question. Inspect numerical QC and retained features before interpreting a weak result.
5. Use the design to decide which additional analysis matters. The table below identifies outputs with different meanings.

| Question | First test and output | How to read it |
|---|---|---|
| Is there a reproducible perturbation signal? | Independent well retrieval and its candidate-frequency chance | Count correct credit over eligible queries. Inspect the per-block distribution and address sensitivity for repeated layouts. |
| Do technical factors dominate? | Layout, acquisition drift, `batch_prediction.tsv` and `pc_metadata_association.tsv` | Recolour by plate, donor and dose. Compare biological retrieval before and after any correction. |
| Do related profiles stay together? | Replicate correlation, neighbour stability and cluster permutation | Correlation measures profile agreement. Stability asks how neighbours or groups change under resampling. A small permutation p-value supports structure relative to the chosen shuffled null. |
| Does the encoder add predictive value? | Held-out queries scored against the same references as scaled features and PCA | Use paired differences and report the unit held out. A favourable training loss or a visually separated embedding cannot answer this question. |
| Can an unfamiliar compound be assigned to a known mechanism? | Leave-one-compound-out recovery on BBBC021 and LINCS | Hold every dose and replicate out of fitting. Report per-dose, equal-compound and mechanism-balanced results with class support. |
| Which features support a hypothesis? | Local feature contrasts and model attributions | Check independent wells, effect direction and correlated features. Follow up a candidate mechanism experimentally. |

## Explore the profiles

The raw project shows the processed well profiles. The native latent report and the full public report show the learned coordinates when available. Open the HTML in your browser. Recolour by plate or cell line, search for a well, inspect its coordinates and metadata and download the visible points as a TSV. K-means uses the displayed profiles in their original dimensions. The axes show two principal components. The map is descriptive and independent of the held-out scores. The [illustrated guide](docs/manual/experimental-design.md) explains the 5,000-row display cap, cluster settings, missing data and interpretation.

## Three public benchmark datasets

![Plate and drug holdouts require different reference sets and match rules](docs/manual/images/Scheme_2_holdouts.png)


| Study | Evaluation unit | Reference evidence |
|---|---|---|
| Cell Health, A549, ES2 and HCC44 | Known guide in a well on a held-out plate, with repeated addresses excluded | Dundee A40, 2,952 scored wells. Encoder 285, scaled 264, PCA 230. Scaled features led when addresses could repeat. |
| BBBC021, MCF-7 | Annotated mechanism of an unseen drug, 103 treatments, 38 compounds and 12 mechanisms | CPU seed 42, encoder 90/103 (87.4%), scaled 85/103 (82.5%), PCA 83/103 (80.6%). |
| Broad LINCS, U2OS at 24 hours | Annotated mechanism of an unseen parent compound, 75 treatments, 25 compounds and 11 mechanisms | CPU seed 42, encoder 21/75 (28.0%), scaled 17/75 (22.7%), PCA 15/75 (20.0%). Mean chance 6.0%. |

LINCS includes only the 25 parent compounds with eligible identities and independently represented single mechanisms. Across the three encoder seeds BBBC021 gave 86–90 correct and LINCS 20–22. After capping extreme scaled values at ±10 training IQRs for every method, the primary-seed encoder recovered 88/103 and 27/75 respectively. The chemical studies share an evaluation protocol. The Cell Health guide outcome has a different target and denominator. [Inputs, exclusions, paired uncertainty and output dictionary](docs/manual/public-studies.md)

## Choose an entry point

| Starting material or question | Entry point |
|---|---|
| A new assay, a plate map and one or more raw exports | [New dataset quick start](docs/CPATK_NEW_DATASET_QUICKSTART.md) and [example configuration](examples/project.json) |
| An existing well-profile matrix, a batch question or a supervised model | [Analysis tools and output interpretation](docs/ANALYSIS_TOOLS.md) |
| Decide which numerical readout to report for a screen, latent model, batch problem, or mechanism assignment | [Choosing an analysis, with measured examples](docs/CHOOSING_AN_ANALYSIS.md) |
| Reproduce all simulations, the nine public plates, both published comparisons, the four editable figures and the final HTML | [Benchmark installation, data downloads, outputs and Dundee commands](benchmarks/README.md) |
| Inspect how a simulation emulates a real experiment | [Designs, seeds and validation protocols](docs/VALIDATION.md) |
| Install at Dundee, submit Slurm jobs, monitor results and retrieve reports | [Dundee instructions](docs/DUNDEE.md) |
| An incompatible compute-node C++ runtime | [Cluster environment troubleshooting](docs/CPATK_CLUSTER_ENVIRONMENT_TROUBLESHOOTING.md) |

## Which result should I lead with?

For an independently replicated screen, lead with well-level, cross-plate treatment retrieval in scaled features. Report the eligible-well count and candidate-frequency chance with the observed rate. Add PCA and the supervised encoder when the question involves a learned representation, and compare all three on identical held-out wells. For technical effects, compare biological recovery and plate predictability together. For unseen-compound mechanism prediction, reserve complete compounds for testing. For rare responders, inspect cell-level distributions and responder fractions. [Decision table with outputs and limitations](docs/CHOOSING_AN_ANALYSIS.md)

## Reproduce the complete benchmark

The suite runs the independent BBBC021 and LINCS compound holdouts and generates ten raw assay designs and thirteen profile-level scenarios at five seeds each. It downloads checksum-verified public inputs, runs the measured baseline and full nine-plate latent analysis, reproduces two published endpoints, builds four editable PowerPoint figures and writes an HTML index. The two-command example below assumes the core and published-comparison environments have been installed following the benchmark README.

```bash
export CPATK_PUBLISHED_PYTHON="$(conda run -n cpatk-published which python)"
bash benchmarks/run.sh --stage all --output-dir "$PWD/runs/benchmarks" --device cpu
```

Open `runs/benchmarks/index.html` once the suite completes. Use `--stage fetch` on a networked machine to prepare the input cache, and `--offline` on compute nodes to require verified copies. Individual stages can be run separately, including `--stage way` and `--stage kalinin` for the matched published comparisons. Dundee users can submit the CPU and GPU stages with their dependencies in one command. [Benchmark README](benchmarks/README.md)

## Current release evidence

The [raw assay results](validation/assay_designs.tsv), [model decisions](validation/synthetic_validation_decision_summary.tsv) and [measured guide retrieval](validation/public_retrieval.tsv) contain the numerical evidence for the current release. The [current audit](validation/test_coverage.tsv) records the package checks. The [Dundee verification table](validation/software_verification.tsv) preserves the software evidence from the study. To produce the portable HTML report with embedded downloads, run:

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

## Build the searchable manual

```bash
python -m pip install -r docs/requirements.txt
python -m mkdocs build --strict
python -m mkdocs serve
```

Open the local address printed by MkDocs. The same configuration is suitable for a connected Read the Docs project. All manual pages are readable directly on GitHub.

## Development

The full audit uses Python 3.12 with the optional backends installed. The lightweight core environments skip some optional paths. Run from the checkout root in a clean test environment.

```bash
python -m pip install -e ".[test,contrastive,interactive,parquet,shap]"
python -m coverage erase
ruff check cpatk tests scripts
ruff format --check cpatk tests scripts
pydocstyle --convention=google cpatk scripts
python -m coverage run -m pytest -q
python -m coverage combine
python -m coverage json --show-contexts -o coverage.json
python scripts/check_function_coverage.py --coverage-json coverage.json --output runs/functions.tsv
python -m coverage html -d runs/coverage-html --precision=2
python -m coverage report --precision=4 --fail-under=95 --skip-covered
python -m build
```

Run `python -m pytest -q tests/test_end_to_end.py` for the command-line checks. They start with generated exports, compare query counts and percentages with the final HTML, check links in paths containing spaces and verify failures on incomplete maps. [Named checks](docs/manual/software-tests.md) describe individual regressions.

Coverage measures statements in `cpatk/` and `scripts/`, including subprocesses. A named test entering a function does not establish that every path is correct. Branch coverage and the separately exercised benchmark scripts are outside this percentage. The 95% target is a project quality rule. PEP 8 concerns Python style. The [benchmark test instructions](benchmarks/README.md) include the public workflows, documentation and editable figures. The software is distributed under the [MIT licence](LICENSE).
