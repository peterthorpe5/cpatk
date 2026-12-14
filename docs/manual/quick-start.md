# Install, run and read a first result

## Install from a checkout

Use a shell in which conda or Miniforge is initialised. If you already installed CPATK, activate that environment and start with the version check. The supplied environment is named `cpatk-030`.

```bash
git clone https://github.com/peterthorpe5/cpatk.git
cd cpatk
conda env create --file environment.yml
conda activate cpatk-030
python -m pip install -e .
python -m pip check
cpatk-runtime-info
```

An editable install uses the active checkout after a pull. Repeat the install when dependencies or command registrations change. For numerical tests, Parquet and interactive figures use `python -m pip install -e ".[test,parquet,interactive]"`. The native encoder requires PyTorch. On a CPU workstation, add `python -m pip install -e ".[contrastive]"`. Reuse the CUDA-capable PyTorch already installed on Dundee and verify the actual device inside an allocation with `cpatk-runtime-info --check-device`. UMAP and SHAP have their own optional extras. The external CLIPn adapter requires a compatible external installation.

## Run the tutorial

```bash
bash START_HERE.sh --design dose_series --seed 42 --output-dir runs/first
open runs/first/analysis/index.html    # macOS
```

The script reserves a new directory. Repeating exactly the same command will fail if the directory exists. Choose a new name for a new run. Without `--output-dir`, the script makes a uniquely named directory under `runs/`. On a headless cluster download the report directory, then open it in a local browser.

| Launcher option | What it changes |
|---|---|
| `--design` | Selects a raw assay generator when no config is supplied. The default is `dose_series`. See [all ten designs](validation.md). |
| `--seed` | Reproduces the synthetic input. The default is 42. |
| `--config` | Runs an existing project JSON. Input generation is skipped and the design and seed flags have no effect. |
| `--output-dir` | Sets the new output root. The generated data and analysis occupy separate subdirectories. |

## Follow one result back to the data

The example places five compounds at two doses on four plates, with vehicle wells, two fields per well and independently permuted layouts. Open these tables under `runs/first/analysis/` in order.

1. `run_status.tsv` should contain `complete`. In `run_summary.tsv`, reconcile 192 sites and 96 physical wells against the design. A cell count, a field count and a well count describe different levels of replication.
2. `retrieval_by_block.tsv` in the seed-42 example reports 20 scored wells per plate, with top-one rates 0.85, 0.95, 1.00 and 1.00 for P01–P04. That gives 76/80 (95%) across the treated wells. Sixteen vehicle wells are outside the question. Each query’s candidate pool has 20% expected matches.
3. In `retrieval_queries.tsv`, filter to P01. The three units of missing match credit on that plate account for its 85% rate. A wrong nearest neighbour differs from an unscoreable well. Check status and candidate count before combining rows.
4. `well_profiles.tsv.gz` contains raw site aggregates. `preprocessed_wells.tsv.gz` contains the descriptive matrix after QC. The project computes the independent retrieval result from well profiles using statistics fitted on the other blocks.
5. Open `numerical_qc.tsv`, `feature_presence.tsv` and the per-source audits if treatments separate unusually well or poorly. Follow two individual wells back to the supplied plate map and their contributing fields.

To repeat just the analysis on exactly the same generated data:

```bash
cpatk-run --config runs/first/data/project.json --output-dir runs/first-repeat
```

To build this manual locally, run the following from the repository root. Open the local address printed by MkDocs. The search index works when served over HTTP.

```bash
python -m pip install -r docs/requirements.txt
python -m mkdocs build --strict
python -m mkdocs serve
```

To build a single HTML file for offline reading, run the following after the strict build. The search box indexes chapters, option meanings and named test cases. The resulting file opens directly on a Mac.

```bash
python -m benchmarks.manual.portable --site-dir site --output runs/CPATK_user_manual.html
```
