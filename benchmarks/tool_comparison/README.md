# Does software choice change which well matches?

This CPATK benchmark repeats the **same Cell Health guide-identification experiment** using two implementations. The primary comparison asks whether the software agrees on the same eligible wells and the nearest match. A second comparison changes the scaling. Both start from the original well profiles and neither uses the trained encoder.

[Way et al. (2021)](https://doi.org/10.1091/mbc.E20-12-0784) supplied the measurements. [Serrano et al. (2025)](https://doi.org/10.1038/s41592-025-02611-8) describe Pycytominer. [Kalinin et al. (2025)](https://doi.org/10.1038/s41467-025-60306-2) describe retrieval with copairs, including the effect of well position. Their published replicate-versus-control test is a different question, reproduced by CPATK's existing `benchmarks/published` scripts. Here every other eligible guide competes for first place.

## What is being compared?

| Calculation | CPATK | External workflow |
|---|---|---|
| Input and split | Shared CPATK loader, one line at a time, one whole plate held out | The same in-memory rows and feature identities |
| Reference scaling | Native `blocked_retrieval` fits a median and interquartile range (IQR) to the other plates | `pycytominer.normalize` with `method="robustize"` and a reference-only `samples` expression |
| Allowed pairs | The native block and position filters | `copairs.matching.find_pairs` between test and reference roles, with optional different well address. A direct mask verifies every pair |
| Nearest match | Native squared Euclidean distance and fractional credit for exact ties | `copairs.compute.pairwise_euclidean` returns 1/(1 + distance). The comparison script ranks the values and scores exact ties |
| Full ranking | A separate audit rebuilds scaled coordinates and calls `cpatk.distances`. The script calculates average precision (AP) directly | `copairs.compute.ap_contiguous` computes AP from the ranked relevance labels |
| Sensitivity | Same CPATK score as above | Repeat with Pycytominer `standardize`, using reference means and standard deviations (SD) |

The benchmark code assembles the external packages into a workflow. Neither external library is presented as a drop-in CPATK replacement. The primary endpoint is **first-match guide accuracy**. The independent arithmetic audit supplies physical neighbour identities and AP because the native CPATK function reports scores and denominators. Before comparing, we check that the audit agrees with CPATK on every score, candidate count, chance estimate and feature count. The controlled comparison tests implementation agreement given a common reader and study design. It does not test image processing, rare cells, new compounds, model superiority, user effort or which software is faster.

## Install once

Run from the root of the CPATK Git checkout. The comparison uses an isolated Python 3.11 environment with pinned direct dependencies. It imports the CPATK source in this checkout. It needs neither a GPU nor a separate installation of the main package. Keep your usual `cpatk-030` environment.

```bash
cd benchmarks/tool_comparison
conda env create -f environment.yml
conda activate cpatk-comparison
python -m pip check
cd ../..
bash benchmarks/tool_comparison/test.sh
```

On subsequent runs use `conda activate cpatk-comparison`. If an older environment has the same name, create a new one with `conda env create -n cpatk-comparison-new -f environment.yml` from the directory containing the file. All commands work with another activated environment name. You can also create a fresh Python 3.11 virtual environment and install `python -m pip install -r benchmarks/tool_comparison/requirements.txt`.

## Run on a workstation

```bash
CACHE="$PWD/runs/cell-health-inputs"
OUT="$PWD/runs/comparison_01"
bash benchmarks/tool_comparison/run.sh --data-dir "$CACHE" --output-dir "$OUT"
open "$OUT/index.html"        # macOS
```

The launcher fetches only the nine Cell Health source files, with retries and SHA-256 checks against `validation/public_inputs.tsv`. The original source is revision `30ea5de393eb9cfc10b575582aa9f0f857b44c59`. Its compressed inputs retain their upstream names. Outputs are tab-separated, JSON or HTML. To run without network access, point `--data-dir` at the parent of an existing `plates` directory and add `--offline`. Pick a fresh `--output-dir` for each run. A successful run creates the directory and an adjacent `.tar.gz`. A failed integrity check or an existing destination stops the run.

## Run on Dundee

With the new folder committed on the Mac and pulled onto Dundee, install once as above. Then, in the checkout, run the following.

```bash
cd "$HOME/data/2025_jason_cell_painting/cpatk"
conda activate cpatk-comparison
JOB=$(bash benchmarks/tool_comparison/submit_dundee.sh)
echo "$JOB"
squeue -j "$JOB"
sacct -j "$JOB" --format=JobID,JobName%24,State,Elapsed,ExitCode,MaxRSS
```

The login node stages and verifies the cache. The worker runs all comparison tests with a 95% statement coverage gate, then the full analysis offline in one CPU job. Defaults are account `barton`, partition `general`, QoS `normal`, one CPU, 12 GB and two hours. Override `CPATK_ACCOUNT`, `CPATK_PARTITION` or `CPATK_QOS` if needed. `CPATK_COMPARE_PYTHON` can point at an explicit interpreter. The default cache is `../data/cpatk_benchmark_inputs`, relative to the checkout. To reuse the correct files elsewhere, set `CPATK_BENCH_CACHE` to their cache parent. Use `bash benchmarks/tool_comparison/submit_dundee.sh --offline` if internet access is unavailable and the cache is already complete.

Results go under `../data/cpatk_tool_comparison` unless `CPATK_COMPARE_ROOT` is set. The latest submitted ID is saved in `latest_job.txt`. Standard output and error go in `logs/cpatk-compare-JOB.out` and `.err`. The completed job writes `comparison_JOB/index.html` and `comparison_JOB.tar.gz` automatically. The separate Mac instructions include an rsync command that reads the job ID remotely. If a discrepancy check fails, inspect the diagnostic archive and the logs before interpreting it. A killed job may leave a partial directory. Use a fresh job ID.

## Read the results

Each of A549, ES2 and HCC44 supplies three plates of 384 wells. Each test plate has 328 guide wells and 56 EMPTY controls excluded from fitting and matching. We require 1,705 complete shared features in these particular files. For each fold, retain only features with a positive reference IQR for all methods. Sparse or incomplete inputs are outside this fixed benchmark. The held-out wells never set scaling values or determine the varying-feature mask.

Each of the 2,952 treated wells has 656 eligible reference wells on the two other plates in its line. Removing wells at the same row and column leaves 654. That restriction is applied after fitting. A positive has the same guide RNA, even if a different guide targets the same gene. Chance is the number of positives divided by the eligible reference count for each query. A rank-one tie scores the proportion of tied wells with the right guide. For AP we order exact ties by reference plate and then well. AP averages precision at each rank occupied by a positive. We average AP over queries, so guides with more wells contribute more. The two address rules reuse the same physical wells. Do not add them together as independent observations.

Start with the different-address view in `index.html`. The controls switch between rules and expand the plate-level results. Check the agreement rows before drawing biological conclusions. Under equal scaling the closest well, score and AP should agree even when absolute accuracy is low. Inspect gains and losses separately when SD replaces IQR. A positive difference on this dataset is exploratory and would need evaluation on a new screen. The same test wells were used to inspect both choices.

| File | What to inspect |
|---|---|
| `checks.tsv` | Exact counts for populations, reference sizes and top decisions. Absolute tolerance of 10⁻¹⁰ for the largest scaling and AP differences. Failures return a non-zero exit code. |
| `summary.tsv` | Rows for each rule and either all wells, each cell line or each plate. Credit columns sum correct scores. Accuracy, chance and mean AP are fractions. `standard_change_pp` is the change in percentage points. |
| `queries.tsv.gz` | All 6,912 status rows. Filter `status=scored` for the 5,904 comparisons. Match on cell line, plate, well, guide and rule. `top1_credit` and `expected` are native. `cpatk_*` columns are the rank audit. `robustize_*` and `standardize_*` are the two external analyses. |
| `scaling_changes.tsv.gz` | Wells that changed top score under SD scaling. A change of nearest neighbour alone need not change the score. |
| `folds.tsv` | Reference plates, retained feature counts and feature-list digests. Timings are diagnostic wall times for the rank calculations, excluding shared setup and native retrieval. They cannot establish a software speed advantage. |
| `inputs.tsv`, `provenance.json` | Raw file digests, immutable source URLs, run time, Slurm ID, package versions and code hashes. |
| `sha256.tsv` | SHA-256 for every other result file. The archive is read back and checked before publication. |

The new Python tests cover both library calls, held-out scaling, address filtering, exact ties, control exclusion, rank mathematics, failed checks and report generation. The isolated coverage measurement applies to this comparison directory only. The original project coverage report is unchanged.

## Check the individual predictions independently

The Slurm worker also replays standard-deviation scaling from the original nine files using a separate NumPy and SciPy calculation. This avoids calling Pycytominer or copairs for scaling and ranking. Treat the archive as checked when the entire Slurm job completes with exit code 0. The same replay can be run locally. On a Mac with a copy of the supplementary data ZIP, also compare the reference choices with the earlier Dundee job 694558.

```bash
python -m benchmarks.tool_comparison.verify --data-dir "$CACHE" --output-dir "$OUT" \
    --study-archive "$HOME/Downloads/CPATK_supplementary_data.zip"
```

Omit `--study-archive` to perform just the independent SD calculation. The comparison expects the original ZIP, including `figures/audit/queries_dundee.tsv.gz`. Both checks use the same study wells. This is a numerical replication, not another biological study.

On perfectly symmetric artificial data, converting a distance to inverse similarity can turn two nearly equal values into an exact tie at floating-point precision. A separate test covers that case. The checks deliberately flag disagreements in scores or ranks instead of silently rounding them away.
