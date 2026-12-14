# Reproduce the CPATK benchmarks

This directory contains the entry points for the CPATK 0.3.0 methods study. From a fresh checkout, the workflow can generate the ten raw experiments, train the three representations in thirteen synthetic scenarios, download the nine measured Cell Health plates, run the held-out public analysis and reproduce two published Cell Health results and predict mechanism on two chemical datasets. It rebuilds the four editable PowerPoint figures from the outputs of the selected run. The top-level `index.html` links the experiments, their numerical evidence and the figures. `benchmark_summary.html` is a portable one-file summary with embedded tables, the published figure and all four editable figures.

## Public studies and the two-job run

The full workflow includes BBBC021 and the independent Broad LINCS U2OS 24-hour cohort. Each uses leave-one-compound-out fits for scaled features, PCA and the native encoder. The new stages use the active CPATK environment and the same three seeds. To run only these additions use [Mac and Dundee commands, from Git through rsync](../docs/manual/dundee.md). The [study protocol and output dictionary](../docs/manual/public-studies.md) explains population selection, downloads, training and interpretation. Both standalone HTML reports contain the numerical evidence.

## Install once

Run the commands from the CPATK repository root. The main environment runs CPATK, PyTorch, the descriptive public analyses, software tests and figure generation. The second environment keeps the published analysis software at the versions used for these comparisons. Both environments install CPATK from the same checkout.

```bash
# On a new workstation only. If cpatk-030 already exists, activate it below.
conda env create --file environment.yml
conda activate cpatk-030
python -m pip install -e ".[test,parquet,interactive,contrastive]" xlsxwriter lxml pymupdf
python -m pip check
cpatk-runtime-info

# Create once for the two published comparisons.
conda env create --file benchmarks/environment-published.yml
conda run -n cpatk-published python -m pip install -e .
conda run -n cpatk-published python -m pip check
export CPATK_PUBLISHED_PYTHON="$(conda run -n cpatk-published which python)"
```

On Dundee, activate your existing CUDA-capable `cpatk-030` environment. Complete the editable install and add the three figure dependencies shown above. Use a cluster-compatible PyTorch build for the A40, as in the [Dundee installation guide](../docs/DUNDEE.md). Keep the former environment and the pinned publication environment distinct. After reconnecting, activate `cpatk-030` and set `CPATK_PUBLISHED_PYTHON` again. The default CLI interpreter is the active `python`. `CPATK_PYTHON` can select an explicit executable.

## Two independent unseen-compound stages

| Stage or option | Action | First output to inspect |
|---|---|---|
| `python benchmarks/fetch_data.py --scope compounds --data-dir CACHE` | Download the three BBBC021 files and 16 LINCS files, verify SHA-256 and reuse verified files. | `compounds/inputs.tsv` gives every public URL, digest and size. |
| `bash benchmarks/run.sh --stage bbbc021` | Hold out one of 38 drugs at a time and compare the three representations across all 103 drug–dose treatments. | `bbbc021/index.html`, followed by `bbbc021/queries.tsv.gz`. |
| `bash benchmarks/run.sh --stage lincs` | Apply the same protocol to all eligible annotated parent compounds on 15 U2OS 24-hour plates. | `lincs/well_inclusion.tsv.gz` gives inclusion and exclusion at the well level. |
| `--data-dir`, `--output-dir` | Select the persistent input cache and the parent results directory, respectively. The runner creates one subdirectory per study. | Completion receipt in each study directory. |
| `--device cpu` or `--device cuda` | Select the training device. CPU is sufficient for the two new experiments. | `settings.json` and the recorded native fit device. |
| `--threads N`, `--offline` | Bound CPU work and require checksum-matched cached inputs on the compute node. | Slurm log and `packages.txt`. |
| `bash benchmarks/collect_compounds.sh` | Verify both receipts and package only the completed studies and available logs. | Combined `index.html` and sibling `.tar.gz`. |

The primary comparison uses seed 42. Seeds 101 and 202 measure training sensitivity on identical folds. Read per-dose accuracy, equally weighted compound accuracy and class-balanced accuracy together. The paired interval resamples compounds within mechanism. [Exact method and output dictionary](../docs/manual/public-studies.md)

## Run everything locally

The following commands can be used on macOS or Linux. Use Bash. A network connection is required the first time public files are fetched. Choose a persistent cache if several people or runs share a machine. Run on a workstation or compute allocation with enough memory for a 3,456 × 3,456 distance matrix and the public PyTorch fits. On Dundee, use the Slurm instructions below.

```bash
cd /Users/PThorpe001/github_repos/cpatk   # on another workstation, use its checkout
conda activate cpatk-030
export CPATK_PUBLISHED_PYTHON="$(conda run -n cpatk-published which python)"
CACHE="$PWD/runs/benchmark-inputs"
OUT="$PWD/runs/benchmark-cpu"
bash benchmarks/run.sh --stage fetch --data-dir "$CACHE"
bash benchmarks/run.sh --stage all --offline --data-dir "$CACHE" \
  --output-dir "$OUT" --device cpu --threads 2
open "$OUT/index.html"                    # macOS
```

`all` also downloads its required inputs automatically when run without `--offline`. For Linux use a browser to open `$OUT/index.html`. Use a new output root to compare devices or model thread settings. Training uses fixed seeds, but numerical libraries, threads, hardware and PyTorch builds can change model optimisation and near-ties.

## Individual stages

Each row below can be run with `bash benchmarks/run.sh --stage NAME --data-dir "$CACHE" --output-dir "$OUT"`. For publication stages or the complete workflow, set `CPATK_PUBLISHED_PYTHON` first. For compute nodes, append `--offline`. The raw and latent simulations generate their inputs from the recorded seeds.

| Stage | Inputs and computation | Where to look |
|---|---|---|
| `fetch` | Download or verify nine original plate files, the processed matrix and saved Way analysis notebook, and the archived Kalinin preprocessing, figure code and font. Every file has an expected SHA-256 digest. | The publication files, archived figure sources and `plates/PLATE/PLATE_augmented.csv.gz` are under the data cache. |
| `tests` | Run the core package, orchestration, full-public, publication-comparison and figure tests. The external calculations use their pinned interpreter. | Five JUnit XML files in `tests/`. The existing Dundee coverage job also produces the named-function coverage audit. |
| `raw` | Run ten assay designs at seeds 42, 101, 202, 303 and 404. Generate raw measurement tables, reconstruct sites/wells and check counts, measured area and identity against truth. | `raw/assay_runs.tsv`, `raw/assay_designs.tsv`, and a report/truth/configuration for each design and seed. |
| `latent` | Run 65 scenario–seed fits. Compare robust-scaled features, 16-component PCA and the native encoder on the same validation queries. The comprehensive preset explicitly fixes 48 compounds, 240 features and up to 80 epochs. | `latent/index.html`, `synthetic_validation_decision_summary.tsv`, the metric table, per-seed generated profiles, split membership and nearest neighbours. |
| `public` | Score scaled-feature same-guide retrieval on other plates in the same cell line, with and without repeating the well address. | `public/public_retrieval.tsv`, `public/public_queries.tsv.gz`, input digests, retained features and `public/index.html`. |
| `public-full` | Fit scaled features, PCA and the native encoder in nine separate held-out plate evaluations. Run independent coordinate/denominator checks, descriptive QC, plate prediction, stability and a pooled display fit. | `public-full/index.html`, `models/by_line.tsv`, `models/by_plate.tsv`, `models/equal_guide_weights.tsv`, `models/heldout_queries.tsv.gz` and `profiles/`. |
| `way` | Recompute the six within-guide and between-guide replicate-correlation endpoints and their six null thresholds using the authors’ 949-feature matrix and saved notebook. | `way/way_reproduction.tsv`, `way_target_medians.tsv` and `way_pair_counts.tsv`. A discrepancy beyond the displayed precision fails the stage. |
| `kalinin` | Execute archived preprocessing on the nine plates, rank guide replicates using CPATK cosine distances, check individual AP against copairs and compare 18 reported percentages. | `kalinin/kalinin_reproduction.tsv`, per-query AP, per-plate-pair mAP and final guide probabilities. The original figure code also regenerates the published plot and checks all 1,800 group-level results. A disagreement with Figure 3A fails the stage. |
| `figures` | Read `raw`, `latent`, `public` and `public-full` from the same run. Reconstruct the synthetic query counts from truth and saved neighbours. Write four editable chart decks from these and held-out public results. | `figures/Figure_*.pptx` and their source tables in `figures/data/`. Open each chart’s **Edit Data** command in PowerPoint. |
| `report` | Check all eight analysis/test/figure completion records, read the new tables and compile the cross-study summary. | `index.html` at the run root. Keep the directory hierarchy for its links and downloadable evidence. |

For just the published comparisons:

```bash
bash benchmarks/run.sh --stage way --data-dir "$CACHE" --output-dir "$OUT"
bash benchmarks/run.sh --stage kalinin --data-dir "$CACHE" --output-dir "$OUT"
cat "$OUT/way/way_reproduction.tsv"
cat "$OUT/kalinin/kalinin_reproduction.tsv"
```

To render the four PowerPoints as PDF, SVG and PNG as well, supply a local LibreOffice executable. The editable output and rendering share the same chart data and axes.

```bash
python benchmarks/figures/make_figures.py --data-dir "$OUT/figures/data" \
  --output-dir "$OUT/figures" --office /Applications/LibreOffice.app/Contents/MacOS/soffice
# On Linux, use --office "$(command -v soffice)".
```

## Dundee Slurm

After the changes have been pushed from the Mac, use the existing checkout on Dundee. `git pull --ff-only` keeps local changes visible if Git cannot fast-forward. Run the installation commands above if the updated benchmark dependencies are new to the environment.

```bash
ssh PThorpe001@login.compute.dundee.ac.uk
cd "$HOME/data/2025_jason_cell_painting/cpatk"
git pull --ff-only origin main
conda activate cpatk-030
python -m pip install -e ".[test,parquet,interactive]" xlsxwriter lxml pymupdf
python -m pip check
# Once only, if the publication environment has not yet been created:
# conda env create --file benchmarks/environment-published.yml
conda run -n cpatk-published python -m pip install -e .
export CPATK_PUBLISHED_PYTHON="$(conda run -n cpatk-published which python)"
export CPATK_BENCH_CACHE="$HOME/data/2025_jason_cell_painting/data/cpatk_benchmark_inputs"
export CPATK_BENCH_OUT="$HOME/data/2025_jason_cell_painting/data/cpatk_benchmark_run_01"
bash benchmarks/submit_dundee.sh
```

The launcher downloads and verifies the input cache on the login node before submission. The test job runs first. The independent analyses depend on successful tests. The two added chemical jobs run on CPU. The synthetic latent and full Cell Health jobs request a GPU. Figure generation waits for its raw, latent and public inputs. The final report waits for the figures and both published comparisons and the two chemical studies. Defaults are account `barton`, partition `general`, QoS `normal` and `a40:1`. Set `CPATK_ACCOUNT`, `CPATK_PARTITION`, `CPATK_QOS` or `CPATK_GPU` if the allocation changes. The launcher prints an exact submission record path, also written below the output root.

```bash
# Pass the exact jobs.XXXXXXXX path printed by the launcher if several submissions exist.
JOBS_FILE=$(ls -t "$CPATK_BENCH_OUT"/jobs.* | head -1)
IDS=$(awk 'NR>1 {a=a s $2; s=","} END {print a}' "$JOBS_FILE")
squeue -j "$IDS"
sacct -j "$IDS" --format=JobID,JobName%24,State,Elapsed,ExitCode,MaxRSS
ls -lh "$CPATK_BENCH_OUT/index.html"
```

For a stopped job inspect `$CPATK_BENCH_OUT/logs/cpb-STAGE-JOBID.err` and the matching `.out`. The launcher records each accepted ID immediately, including when a later submission fails. A blocked dependency cannot produce a completed report. A retry reuses completed stages after checking their evidence. An incomplete, unlocked stage is moved to `incomplete/` before the new attempt. A simultaneous writer gets a lock error. If a node was killed, confirm its job has ended and then use `rmdir "$CPATK_BENCH_OUT/.locks/STAGE"` for that specific stale, empty lock directory before retrying. A new run root allows an independent repeat.

To archive on Dundee and download on the Mac after the report completes:

```bash
# Dundee, in the same shell as CPATK_BENCH_OUT
test -s "$CPATK_BENCH_OUT/index.html" && \
  tar -czf "${CPATK_BENCH_OUT}.tar.gz" -C "$(dirname "$CPATK_BENCH_OUT")" "$(basename "$CPATK_BENCH_OUT")"

# Mac, in a separate terminal
cd "$HOME/Downloads"
rsync -avhP PThorpe001@login.compute.dundee.ac.uk:~/data/2025_jason_cell_painting/data/cpatk_benchmark_run_01.tar.gz .
tar -xzf cpatk_benchmark_run_01.tar.gz
open cpatk_benchmark_run_01/index.html
```

If the login node cannot reach the data host, run `--stage fetch` on the Mac, then transfer the cache with `rsync -av "$CACHE/" PThorpe001@login.compute.dundee.ac.uk:~/data/2025_jason_cell_painting/data/cpatk_benchmark_inputs/`. The Dundee launcher accepts a complete verified cache without another download. Pycytominer 1.2.2 ships its feature blocklist with the package. The selected compute interpreters and all input/output locations must be on storage visible to the nodes.

## What the comparisons establish

**Way et al.** The input has 3,456 wells. The original row order, EMPTY annotation and lower-triangle grouping are material to this comparison. For each line and target annotation, the positive median was calculated either within a guide or between distinct guides targeting the same annotation. Negative groups followed the archived notebook, including its treatment of cross-line pairs. The cut-off was the line-specific 95th percentile of the corresponding negative-group medians. Within-guide results count 59 target groups per line, and the distinct-guide definition yields 53 assessable groups. The package-level distance function supplies the Pearson correlations. [Study](https://doi.org/10.1091/mbc.E20-12-0784) · [Analysis notebook and processed inputs](https://github.com/broadinstitute/cell-health/tree/30ea5de393eb9cfc10b575582aa9f0f857b44c59)

**Kalinin et al.** Figure 3A compares guides with exactly six wells in a line against the cutting controls. The published implementation compares each of three plate pairs separately. Under each pairing rule a query has one eligible positive and 128 controls, so average precision equals the reciprocal rank of the positive. CPATK cosine-based ranks were checked against copairs AP. The archived implementation pools plates for the standardised branch and scales each plate for median/MAD. Feature selection leaves 396 and 506 features respectively. The figure-generation code combines raw plate-pair probabilities by Stouffer’s method and applies 0.05 to the combined value. The per-pair copairs routine also computes adjusted probabilities. The original figure script runs with its unmodified numerical settings. The wrapper sets its thread count and private cache directory. The benchmark follows the figure-generation code. Its null uses one million draws and seed zero. The original and reproduced guide-level mAP, combined probabilities and displayed percentages are available for comparison. [Figure 3A](https://doi.org/10.1038/s41467-025-60306-2) · [Archived code](https://doi.org/10.5281/zenodo.15609938)

Both analyses reuse Cell Health. Reproduction establishes agreement with published computations for these profiles. The CPATK full-public stage separately tests recovery of familiar guide labels on another plate. The BBBC021 and LINCS stages each hold out all concentrations of a compound to test mechanism recovery in two independent screens. [Decision guide and independent study](../docs/CHOOSING_AN_ANALYSIS.md)

## Files, versions and configuration

The data cache stores original compressed inputs under their original names. New numerical evidence uses TSV or TSV.GZ, with Parquet for large public matrices. Each completed stage records its interpreter, completion time, Slurm ID where available and installed packages. A saved completion record only supports reuse of its matching run settings. For a changed package or edited benchmark protocol, select a fresh output directory.

The analysis settings are defined in `runner.py`. Public fold membership, normalisation and early stopping are in `public_full/`. The article’s matching definitions, significance procedure, expected values and their tests are in `published/`. The scripts select the same five seeds for the raw and latent suites. The public model seed is 42. The `figures/data/` tables inside this source folder provide a compact reference for the published figure tests. New figures use the tables under your selected output root. Local and cluster data paths, trained weights and the manuscript itself belong outside the source checkout. [Raw experimental designs and negative controls](../docs/VALIDATION.md) · [Tool reference](../docs/ANALYSIS_TOOLS.md)

## Recheck the published Dundee-versus-CPU Cell Health comparison

The optional cross-run audit uses two completed full Cell Health run directories and the nine verified original plates. It recomputes stored neighbour identities and fractional credit, measures the contribution of repeated addresses and calculates paired guide-level intervals. Use the full directories containing `models/`; the small archived query tables alone can support a comparison of scores but cannot recover the fitted coordinates. The two compact query fixtures under `public_full/audit/` test the numerical assertions in the current manuscript.

```bash
python benchmarks/public_full/audit_public.py \
  --dundee-dir "$DUNDEE_FULL" --cpu-dir "$CPU_FULL" \
  --original-profiles "$CACHE/plates" --output-dir "$PWD/runs/cell-health-paired-audit"
```

## Rebuild the workflow diagrams and compound comparison

The main `figures` stage regenerates Figures 1–4 from that run. Use the command below to create Schemes 1–2 and Figure 5 from the checked-in templates and the paired, compound-weighted measurements in `benchmarks/figures/data/S08_paired_compound_differences.tsv`. This table captures the study runs and stays fixed when you rerun a benchmark. Supply an explicitly recomputed table with `--source` for another run of the same design. Six study/seed combinations and their counts are checked before writing.

```bash
python -m pytest -q -c benchmarks/figures/pytest.ini benchmarks/figures/tests
python benchmarks/figures/workflow_figures.py --output-dir runs/illustrations
python benchmarks/figures/workflow_figures.py --output-dir runs/illustrations \
  --render --office /Applications/LibreOffice.app/Contents/MacOS/soffice
```

For Linux rendering use `--render --office soffice` with LibreOffice on PATH. Without rendering, PowerPoint files remain editable. Change a bar with **Edit Data** in PowerPoint. The adjacent mean changes and intervals are separate text boxes. Regenerating from the TSV keeps both consistent.

The full public report and the benchmark index use one pooled coordinate system for the interactive map. The nine separately fitted outer folds supply the guide scores. See the [worked example and advice for other experiments](../docs/manual/experimental-design.md).

In a complete benchmark report, use **Which representation retrieved more matches?** to change the Cell Health line or address policy. For the two compound screens select the training seed, weighting and scaling. The cap is available at seed 42 only. The bars are calculated from the current run's `by_line.tsv`, `metrics.tsv` and `sensitivity_metrics.tsv`. A partial or non-standard design keeps its numerical tables without the selector. The original fits and scores are unchanged by using the controls.

For an optional end-to-end run on all nine real plates, set the following variables. The second audit reuses the archived CPU and Dundee query tables. If those two archives are unavailable leave the three audit variables unset. The measured pipeline will still run when `CPATK_TEST_PROFILES` is set.

```bash
CACHE="${CACHE:-$PWD/runs/inputs}"
python benchmarks/fetch_data.py --scope public --data-dir "$CACHE"
export CPATK_TEST_PROFILES="$CACHE/plates"
export CPATK_AUDIT_PROFILES="$CPATK_TEST_PROFILES"
export CPATK_AUDIT_DUNDEE="$HOME/Downloads/full_public_694558"
export CPATK_AUDIT_CPU="$HOME/Downloads/CPATK_benchmark_results_CPU/public-full"
python -m pytest -q -c benchmarks/public_full/pytest.ini benchmarks/public_full/tests
```

The measured integration test runs two CPU epochs per fit. Use the full benchmark for publication estimates.
