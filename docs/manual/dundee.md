# From the Mac to Dundee and back

These commands add the cumulative source update to the Mac checkout, push your reviewed files, pull the same branch on Dundee and run **only the two added public experiments**. The completed Cell Health jobs do not need repeating. All paths assume the Dundee project directory and Mac checkout used for the previous validation.

## 1. Apply the update on the Mac

Download `CPATK_three_public_studies_update.zip` into Downloads. These commands create a fresh unpacking directory. The zip contains the changed repository paths under `repo/` and a list of exactly those paths in `files.txt`.

```bash
REPO=/Users/PThorpe001/github_repos/cpatk
STAGE=$(mktemp -d "$HOME/Downloads/cpatk-update.XXXXXXXX")
unzip -q "$HOME/Downloads/CPATK_three_public_studies_update.zip" -d "$STAGE"
cd "$REPO"
git status --short
git pull --ff-only
rsync -avhn "$STAGE/repo/" "$REPO/"
rsync -avh --backup --backup-dir="$STAGE/before-sync" "$STAGE/repo/" "$REPO/"
git add --pathspec-from-file="$STAGE/files.txt"
git diff --cached --stat
git diff --cached --check
git commit -m "Document all CPATK analyses and benchmark unseen compounds on BBBC021 and LINCS"
git push
git branch --show-current
git rev-parse --short HEAD
```

Check existing local changes and the staged diff before committing. The sync does not delete other files. Replaced local files have backups in `$STAGE/before-sync`. The bundle was prepared against main at `2358a0e` and also includes the earlier benchmark directory for installations that have not yet applied it. If you maintain changes to the same files, reconcile them with the backup before committing.

## 2. Pull and submit from Dundee

Log in using your working SSH hostname. Run the following **on Dundee** on the same branch as the Mac. If conda activation is not already initialised in that shell, initialise it as in the working CPATK environment.

```bash
cd "$HOME/data/2025_jason_cell_painting/cpatk"
git branch --show-current
git pull --ff-only
git rev-parse --short HEAD
conda activate cpatk-030
python -m pip install -e ".[test,parquet,interactive]"
python -m pip check
cpatk-runtime-info
python -m pytest -q -c benchmarks/pytest.ini benchmarks/tests/test_compounds.py
export CPATK_BENCH_CACHE="$HOME/data/2025_jason_cell_painting/data/cpatk_compound_inputs"
export CPATK_BENCH_OUT="$HOME/data/2025_jason_cell_painting/data/cpatk_compounds_01"
export CPATK_DEVICE=cpu
bash benchmarks/submit_compounds_dundee.sh
```

The previously tested `cpatk-030` already contains PyTorch. For a new CPU environment use the [installation guide](quick-start.md). CPU matches the included reference execution and is ample for these small folds. To repeat on A40, use a separate output root and set `CPATK_DEVICE=cuda`, with the existing CUDA-capable environment. The launcher verifies the 19 published source files on the login node, then submits independent BBBC021 and LINCS jobs. Defaults are account `barton`, partition `general`, QoS `normal`, one CPU (matching the reference run), 24 GB and a six-hour limit per job. `CPATK_ACCOUNT`, `CPATK_PARTITION`, `CPATK_QOS`, `CPATK_THREADS` and `CPATK_GPU` override the corresponding allocation settings. Different numerical libraries or thread counts can change an encoder fit.

If the login node lacks internet access, run the fetch command from [public studies](public-studies.md) on the Mac and use rsync to copy the resulting cache contents into `$CPATK_BENCH_CACHE/` on Dundee. The submitter rechecks the hashes locally and reuses matching files.

## 3. Monitor, inspect and collect on Dundee

If you reconnect, re-export the same `CPATK_BENCH_OUT` value first and return to the checkout. Use the exact `jobs.XXXXXXXX` file printed by the launcher if you have submitted more than once.

```bash
JOBS_FILE=$(ls -t "$CPATK_BENCH_OUT"/jobs.* | head -1)
cat "$JOBS_FILE"
IDS=$(awk 'NR>1 {ids=ids sep $2; sep=","} END {print ids}' "$JOBS_FILE")
squeue -j "$IDS"
sacct -j "$IDS" --format=JobID,JobName%24,State,Elapsed,ExitCode,MaxRSS
ls -lh "$CPATK_BENCH_OUT"/logs/
# After both jobs report COMPLETED and 0:0
bash benchmarks/collect_compounds.sh
```

To include your completed Cell Health study in the overview, optionally set `CPATK_CELL_HEALTH_DIR` to the full run directory containing `models/by_line.tsv` and `models/public_verification.tsv` before collection. The collector reads its verification table and imports the measured guide totals. The other two reports are embedded as standalone downloads in the overview.

Collection verifies study identities, completion receipts, numerical outputs and scoreable queries, writes the two-study HTML index, then writes and gzip-tests `$CPATK_BENCH_OUT.tar.gz`. An incomplete study stops collection. Read its named Slurm log, resolve the error and resubmit. Completed stages with matching settings can be reused. Use a new output root when changing the device. If Slurm killed a running job, check that it has ended before removing its specific stale empty stage lock. [Troubleshooting](troubleshooting.md)

## 4. Download on the Mac

```bash
cd "$HOME/Downloads"
rsync -avhP PThorpe001@login.compute.dundee.ac.uk:~/data/2025_jason_cell_painting/data/cpatk_compounds_01.tar.gz ./
tar -xzf cpatk_compounds_01.tar.gz
open cpatk_compounds_01/index.html
```

The `.tar.gz` is the file to share for a Dundee verification and manuscript comparison. It contains both standalone HTML reports, machine-readable outcomes, per-fold evidence, environment records and available Slurm logs.

## Reproduce all other stages

The repository’s `benchmarks/README.md` covers the independent published-comparison environment, pinned Way and Kalinin protocols, raw and latent suites, and figure regeneration. `bash benchmarks/run.sh --stage all` runs all stages, including both new chemical studies. `bash benchmarks/submit_dundee.sh` submits the full dependency graph. The two-job procedure above only needs the CPATK environment.

```bash
# Core and newly added benchmark tests, from the checkout
python -m pytest -q tests
python -m pytest -q -c benchmarks/pytest.ini benchmarks/tests
python -m pytest -q -c benchmarks/public_full/pytest.ini benchmarks/public_full/tests
python -m pytest -q -c benchmarks/figures/pytest.ini benchmarks/figures/tests
conda run -n cpatk-published python -m pytest -q -c benchmarks/published/pytest.ini benchmarks/published/tests
```
