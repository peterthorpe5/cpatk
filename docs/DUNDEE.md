# Dundee installation and Slurm runs

Run the following in Bash on your usual Dundee login host after the release is on GitHub. The supplied Slurm scripts use account `barton`, partition `general` and QoS `normal`. The two individual study jobs and the multi-source job request an A40, 16 CPUs, 240 GB and three days. The full latent benchmark requests an A40, 16 CPUs, 96 GB and three days. The unit tests, raw-assay suite and public profiles use smaller CPU jobs. Submit from the repository root so Slurm's submission directory identifies the checkout.

## Obtain the source and install

This example uses `$HOME/github_repos/cpatk` on Dundee. Set `CPATK_REPO` to your existing cluster checkout if it lives elsewhere. The install goes into a dedicated conda environment on a filesystem visible to compute nodes. Start with your usual Dundee conda or Miniforge setup so that `conda info --base` succeeds.

```bash
export CPATK_REPO="${CPATK_REPO:-$HOME/github_repos/cpatk}"
mkdir -p "$(dirname "$CPATK_REPO")"
if [[ -d "$CPATK_REPO/.git" ]]; then
  git -C "$CPATK_REPO" switch main
  git -C "$CPATK_REPO" pull --ff-only origin main
else
  git clone --branch main https://github.com/peterthorpe5/cpatk.git "$CPATK_REPO"
fi
cd "$CPATK_REPO"
git log -1 --oneline
source "$(conda info --base)/etc/profile.d/conda.sh"
export CONDA_ENV_NAME=cpatk-030
# First install only. Skip this line if the environment already exists.
conda env create --file environment.yml
conda activate "$CONDA_ENV_NAME"
export CPATK_CONDA_SH="$(conda info --base)/etc/profile.d/conda.sh"
python -m pip install -e ".[all,test]"
python -m pip check
cpatk-runtime-info
```

Compare the commit with `git rev-parse HEAD` on the Mac. On subsequent pulls, activate the existing environment and repeat the pip install and dependency check when package requirements change. The CPATK version in runtime information should be 0.3.0. The real-study jobs use the native PyTorch backend by default. A compute-node diagnostic below records the installed PyTorch build, device visibility and NVIDIA driver. If your site manages PyTorch as a separate module or wheel, load the site-compatible build into the environment before installing the extras. If an import reports a missing `GLIBCXX` symbol, follow the [Dundee runtime diagnostic](CPATK_CLUSTER_ENVIRONMENT_TROUBLESHOOTING.md).

## Submit the verification jobs

```bash
cd "$CPATK_REPO"
export CPATK_RUN_ROOT="$HOME/data/2025_jason_cell_painting/data/cpatk_validation_030"
export CPATK_SCRIPTS_DIR="$CPATK_REPO/dundee"
mkdir -p "$CPATK_RUN_ROOT"
ENV_JOB=$(sbatch --parsable --gpus=a40:1 --export=ALL examples/check_cpatk_slurm_environment.sh)
ENV_JOB=${ENV_JOB%%;*}
TEST_JOB=$(sbatch --parsable --export=ALL dundee/test_install.sh)
TEST_JOB=${TEST_JOB%%;*}
RAW_JOB=$(sbatch --parsable --dependency=afterok:"$TEST_JOB" --export=ALL dundee/validate_assays.sh)
RAW_JOB=${RAW_JOB%%;*}
export CPATK_LATENT_DIR="$CPATK_RUN_ROOT/latent_$(date +%Y%m%d_%H%M%S)"
LATENT_JOB=$(OUT_DIR="$CPATK_LATENT_DIR" BASE_DIR="$CPATK_RUN_ROOT" sbatch --parsable --dependency=afterok:"$ENV_JOB":"$TEST_JOB" --export=ALL dundee/latent_benchmark.sh)
LATENT_JOB=${LATENT_JOB%%;*}
printf 'Environment %s\nTests %s\nRaw assays %s\nLatent benchmark %s\n' "$ENV_JOB" "$TEST_JOB" "$RAW_JOB" "$LATENT_JOB"
squeue -u "$USER"
```

The environment and tests run independently. The raw suite waits for the tests. The latent job waits for successful environment and test jobs. A Slurm dependency can remain pending after a preceding job fails. Fix the reported problem, then submit fresh jobs using the new job IDs. An unavailable GPU can lead a PyTorch installation to use CPU. Confirm the device directly in the environment job and each native training summary.

For the public measured profiles, fetch the pinned input once on a login node with outbound network access. Store it outside the checkout.

```bash
export CELL_HEALTH_DIR="$CPATK_RUN_ROOT/cell-health"
git clone --filter=blob:none --sparse https://github.com/broadinstitute/cell-health.git "$CELL_HEALTH_DIR"
git -C "$CELL_HEALTH_DIR" sparse-checkout set 1.generate-profiles/data/profiles
git -C "$CELL_HEALTH_DIR" checkout --detach 30ea5de393eb9cfc10b575582aa9f0f857b44c59
PUBLIC_JOB=$(sbatch --parsable --export=ALL dundee/public_profiles.sh)
PUBLIC_JOB=${PUBLIC_JOB%%;*}
sacct -j "$ENV_JOB,$TEST_JOB,$RAW_JOB,$LATENT_JOB,$PUBLIC_JOB" \
  --format=JobID,JobName%24,State,Elapsed,ExitCode,MaxRSS
```

For an existing pinned input directory, omit the clone and verify its revision with `git -C "$CELL_HEALTH_DIR" rev-parse HEAD`.

### Assemble the current cluster results in one offline HTML file

After the raw, latent and public jobs above have completed successfully, run these commands in the same activated shell. If you reconnect later, set the variables again to the completed job IDs and latent output directory from the submission. The following builds a report from those new numerical outputs.

```bash
cd "$CPATK_REPO"
NEW_EVIDENCE="$CPATK_RUN_ROOT/combined_${RAW_JOB}_${LATENT_JOB}_${PUBLIC_JOB}"
mkdir -p "$NEW_EVIDENCE"
cp "$CPATK_RUN_ROOT/raw_assays_$RAW_JOB"/assay_{runs,designs}.tsv "$NEW_EVIDENCE/"
cp "$CPATK_LATENT_DIR"/synthetic_{pass_fail,validation_decision}_summary.tsv "$NEW_EVIDENCE/"
gzip -nc "$CPATK_LATENT_DIR/synthetic_metric_summary.tsv" > "$NEW_EVIDENCE/synthetic_metric_summary.tsv.gz"
cp "$CPATK_RUN_ROOT/public_$PUBLIC_JOB"/public_{inputs,retrieval}.tsv "$NEW_EVIDENCE/"
cp "$CPATK_RUN_ROOT/public_$PUBLIC_JOB/public_queries.tsv.gz" "$NEW_EVIDENCE/"
python scripts/build_validation_report.py --evidence-dir "$NEW_EVIDENCE" --output "$NEW_EVIDENCE/index.html"
```

## Submit the private Dundee studies

The individual study launchers use these defaults. Set `RAW_DIR`, `RAW_METADATA` or `CLEANED_METADATA` when the real exports or maps have moved. Malaria uses `/home/pthorpe001/data/2025_jason_cell_painting/data/malaria/ML-BE009` and `ML-BE009-kvp.csv` (or its cleaned counterpart). Mitotox uses `/home/pthorpe001/data/2025_jason_cell_painting/data/mitotox/raw` and `metadata/KVP_MitotoxPlate_IXM_07042025.csv` (or its cleaned counterpart). Both use fresh, time-stamped project directories by default.

```bash
cd "$CPATK_REPO"
MALARIA_JOB=$(sbatch --parsable --export=ALL dundee/malaria.sh)
MITOTOX_JOB=$(sbatch --parsable --export=ALL dundee/mitotox.sh)
squeue -u "$USER"
```

For the multi-source study, point to the directory holding the two original study manifests. If necessary find them under the project data root first.

```bash
DATA_ROOT=/home/pthorpe001/data/2025_jason_cell_painting/data
find "$DATA_ROOT" -name cpatk_multidataset_manifest.tsv -print
read -r -p "Directory holding the source manifest and master metadata: " INPUT_CONFIG_DIR
export INPUT_CONFIG_DIR
export MANIFEST="$INPUT_CONFIG_DIR/cpatk_multidataset_manifest.tsv"
export MASTER_METADATA="$INPUT_CONFIG_DIR/cpatk_multidataset_master_metadata.tsv"
if [[ -s "$MANIFEST" && -s "$MASTER_METADATA" ]]; then
  head -n 2 "$MANIFEST"
  MULTI_JOB=$(sbatch --parsable --export=ALL dundee/multisource.sh)
  printf 'Multi-source job %s\n' "$MULTI_JOB"
fi
```

The manifest columns in order are `dataset`, `raw_path`, `metadata_table`, `assay_family`, `batch_hint` and `notes`. Raw directories must be readable on the compute node. The join in the workflow uses the formatted master plate map. Distinguish physical assay wells from source transfer wells in that map. The workflows write stage markers, configuration, QC and a final HTML file to their designated project directory. A node-local scratch run copies results back on exit. Inspect optional-stage logs and the backend status alongside Slurm's exit code.

## Read and retrieve results

```bash
cd "$CPATK_REPO"
sacct -j "$TEST_JOB,$RAW_JOB,$LATENT_JOB" --format=JobID,JobName%24,State,Elapsed,ExitCode,MaxRSS
tail -60 "slurm-cpatk-tests-$TEST_JOB.out"
cat "$CPATK_RUN_ROOT/raw_assays_$RAW_JOB/assay_designs.tsv"
find "$CPATK_RUN_ROOT" -maxdepth 3 \( -name index.html -o -name synthetic_validation_decision_summary.tsv \) -print
find /home/pthorpe001/data/2025_jason_cell_painting/data -maxdepth 4 -name '*v0_3_0*full_report.html' -print
```

Copy a complete selected report directory onto the Mac. In a Mac Bash terminal, enter the SSH destination you normally use (for example, an existing SSH alias) and paste the absolute result directory printed above.

```bash
read -r -p "Dundee SSH destination: " DUNDEE_SSH
read -r -p "Absolute Dundee result directory: " REMOTE_RESULT
LOCAL_RESULT="$HOME/Downloads/cpatk_results/$(basename "$REMOTE_RESULT")"
mkdir -p "$LOCAL_RESULT"
rsync -avh --progress "$DUNDEE_SSH:$REMOTE_RESULT/" "$LOCAL_RESULT/"
find "$LOCAL_RESULT" -maxdepth 1 -name '*.html' -print
open "$LOCAL_RESULT"
```

Open the top-level HTML in that directory. The raw suite also links to the per-design, per-seed reports. For private workflows the primary file ends in `full_report.html`. Keeping the directory structure preserves the figures, detailed tables and stage links.
