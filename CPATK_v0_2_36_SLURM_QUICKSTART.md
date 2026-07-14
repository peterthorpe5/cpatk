# CPATK v0.2.36 University of Dundee Slurm quick start

## Confirm installation

```bash
conda activate cpatk
python -c "import cpatk; print(cpatk.__version__); print(cpatk.__file__)"
```

Expected version:

```text
0.2.36
```

## Current Dundee allocation

The supplied production scripts explicitly request:

```bash
#SBATCH --account=barton
#SBATCH --partition=general
#SBATCH --qos=normal
#SBATCH --time=3-00:00:00
```

The `general` partition and normal QoS currently have a three-day walltime
limit. Do not request five days on `general`, because the job will remain pending
with `PartitionTimeLimit`.

Check the live configuration before a long run:

```bash
sinfo -o "%P max-time=%l nodes=%D state=%a"
sacctmgr show assoc where user="${USER}"
sacctmgr show qos format=Name,MaxWall,MaxJobs,MaxSubmit,UsageFactor
```

## Submit the multi-dataset stress test

Run from the directory containing `cpatk_multidataset_manifest.tsv` and
`cpatk_multidataset_master_metadata.tsv`:

```bash
sbatch run_cpatk_v0_2_36_multidataset_preprocess_first_slurm.sh
```

Monitor:

```bash
squeue -u "${USER}"
scontrol show job <JOB_ID>
tail -f cpatk_multi_cp.<JOB_ID>.out
```

Cancel if needed:

```bash
scancel <JOB_ID>
```

## Other supplied jobs

```bash
sbatch run_malaria_cpatk_v0_2_36_fast_tmp_parquet_slurm.sh
sbatch run_mitotox_cpatk_v0_2_36_fast_tmp_parquet_slurm.sh
sbatch run_cpatk_v0_2_36_comprehensive_synthetic_latent_validation_slurm.sh
```

## Native contrastive outputs

The multi-dataset job writes the CPATK-native results to:

```text
12_contrastive_learning/
13_contrastive_learning_moa/
```

The published external CLIPn backend is not run by default.

## Collect a completed multi-dataset run

```bash
bash collect_cpatk_multidataset_review_bundle_v0_2_36.sh \
  /path/to/cpatk_v0_2_36_multidataset_<RUN_TAG>
```
