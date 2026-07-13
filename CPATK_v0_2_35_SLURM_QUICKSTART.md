# CPATK v0.2.35 Slurm quick start

## Check access

```bash
scontrol show part
sacctmgr show assoc where user=$USER
sacctmgr show user $USER
sinfo -o '%n,%G'
```

## Install or update CPATK

```bash
unzip cpatk_v0_2_35.zip
python -m pip install -e cpatk_v0_2_35_full
```

## Small environment check

```bash
sbatch cpatk_v0_2_35_full/examples/check_cpatk_slurm_environment.sh
```

## Production runs

```bash
sbatch run_malaria_cpatk_v0_2_35_fast_tmp_parquet_slurm.sh
sbatch run_mitotox_cpatk_v0_2_35_fast_tmp_parquet_slurm.sh
sbatch run_cpatk_v0_2_35_multidataset_preprocess_first_slurm.sh
```

## Monitor and cancel

```bash
squeue --me
scontrol show job <JOB_ID>
sacct -j <JOB_ID> --format=JobID,State,Elapsed,MaxRSS,AllocCPUS
scancel <JOB_ID>
```

The scripts default to the `general` partition, 16 CPUs, and one A40 GPU. Edit
the `#SBATCH` header or override resources on the `sbatch` command line if the
available Dundee partition/account/QoS association differs.
