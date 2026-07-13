# CPATK Slurm examples

CPATK v0.2.35 uses Slurm for University of Dundee HPC examples. Submit the
small environment check with:

```bash
sbatch examples/check_cpatk_slurm_environment.sh
```

Production dataset scripts are stored at the package root:

```bash
sbatch run_malaria_cpatk_v0_2_35_fast_tmp_parquet_slurm.sh
sbatch run_mitotox_cpatk_v0_2_35_fast_tmp_parquet_slurm.sh
sbatch run_cpatk_v0_2_35_multidataset_preprocess_first_slurm.sh
```

Use `scontrol show part` and `sacctmgr show assoc where user=$USER` before
submission. Override partition, account or QoS on the `sbatch` command line if
required by the current cluster association.
