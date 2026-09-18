# CPATK Slurm examples

The repository includes validated dataset workflows and a small environment
check. Batch shells cannot assume that an interactive shell has initialised
conda.

Submit the check from an already activated environment:

```bash
sbatch examples/check_cpatk_slurm_environment.sh
```

For production scripts, either submit from an activated shell or explicitly
provide the conda initialisation file and environment:

```bash
CPATK_CONDA_SH=/path/to/conda/etc/profile.d/conda.sh \
CONDA_ENV_NAME=cpatk \
sbatch run_cpatk_v0_2_37_multidataset_preprocess_first_slurm.sh
```

The v0.2.37 filenames identify the scientific validation workflow. The v0.2.38
maintenance release hardens their environment discovery and records
`runtime_info.tsv`; it does not relabel historical results.

Inspect the current cluster association before submission:

```bash
scontrol show part
sacctmgr show assoc where user="$USER"
```

Override account, partition, QoS, memory, time and GPU resources for the
current cluster. The repository defaults describe the Dundee validation runs,
not a universal allocation.
