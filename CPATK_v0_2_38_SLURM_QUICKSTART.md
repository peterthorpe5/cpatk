# CPATK v0.2.38 Slurm quick start

Version 0.2.38 retains the scientifically validated v0.2.37 workflows and
hardens environment initialisation. Each current production shell can locate
common Miniconda, Anaconda, Miniforge and Mambaforge installations. On other
layouts, pass `CPATK_CONDA_SH` explicitly.

## 1. Install or update the environment

```bash
source /path/to/conda/etc/profile.d/conda.sh
conda activate cpatk
cd /path/to/cpatk
python -m pip install -e ".[all]"
cpatk-runtime-info --output cpatk_runtime_info.tsv
```

## 2. Check a compute node

If the submission environment already exposes the CPATK commands:

```bash
sbatch examples/check_cpatk_slurm_environment.sh
```

The log should show the resolved Python executable, CPATK 0.2.38 and dependency
versions. If SciPy reports a `GLIBCXX` error, see
`docs/CPATK_CLUSTER_ENVIRONMENT_TROUBLESHOOTING.md`.

## 3. Submit a workflow robustly

```bash
CPATK_CONDA_SH=/path/to/conda/etc/profile.d/conda.sh \
CONDA_ENV_NAME=cpatk \
CPATK_SOURCE_DIR=/path/to/cpatk \
sbatch run_cpatk_v0_2_37_multidataset_preprocess_first_slurm.sh
```

`CPATK_SOURCE_DIR` is optional. When supplied, the job installs that checkout
in editable mode after activating the environment.

The scripts fail with a clear message when a requested environment cannot be
activated. They do not silently continue with the login-node Python.

## 4. Dataset-specific validated scripts

```text
run_cpatk_v0_2_37_multidataset_preprocess_first_slurm.sh
run_malaria_cpatk_v0_2_37_fast_tmp_parquet_slurm.sh
run_mitotox_cpatk_v0_2_37_fast_tmp_parquet_slurm.sh
run_cpatk_v0_2_37_comprehensive_synthetic_latent_validation_slurm.sh
```

These names preserve provenance for the v0.2.37/v0.2.36 validation runs. Before
reuse, override every project path, metadata column and scheduler resource that
does not match the new study.

## 5. Runtime evidence

The hardened scripts write `runtime_info.tsv`, including:

- CPATK and Python versions;
- resolved Python executable;
- conda prefix;
- NumPy, pandas, SciPy, scikit-learn and Matplotlib versions;
- optional Plotly and PyTorch versions or `not_installed`.

Keep this table with `run_configuration.tsv`, scheduler logs, command logs and
the final HTML report.
