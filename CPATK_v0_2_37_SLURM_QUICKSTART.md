# CPATK v0.2.37 University of Dundee Slurm quick start

## Install

```bash
conda activate cpatk
python -m pip install --upgrade --force-reinstall --no-deps \
  ./cpatk-0.2.37-py3-none-any.whl
python -c "import cpatk; print(cpatk.__version__); print(cpatk.__file__)"
```

Expected version: `0.2.37`.

## Dundee allocation

The supplied scripts use:

```bash
#SBATCH --account=barton
#SBATCH --partition=general
#SBATCH --qos=normal
#SBATCH --time=3-00:00:00
```

## Submit validation jobs

```bash
sbatch run_cpatk_v0_2_37_comprehensive_synthetic_latent_validation_slurm.sh
sbatch run_malaria_cpatk_v0_2_37_fast_tmp_parquet_slurm.sh
sbatch run_mitotox_cpatk_v0_2_37_fast_tmp_parquet_slurm.sh
```

Each script automatically creates a compact review bundle after successful
analysis. The final Slurm log prints the exact `.tar.gz` path.

Disable automatic collection only when needed:

```bash
AUTO_COLLECT_REVIEW_BUNDLE=0 sbatch <script>
```

Override the review-bundle location:

```bash
BUNDLE_OUT_DIR=/path/to/review_bundles sbatch <script>
```

## Manual collection

Synthetic:

```bash
bash collect_cpatk_v0_2_37_synthetic_validation_bundle.sh \
  /path/to/cpatk_v0_2_37_comprehensive_synthetic_latent_<tag>
```

Malaria or mitotox:

```bash
bash collect_cpatk_v0_2_37_individual_review_bundle.sh \
  /path/to/result_directory malaria
```

or:

```bash
bash collect_cpatk_v0_2_37_individual_review_bundle.sh \
  /path/to/result_directory mitotox
```
