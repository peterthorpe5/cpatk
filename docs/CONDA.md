# Install and run CPATK with conda

## Use an existing installation

Open a terminal in the CPATK checkout. Activate the environment used to install CPATK. The supplied environment is called `cpatk-030`. If you chose a different name, use `conda env list` to find it. A working installation is ready for the first analysis.

```bash
conda activate cpatk-030
python -m pip check
cpatk-runtime-info
bash START_HERE.sh --output-dir runs/first
```

Open `runs/first/analysis/index.html` in your browser. On macOS, use `open runs/first/analysis/index.html`. For another run, give the script a fresh directory or use `bash START_HERE.sh` for a time-stamped directory.

## Install from a checkout on macOS or Linux

Use a terminal where `conda --version` works. If you need conda, install [Miniforge](https://github.com/conda-forge/miniforge#installation). If `conda activate` asks you to initialise your shell, run `conda init zsh` for Zsh or `conda init bash` for Bash, then open a new terminal.

If you are starting from GitHub, obtain the source first. For the release ZIP, the repository root is its `source/` directory.

```bash
git clone https://github.com/peterthorpe5/cpatk.git
cd cpatk
```

From the directory containing `environment.yml` and `pyproject.toml`, run the following once.

```bash
conda env create --file environment.yml
conda activate cpatk-030
python -m pip install -e .
python -m pip check
cpatk-runtime-info
```

The environment file specifies Python 3.12 and CPATK's core numerical, plotting and spreadsheet libraries. Conda selects builds for your platform. The editable install registers the commands from your checkout. Keep the checkout at that path. With Miniforge's `mamba`, you can use `mamba create --file environment.yml` for the creation step.

Run `bash START_HERE.sh --output-dir runs/first` to generate the four-plate example and its HTML report. When you open a new terminal, activate `cpatk-030` again. Use `conda deactivate` when finished.

## Add the tools your study needs

Run these commands from the checkout in the active environment. The example above needs only the core installation.

| Purpose | Command |
|---|---|
| Unit tests, interactive figures and Parquet input/output | `python -m pip install -e ".[test,interactive,parquet]"` |
| Native contrastive encoder with PyTorch | `python -m pip install -e ".[contrastive]"` |
| All optional analyses and test tools for the full Dundee workflows | `python -m pip install -e ".[all,test]"` |

Run `python -m pip check` after adding extras. With the test tools installed, run `python -m pytest -q`. For Dundee, install into a prefix visible to compute nodes and check `cpatk-runtime-info --check-device` in a GPU allocation. The checkout's `docs/DUNDEE.md` gives the exact Slurm submissions and result paths.

## Install a built wheel

If you received `cpatk-0.3.0-py3-none-any.whl` on its own, the wheel also carries this guide and the environment file. In the directory containing the wheel, extract the definition to a fresh directory before creating the environment. If the environment already exists, start at the activation line.

```bash
mkdir cpatk-wheel-setup
unzip -p cpatk-0.3.0-py3-none-any.whl '*/data/share/cpatk/environment.yml' > cpatk-wheel-setup/environment.yml
conda env create --file cpatk-wheel-setup/environment.yml
conda activate cpatk-030
python -m pip install ./cpatk-0.3.0-py3-none-any.whl
python -m pip check
cpatk-runtime-info
cpatk-generate-assay --design dose_series --seed 42 --output-dir runs/wheel_example/data
cpatk-run --config runs/wheel_example/data/project.json --output-dir runs/wheel_example/analysis
```

Open `runs/wheel_example/analysis/index.html`. After a standard wheel installation into the active environment, the environment file and this guide are in `$CONDA_PREFIX/share/cpatk/`.
