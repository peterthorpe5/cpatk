"""Portable runtime provenance for CPATK command-line workflows."""

from __future__ import annotations

import os
import platform
import sys
from importlib import metadata
from pathlib import Path
from typing import Optional

import pandas as pd

from cpatk import __version__


def _distribution_version(*, distribution_name: str) -> str:
    """Return an installed distribution version without importing it.

    Args:
        distribution_name: Name understood by Python package metadata.

    Returns:
        Installed version, or ``not_installed`` when unavailable.
    """
    try:
        return metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        return "not_installed"


def collect_runtime_info(
    *, working_directory: Optional[Path] = None, check_device: bool = False
) -> pd.DataFrame:
    """Collect deterministic runtime provenance for a CPATK analysis.

    Args:
        check_device: Query the optional PyTorch runtime for CUDA and the active GPU.
        working_directory: Directory to record. The current working directory is used by default.

    Returns:
        Two-column table containing portable runtime keys and values.
    """
    resolved_directory = Path(working_directory or Path.cwd()).resolve()
    records = [
        {"item": "cpatk_version", "value": __version__},
        {"item": "python_executable", "value": str(Path(sys.executable).absolute())},
        {
            "item": "python_executable_resolved",
            "value": str(Path(sys.executable).resolve()),
        },
        {"item": "python_version", "value": platform.python_version()},
        {"item": "platform", "value": platform.platform()},
        {"item": "working_directory", "value": str(resolved_directory)},
        {"item": "conda_prefix", "value": os.environ.get("CONDA_PREFIX", "")},
        {
            "item": "virtual_environment",
            "value": os.environ.get("VIRTUAL_ENV", ""),
        },
    ]
    for distribution_name in [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "matplotlib",
        "plotly",
        "torch",
        "pyarrow",
        "umap-learn",
        "phate",
        "shap",
        "openpyxl",
        "jinja2",
    ]:
        records.append(
            {
                "item": f"package_{distribution_name.replace('-', '_')}",
                "value": _distribution_version(
                    distribution_name=distribution_name,
                ),
            }
        )
    if check_device:
        try:
            import torch

            available = torch.cuda.is_available()
            device = torch.cuda.get_device_name() if available else "cpu"
        except (ImportError, OSError, RuntimeError) as error:
            available, device = False, f"unavailable: {error}"
        records.extend(
            [
                {"item": "torch_cuda_available", "value": str(available)},
                {"item": "torch_device", "value": device},
            ]
        )
    return pd.DataFrame.from_records(records, columns=["item", "value"])
