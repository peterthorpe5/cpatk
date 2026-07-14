"""Numerical diagnostics for transformed Cell Painting profile matrices."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd


def summarise_matrix_extremes(
    *,
    features: pd.DataFrame,
    stage: str,
    warning_abs_value: float = 100.0,
    warning_profile_norm_ratio: float = 100.0,
    logger: Optional[logging.Logger] = None,
) -> pd.DataFrame:
    """Summarise transformed-value tails and profile vector norms.

            The report is designed to detect technical axes caused by unstable
            reference scaling or a small number of extreme profiles. Non-finite values
            are counted and ignored for finite-value quantiles.

    Parameters
    ----------
    features : pd.DataFrame
        Names of feature columns used in the calculation.
    stage : str
        Workflow stage represented by the diagnostic record.
    warning_abs_value : float
        Absolute feature-value threshold used to issue a numerical warning.
    warning_profile_norm_ratio : float
        Profile-norm ratio threshold used to issue a numerical warning.
    logger : Optional[logging.Logger]
        Optional logger used to record progress, warnings, and diagnostic
        information.

    Returns
    -------
    pd.DataFrame
        Summary table describing transformed-value tails and profile vector norms.

    Raises
    ------
    TypeError
        If an input has an unsupported type.
    ValueError
        If an argument is invalid or the inputs do not satisfy the
        requirements of the operation.
    """
    if not isinstance(features, pd.DataFrame):
        raise TypeError("features must be a pandas DataFrame.")
    if not str(stage).strip():
        raise ValueError("stage must be a non-empty string.")
    if warning_abs_value <= 0:
        raise ValueError("warning_abs_value must be greater than zero.")
    if warning_profile_norm_ratio <= 0:
        raise ValueError("warning_profile_norm_ratio must be greater than zero.")

    numeric = features.apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=float)
    finite_mask = np.isfinite(values)
    finite_values = values[finite_mask]
    n_nonfinite = int((~finite_mask).sum())

    if finite_values.size:
        absolute = np.abs(finite_values)
        maximum = float(np.max(finite_values))
        minimum = float(np.min(finite_values))
        max_absolute = float(np.max(absolute))
        q99_absolute = float(np.quantile(absolute, 0.99))
        q999_absolute = float(np.quantile(absolute, 0.999))
    else:
        maximum = float("nan")
        minimum = float("nan")
        max_absolute = float("nan")
        q99_absolute = float("nan")
        q999_absolute = float("nan")

    safe_values = np.where(finite_mask, values, 0.0)
    profile_norms = (
        np.linalg.norm(safe_values, axis=1) if values.ndim == 2 else np.array([])
    )
    median_profile_norm = (
        float(np.median(profile_norms)) if profile_norms.size else float("nan")
    )
    max_profile_norm = (
        float(np.max(profile_norms)) if profile_norms.size else float("nan")
    )
    if np.isfinite(median_profile_norm) and median_profile_norm > 0:
        profile_norm_ratio = float(max_profile_norm / median_profile_norm)
    elif np.isfinite(max_profile_norm) and max_profile_norm == 0:
        profile_norm_ratio = 1.0
    else:
        profile_norm_ratio = float("inf")

    warnings: list[str] = []
    if n_nonfinite:
        warnings.append(f"matrix contains {n_nonfinite} non-finite values")
    if np.isfinite(max_absolute) and max_absolute > warning_abs_value:
        warnings.append(
            f"maximum absolute value {max_absolute:.6g} exceeds {warning_abs_value:.6g}"
        )
    if profile_norm_ratio > warning_profile_norm_ratio:
        warnings.append(
            "maximum-to-median profile norm ratio "
            f"{profile_norm_ratio:.6g} exceeds {warning_profile_norm_ratio:.6g}"
        )
    status = "warning" if warnings else "ok"

    if logger is not None:
        log_method = logger.warning if warnings else logger.info
        log_method(
            "Matrix diagnostics stage=%s rows=%s features=%s max_abs=%s "
            "max_profile_norm=%s median_profile_norm=%s ratio=%s status=%s",
            stage,
            numeric.shape[0],
            numeric.shape[1],
            max_absolute,
            max_profile_norm,
            median_profile_norm,
            profile_norm_ratio,
            status,
        )

    return pd.DataFrame.from_records(
        [
            {
                "stage": stage,
                "n_rows": int(numeric.shape[0]),
                "n_features": int(numeric.shape[1]),
                "n_nonfinite": n_nonfinite,
                "minimum_value": minimum,
                "maximum_value": maximum,
                "maximum_absolute_value": max_absolute,
                "q99_absolute_value": q99_absolute,
                "q999_absolute_value": q999_absolute,
                "median_profile_norm": median_profile_norm,
                "maximum_profile_norm": max_profile_norm,
                "maximum_to_median_profile_norm_ratio": profile_norm_ratio,
                "warning_abs_value": float(warning_abs_value),
                "warning_profile_norm_ratio": float(warning_profile_norm_ratio),
                "status": status,
                "message": (
                    "; ".join(warnings)
                    if warnings
                    else "No numerical extreme-value warning triggered."
                ),
            }
        ]
    )


def diagnose_pca_dominance(
    *,
    explained_variance: pd.DataFrame,
    dominance_threshold: float = 0.90,
    logger: Optional[logging.Logger] = None,
) -> pd.DataFrame:
    """Flag PCA outputs dominated by a single component.

    Parameters
    ----------
    explained_variance : pd.DataFrame
        Per-component fraction of variance explained by PCA.
    dominance_threshold : float
        Threshold controlling dominance.
    logger : Optional[logging.Logger]
        Optional logger used to record progress, warnings, and diagnostic
        information.

    Returns
    -------
    pd.DataFrame
        Diagnostic table flagging pCA outputs dominated by a single component.

    Raises
    ------
    ValueError
        If an argument is invalid or the inputs do not satisfy the
        requirements of the operation.
    """
    if not 0 < float(dominance_threshold) <= 1:
        raise ValueError("dominance_threshold must be in the interval (0, 1].")
    if explained_variance is None or explained_variance.empty:
        return pd.DataFrame.from_records(
            [
                {
                    "severity": "warning",
                    "diagnostic": "missing_pca_variance",
                    "pc1_explained_variance_ratio": float("nan"),
                    "threshold": float(dominance_threshold),
                    "message": "PCA explained-variance results were unavailable.",
                }
            ]
        )
    if "explained_variance_ratio" not in explained_variance.columns:
        raise ValueError("explained_variance must contain explained_variance_ratio.")

    pc1 = pd.to_numeric(
        explained_variance["explained_variance_ratio"], errors="coerce"
    ).iloc[0]
    dominated = bool(pd.notna(pc1) and float(pc1) >= float(dominance_threshold))
    severity = "warning" if dominated else "info"
    message = (
        f"PC1 explains {float(pc1):.2%} of variance, which exceeds the "
        f"configured dominance threshold of {float(dominance_threshold):.2%}. "
        "Check extreme-value and profile-norm diagnostics before interpreting clusters."
        if dominated
        else "PCA was not dominated by PC1 under the configured threshold."
    )
    if logger is not None:
        if dominated:
            logger.warning(message)
        else:
            logger.info(message)
    return pd.DataFrame.from_records(
        [
            {
                "severity": severity,
                "diagnostic": "pc1_dominance" if dominated else "pc1_not_dominant",
                "pc1_explained_variance_ratio": float(pc1),
                "threshold": float(dominance_threshold),
                "message": message,
            }
        ]
    )
