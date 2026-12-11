"""Synthetic latent-benchmark utilities for CPATK.

The functions in this module generate controlled Cell Painting-like profile
matrices and benchmark latent embeddings against known ground truth.  The goal
is to test when CPATK-native contrastive learning improves compound retrieval,
and when it should be treated cautiously because batch/source structure still
wins.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from cpatk.clipn_adapter import LatentAdapterConfig, calculate_latent_diagnostics
from cpatk.contrastive import (
    NativeContrastiveConfig,
    fit_native_contrastive_backend,
    make_stratified_validation_split,
)
from cpatk.io import write_excel_workbook, write_table
from cpatk.logging_utils import configure_logging
from cpatk.reporting import make_html_report
from cpatk.threading_utils import configure_threading

try:  # pragma: no cover - import failure tested indirectly by graceful handling
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import RobustScaler, StandardScaler

    SKLEARN_SYNTHETIC_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover
    PCA = None
    NearestNeighbors = None
    RobustScaler = None
    StandardScaler = None
    silhouette_score = None
    SKLEARN_SYNTHETIC_IMPORT_ERROR = exc


@dataclass
class SyntheticCellPaintingConfig:
    """Configuration for synthetic Cell Painting profile generation."""

    scenario_name: str = "batch_confounded_biology"
    n_compounds: int = 48
    n_moa_classes: int = 8
    n_batches: int = 4
    n_datasets: int = 2
    replicates_per_compound_dataset: int = 4
    n_features: int = 240
    n_informative_features: int = 80
    n_latent_biology_factors: int = 6
    n_latent_batch_factors: int = 4
    biology_strength: float = 2.0
    moa_strength: float = 0.8
    batch_strength: float = 1.5
    dataset_strength: float = 1.2
    replicate_noise: float = 0.8
    feature_noise: float = 0.25
    nonlinear_fraction: float = 0.10
    missing_fraction: float = 0.01
    label_noise_fraction: float = 0.0
    high_missing_row_fraction: float = 0.0
    high_missing_row_feature_fraction: float = 0.75
    missing_compartment_fraction: float = 0.0
    segmentation_outlier_fraction: float = 0.0
    segmentation_outlier_scale: float = 6.0
    compound_plate_confounding: float = 0.0
    random_state: int = 42
    metadata_prefix: str = "Metadata"


@dataclass
class LatentBenchmarkConfig:
    """Configuration for synthetic latent benchmark execution."""

    output_dir: Path
    scenarios: list[str] = field(
        default_factory=lambda: [
            "clean_biology",
            "batch_confounded_biology",
            "weak_biology",
            "no_biology_negative_control",
        ]
    )
    n_compounds: int = 36
    n_moa_classes: int = 6
    n_batches: int = 4
    n_datasets: int = 2
    replicates_per_compound_dataset: int = 3
    n_features: int = 160
    n_informative_features: int = 60
    latent_dim: int = 12
    epochs: int = 60
    batch_size: int = 128
    steps_per_epoch: Optional[int] = 4
    validation_fraction: float = 0.15
    learning_rate: float = 1e-3
    temperature: float = 0.10
    hidden_dims: list[int] = field(default_factory=lambda: [256, 128])
    dropout: float = 0.10
    cross_domain_positive_fraction: float = 1.0
    feature_dropout_fraction: float = 0.0
    gaussian_noise_std: float = 0.0
    random_state: int = 42
    seed_values: list[int] = field(default_factory=list)
    benchmark_mode: str = "standard"
    n_neighbours: int = 5
    threads: int = 1
    run_native_contrastive: bool = True
    run_pca: bool = True


SCENARIO_PRESETS: dict[str, dict[str, float]] = {
    "clean_biology": {
        "biology_strength": 2.5,
        "moa_strength": 1.0,
        "batch_strength": 0.5,
        "dataset_strength": 0.4,
        "replicate_noise": 0.65,
        "feature_noise": 0.20,
    },
    "batch_confounded_biology": {
        "biology_strength": 1.9,
        "moa_strength": 0.8,
        "batch_strength": 2.2,
        "dataset_strength": 1.5,
        "replicate_noise": 0.85,
        "feature_noise": 0.25,
    },
    "weak_biology": {
        "biology_strength": 0.75,
        "moa_strength": 0.35,
        "batch_strength": 1.2,
        "dataset_strength": 0.9,
        "replicate_noise": 1.05,
        "feature_noise": 0.35,
    },
    "no_biology_negative_control": {
        "biology_strength": 0.0,
        "moa_strength": 0.0,
        "batch_strength": 1.3,
        "dataset_strength": 1.0,
        "replicate_noise": 1.0,
        "feature_noise": 0.30,
    },
    "medium_biology": {
        "biology_strength": 1.4,
        "moa_strength": 0.6,
        "batch_strength": 1.0,
        "dataset_strength": 0.8,
        "replicate_noise": 0.90,
        "feature_noise": 0.28,
    },
    "strong_batch_confounding": {
        "biology_strength": 1.7,
        "moa_strength": 0.7,
        "batch_strength": 3.0,
        "dataset_strength": 2.0,
        "replicate_noise": 0.90,
        "feature_noise": 0.30,
    },
    "label_noise_10pct": {
        "biology_strength": 1.8,
        "moa_strength": 0.7,
        "batch_strength": 1.4,
        "dataset_strength": 1.0,
        "replicate_noise": 0.90,
        "feature_noise": 0.30,
        "label_noise_fraction": 0.10,
    },
    "label_noise_25pct": {
        "biology_strength": 1.8,
        "moa_strength": 0.7,
        "batch_strength": 1.4,
        "dataset_strength": 1.0,
        "replicate_noise": 0.95,
        "feature_noise": 0.32,
        "label_noise_fraction": 0.25,
    },
    "high_missingness": {
        "biology_strength": 1.7,
        "moa_strength": 0.7,
        "batch_strength": 1.3,
        "dataset_strength": 0.9,
        "replicate_noise": 0.95,
        "feature_noise": 0.32,
        "missing_fraction": 0.08,
        "high_missing_row_fraction": 0.08,
        "high_missing_row_feature_fraction": 0.70,
    },
    "missing_compartment": {
        "biology_strength": 1.7,
        "moa_strength": 0.7,
        "batch_strength": 1.3,
        "dataset_strength": 0.9,
        "replicate_noise": 0.95,
        "feature_noise": 0.32,
        "missing_compartment_fraction": 0.25,
    },
    "segmentation_outliers": {
        "biology_strength": 1.7,
        "moa_strength": 0.7,
        "batch_strength": 1.3,
        "dataset_strength": 0.9,
        "replicate_noise": 0.95,
        "feature_noise": 0.32,
        "segmentation_outlier_fraction": 0.06,
        "segmentation_outlier_scale": 8.0,
    },
    "compound_plate_confounding": {
        "biology_strength": 1.6,
        "moa_strength": 0.7,
        "batch_strength": 2.5,
        "dataset_strength": 1.2,
        "replicate_noise": 0.95,
        "feature_noise": 0.32,
        "compound_plate_confounding": 0.85,
    },
    "no_biology_high_batch_negative_control": {
        "biology_strength": 0.0,
        "moa_strength": 0.0,
        "batch_strength": 2.5,
        "dataset_strength": 2.0,
        "replicate_noise": 1.0,
        "feature_noise": 0.30,
        "compound_plate_confounding": 0.85,
    },
}

QUICK_SYNTHETIC_SCENARIOS = [
    "clean_biology",
    "batch_confounded_biology",
    "weak_biology",
    "no_biology_negative_control",
]

COMPREHENSIVE_SYNTHETIC_SCENARIOS = [
    "clean_biology",
    "medium_biology",
    "weak_biology",
    "batch_confounded_biology",
    "strong_batch_confounding",
    "label_noise_10pct",
    "label_noise_25pct",
    "high_missingness",
    "missing_compartment",
    "segmentation_outliers",
    "compound_plate_confounding",
    "no_biology_negative_control",
    "no_biology_high_batch_negative_control",
]


def require_sklearn_for_synthetic(*, purpose: str) -> None:
    """Raise a clear error if the scikit-learn stack is unavailable.

    Args:
        purpose: Human-readable description used to provide a clear dependency or validation error.

    Returns:
        None.

    Raises:
        ImportError: If a required optional dependency is unavailable.
    """
    if SKLEARN_SYNTHETIC_IMPORT_ERROR is not None:
        raise ImportError(
            "The SciPy/scikit-learn stack could not be imported for "
            f"{purpose}. Install scikit-learn in the CPATK environment."
        ) from SKLEARN_SYNTHETIC_IMPORT_ERROR


def config_for_scenario(
    *,
    scenario_name: str,
    base_config: SyntheticCellPaintingConfig,
) -> SyntheticCellPaintingConfig:
    """Return a synthetic-generation config with scenario-specific settings.

    Args:
        scenario_name: Name of the synthetic benchmark scenario.
        base_config: Base synthetic-scenario configuration to copy and modify.

    Returns:
        Object of type ``SyntheticCellPaintingConfig`` representing the output of
        ``SyntheticCellPaintingConfig``.

    Raises:
        ValueError: If an argument is invalid or the inputs do not satisfy the requirements of the
            operation.
    """
    if scenario_name not in SCENARIO_PRESETS:
        known = ", ".join(sorted(SCENARIO_PRESETS))
        raise ValueError(f"Unknown synthetic scenario '{scenario_name}'. Known scenarios: {known}")
    values = asdict(base_config)
    values.update(SCENARIO_PRESETS[scenario_name])
    values["scenario_name"] = scenario_name
    return SyntheticCellPaintingConfig(**values)


def generate_synthetic_cell_painting_profiles(
    *,
    config: SyntheticCellPaintingConfig,
    logger: Optional[logging.Logger] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate a controlled Cell Painting-like profile table.

    Args:
        config: Synthetic benchmark configuration defining scenario design, signal strength,
            confounding, missingness, model settings, seeds, and output options.
        logger: Optional logger used to record progress, warnings, and diagnostic information.

    Returns:
        Profile table, ground-truth table and scenario-parameter table.
    """
    rng = np.random.default_rng(seed=int(config.random_state))
    _validate_synthetic_config(config=config)
    feature_names = [f"Cells_Texture_Synthetic_{idx + 1:04d}" for idx in range(config.n_features)]
    noise_features = feature_names[int(config.n_informative_features) :]

    compound_ids = [f"CPD_{idx + 1:04d}" for idx in range(config.n_compounds)]
    moa_labels = [
        f"MOA_{(idx % config.n_moa_classes) + 1:02d}" for idx in range(config.n_compounds)
    ]
    datasets = [f"dataset_{idx + 1}" for idx in range(config.n_datasets)]
    batches = [f"plate_{idx + 1:02d}" for idx in range(config.n_batches)]

    biology_factors = rng.normal(
        loc=0.0,
        scale=1.0,
        size=(config.n_compounds, config.n_latent_biology_factors),
    )
    moa_factors = rng.normal(
        loc=0.0,
        scale=1.0,
        size=(config.n_moa_classes, config.n_latent_biology_factors),
    )
    for compound_index, moa_label in enumerate(moa_labels):
        moa_index = int(moa_label.split("_")[1]) - 1
        biology_factors[compound_index, :] = (
            config.biology_strength * biology_factors[compound_index, :]
            + config.moa_strength * moa_factors[moa_index, :]
        )

    biology_loadings = rng.normal(
        loc=0.0,
        scale=1.0 / math.sqrt(config.n_latent_biology_factors),
        size=(config.n_latent_biology_factors, config.n_informative_features),
    )
    batch_loadings = rng.normal(
        loc=0.0,
        scale=1.0 / math.sqrt(config.n_latent_batch_factors),
        size=(config.n_latent_batch_factors, config.n_features),
    )
    batch_factors = rng.normal(
        loc=0.0,
        scale=float(config.batch_strength),
        size=(config.n_batches, config.n_latent_batch_factors),
    )
    dataset_offsets = rng.normal(
        loc=0.0,
        scale=float(config.dataset_strength),
        size=(config.n_datasets, config.n_features),
    )

    rows = []
    ground_truth_rows = []
    image_number = 1
    for compound_index, compound_id in enumerate(compound_ids):
        moa_label = moa_labels[compound_index]
        for dataset_index, dataset_name in enumerate(datasets):
            for replicate in range(int(config.replicates_per_compound_dataset)):
                if rng.random() < float(config.compound_plate_confounding):
                    batch_index = int(compound_index % config.n_batches)
                else:
                    batch_index = int(
                        (compound_index + replicate + dataset_index) % config.n_batches
                    )
                batch_name = batches[batch_index]
                values = np.zeros(config.n_features, dtype=float)
                values[: config.n_informative_features] += (
                    biology_factors[compound_index, :] @ biology_loadings
                )
                values += dataset_offsets[dataset_index, :]
                values += batch_factors[batch_index, :] @ batch_loadings
                values += rng.normal(
                    loc=0.0, scale=float(config.replicate_noise), size=config.n_features
                )
                values += rng.normal(
                    loc=0.0, scale=float(config.feature_noise), size=config.n_features
                )
                if config.nonlinear_fraction > 0:
                    n_nonlinear = int(
                        round(config.n_informative_features * config.nonlinear_fraction)
                    )
                    if n_nonlinear > 0:
                        nonlinear_indices = np.arange(n_nonlinear)
                        values[nonlinear_indices] = np.tanh(values[nonlinear_indices]) * 2.0
                if config.missing_fraction > 0:
                    missing_mask = rng.random(config.n_features) < float(config.missing_fraction)
                    values[missing_mask] = np.nan
                well = _index_to_well(index=image_number)
                row = {
                    "Dataset": dataset_name,
                    "Sample": image_number - 1,
                    "ImageNumber": image_number,
                    "Metadata_Profile_Source": dataset_name,
                    "Metadata_Plate": batch_name,
                    "Metadata_Well": well,
                    "Metadata_Compound": compound_id,
                    "cpd_id": compound_id,
                    "cpd_type": moa_label,
                    "synthetic_scenario": config.scenario_name,
                    "synthetic_batch": batch_name,
                    "synthetic_replicate": replicate + 1,
                }
                row.update({feature: value for feature, value in zip(feature_names, values)})
                rows.append(row)
                ground_truth_rows.append(
                    {
                        "Dataset": dataset_name,
                        "Sample": image_number - 1,
                        "ImageNumber": image_number,
                        "cpd_id": compound_id,
                        "cpd_type": moa_label,
                        "synthetic_batch": batch_name,
                        "synthetic_scenario": config.scenario_name,
                        "n_informative_features": int(config.n_informative_features),
                        "n_noise_features": int(len(noise_features)),
                    }
                )
                image_number += 1
    profiles = pd.DataFrame.from_records(rows)
    profiles = apply_synthetic_profile_perturbations(
        profiles=profiles,
        feature_names=feature_names,
        config=config,
        rng=rng,
    )
    truth = pd.DataFrame.from_records(ground_truth_rows)
    scenario_table = pd.DataFrame(
        [{"item": key, "value": value} for key, value in asdict(config).items()]
    )
    scenario_table = pd.concat(
        [
            scenario_table,
            pd.DataFrame(
                [
                    {
                        "item": "n_profiles",
                        "value": int(profiles.shape[0]),
                    },
                    {
                        "item": "n_metadata_columns",
                        "value": int(profiles.shape[1] - len(feature_names)),
                    },
                    {
                        "item": "n_feature_columns",
                        "value": int(len(feature_names)),
                    },
                ]
            ),
        ],
        ignore_index=True,
        sort=False,
    )
    if logger is not None:
        logger.info(
            "Generated synthetic scenario %s with %d rows and %d features.",
            config.scenario_name,
            profiles.shape[0],
            len(feature_names),
        )
    return profiles, truth, scenario_table


def apply_synthetic_profile_perturbations(
    *,
    profiles: pd.DataFrame,
    feature_names: Sequence[str],
    config: SyntheticCellPaintingConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Apply controlled imperfections to synthetic profile data.

    The perturbations deliberately mimic real Cell Painting problems: noisy supervision labels,
    high-missingness images, missing feature blocks that act like missing compartments, and
    segmentation/debris-like outlier profiles. Ground-truth retrieval metrics still use ``cpd_id``
    while the native contrastive trainer uses ``training_cpd_id``.

    Args:
        profiles: Profile table containing metadata and numeric assay features.
        feature_names: Ordered names corresponding to the feature matrix columns.
        config: Synthetic benchmark configuration defining scenario design, signal strength,
            confounding, missingness, model settings, seeds, and output options.
        rng: NumPy random-number generator used for reproducible sampling.

    Returns:
        Table produced after applying controlled imperfections to synthetic profile data.
    """
    output = profiles.copy()
    n_rows = int(output.shape[0])
    feature_names = [str(feature) for feature in feature_names]
    output["training_cpd_id"] = output["cpd_id"].astype(str).to_numpy()
    output["synthetic_label_noised"] = False
    output["synthetic_high_missing_row"] = False
    output["synthetic_missing_compartment"] = False
    output["synthetic_segmentation_outlier"] = False

    if float(config.label_noise_fraction) > 0 and n_rows > 0:
        labels = output["training_cpd_id"].astype(str).to_numpy()
        unique_labels = np.unique(labels)
        n_noisy = int(round(n_rows * float(config.label_noise_fraction)))
        n_noisy = min(max(0, n_noisy), n_rows)
        if n_noisy > 0 and unique_labels.shape[0] > 1:
            noisy_rows = rng.choice(np.arange(n_rows), size=n_noisy, replace=False)
            for row_index in noisy_rows:
                current = labels[row_index]
                alternatives = unique_labels[unique_labels != current]
                labels[row_index] = str(rng.choice(alternatives))
            output["training_cpd_id"] = labels
            output.loc[noisy_rows, "synthetic_label_noised"] = True

    if float(config.high_missing_row_fraction) > 0 and n_rows > 0:
        n_bad_rows = int(round(n_rows * float(config.high_missing_row_fraction)))
        n_bad_rows = min(max(0, n_bad_rows), n_rows)
        n_bad_features = int(
            round(len(feature_names) * float(config.high_missing_row_feature_fraction))
        )
        n_bad_features = min(max(1, n_bad_features), len(feature_names))
        if n_bad_rows > 0:
            bad_rows = rng.choice(np.arange(n_rows), size=n_bad_rows, replace=False)
            for row_index in bad_rows:
                bad_features = rng.choice(feature_names, size=n_bad_features, replace=False)
                output.loc[output.index[row_index], bad_features] = np.nan
            output.loc[bad_rows, "synthetic_high_missing_row"] = True

    if float(config.missing_compartment_fraction) > 0 and n_rows > 0:
        n_groups = 4
        group_size = int(math.ceil(len(feature_names) / n_groups))
        n_missing_groups = min(
            n_groups,
            max(1, int(round(n_groups * float(config.missing_compartment_fraction)))),
        )
        for dataset_name in output["Dataset"].dropna().astype(str).unique():
            dataset_mask = output["Dataset"].astype(str).eq(dataset_name)
            group_indices = rng.choice(np.arange(n_groups), size=n_missing_groups, replace=False)
            for group_index in group_indices:
                start = int(group_index * group_size)
                stop = min(len(feature_names), int((group_index + 1) * group_size))
                if start < stop:
                    output.loc[dataset_mask, feature_names[start:stop]] = np.nan
                    output.loc[dataset_mask, "synthetic_missing_compartment"] = True

    if float(config.segmentation_outlier_fraction) > 0 and n_rows > 0:
        n_outliers = int(round(n_rows * float(config.segmentation_outlier_fraction)))
        n_outliers = min(max(0, n_outliers), n_rows)
        if n_outliers > 0:
            outlier_rows = rng.choice(np.arange(n_rows), size=n_outliers, replace=False)
            noise = rng.normal(
                loc=0.0,
                scale=float(config.segmentation_outlier_scale),
                size=(n_outliers, len(feature_names)),
            )
            output.loc[output.index[outlier_rows], feature_names] = (
                output.loc[output.index[outlier_rows], feature_names].to_numpy(dtype=float) + noise
            )
            output.loc[outlier_rows, "synthetic_segmentation_outlier"] = True

    return output


def _validate_synthetic_config(*, config: SyntheticCellPaintingConfig) -> None:
    """Validate synthetic generation settings.

    Args:
        config: Synthetic benchmark configuration defining scenario design, signal strength,
            confounding, missingness, model settings, seeds, and output options.

    Returns:
        None.

    Raises:
        ValueError: If an argument is invalid or the inputs do not satisfy the requirements of the
            operation.
    """
    if config.n_compounds < 2:
        raise ValueError("Synthetic benchmark requires at least two compounds.")
    if config.n_moa_classes < 1:
        raise ValueError("Synthetic benchmark requires at least one MOA class.")
    if config.n_features < 4:
        raise ValueError("Synthetic benchmark requires at least four features.")
    if config.n_informative_features < 1 or config.n_informative_features > config.n_features:
        raise ValueError("n_informative_features must be between 1 and n_features.")
    if config.n_datasets < 1:
        raise ValueError("Synthetic benchmark requires at least one dataset.")
    if config.replicates_per_compound_dataset < 2:
        raise ValueError("At least two replicates per compound/dataset are required.")


def _index_to_well(*, index: int) -> str:
    """Convert a one-based profile index into a 384-well style well code.

    Args:
        index: Index value or index object used to align records.

    Returns:
        Canonical 384-well identifier such as ``A01`` corresponding to the one-based profile index.
    """
    rows = "ABCDEFGHIJKLMNOP"
    zero_index = int(index - 1)
    row = rows[zero_index % len(rows)]
    column = (zero_index // len(rows)) % 24 + 1
    return f"{row}{column:02d}"


def split_profiles_by_dataset(
    *,
    profiles: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Split a synthetic profile table into CPATK latent input datasets.

    Args:
        profiles: Profile table containing metadata and numeric assay features.

    Returns:
        Tuple containing, in order, the dataset-to-table mapping, and the dataset manifest.

    Raises:
        ValueError: If an argument is invalid or the inputs do not satisfy the requirements of the
            operation.
    """
    if "Dataset" not in profiles.columns:
        raise ValueError("Synthetic profiles must contain a Dataset column.")
    datasets = {
        str(dataset): block.reset_index(drop=True).copy()
        for dataset, block in profiles.groupby("Dataset", sort=False)
    }
    manifest = pd.DataFrame(
        [
            {"dataset": str(dataset), "n_rows": int(block.shape[0])}
            for dataset, block in datasets.items()
        ]
    )
    return datasets, manifest


def infer_synthetic_feature_columns(*, profiles: pd.DataFrame) -> list[str]:
    """Return numeric synthetic feature columns from a profile table.

    Args:
        profiles: Profile table containing metadata and numeric assay features.

    Returns:
        List containing the generated values in deterministic order.
    """
    return [
        str(column)
        for column in profiles.select_dtypes(include=[np.number]).columns
        if str(column).startswith("Cells_Texture_Synthetic_")
    ]


def fit_benchmark_features(
    *, frame: pd.DataFrame, train_mask: Optional[np.ndarray], robust: bool
) -> pd.DataFrame:
    """Fit imputation and feature scaling on the training rows and transform all rows.

    Args:
        frame: Ordered feature matrix with optional missing or infinite measurements.
        train_mask: Boolean training membership in row order. None designates all rows.
        robust: Use median and interquartile range scaling instead of mean and SD.

    Returns:
        Finite matrix preserving input row and column order. A dimension unobserved
        during training is zero in every row.

    Raises:
        ValueError: The mask is empty, non-Boolean or misaligned.
    """
    mask = np.ones(len(frame), dtype=bool) if train_mask is None else np.asarray(train_mask)
    if mask.dtype != bool or mask.shape != (len(frame),) or not mask.any():
        raise ValueError("Provide a Boolean train_mask aligned to all rows with training members.")
    numeric = frame.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    medians = numeric.loc[mask].median()
    imputed = numeric.fillna(medians.fillna(0)).copy()
    imputed.loc[:, medians.isna()] = 0.0
    scaler = RobustScaler() if robust else StandardScaler()
    scaler.fit(imputed.loc[mask])
    return pd.DataFrame(scaler.transform(imputed), index=frame.index, columns=frame.columns)


def make_cleaned_feature_blocks(
    *,
    datasets: dict[str, pd.DataFrame],
    feature_columns: Sequence[str],
    train_mask: Optional[np.ndarray] = None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Robust-scale synthetic features and return blocks for native contrastive.

    Args:
        datasets: Collection of dataset tables or dataset descriptors to process.
        train_mask: Training membership in concatenated dataset order, or all rows if omitted.
        feature_columns: Names of the numeric feature columns to include in the calculation.

    Returns:
        Tuple containing, in order, the cleaned data frame, the metadata table, and the summary
        table.
    """
    require_sklearn_for_synthetic(purpose="synthetic latent preprocessing")
    combined = []
    for dataset_name, table in datasets.items():
        block = table.loc[:, feature_columns].apply(pd.to_numeric, errors="coerce").copy()
        block.insert(0, "Dataset", str(dataset_name))
        block.insert(1, "Sample", np.arange(block.shape[0], dtype=int))
        combined.append(block)
    merged = pd.concat(combined, ignore_index=True, sort=False)
    merged.loc[:, feature_columns] = merged[feature_columns].replace([np.inf, -np.inf], np.nan)
    missing_before = int(merged[feature_columns].isna().sum().sum())
    merged[feature_columns] = fit_benchmark_features(
        frame=merged[list(feature_columns)], train_mask=train_mask, robust=True
    )
    cleaned = {}
    for dataset_name in datasets:
        block = merged.loc[
            merged["Dataset"].eq(str(dataset_name)), ["Sample", *feature_columns]
        ].copy()
        cleaned[str(dataset_name)] = block.set_index("Sample")
    summary = pd.DataFrame.from_records(
        [
            {"item": "n_features", "value": int(len(feature_columns))},
            {"item": "missing_values_before_imputation", "value": missing_before},
            {
                "item": "imputation_method",
                "value": "training_median" if train_mask is not None else "global_median",
            },
            {"item": "scaling_method", "value": "robust"},
        ]
    )
    metadata = _metadata_for_native_backend(datasets=datasets)
    return cleaned, metadata, summary


def _metadata_for_native_backend(*, datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Create row-aligned metadata for native contrastive benchmarking.

    Args:
        datasets: Collection of dataset tables or dataset descriptors to process.

    Returns:
        Data frame containing row-aligned metadata for native contrastive benchmarking.
    """
    metadata_columns = [
        "cpd_id",
        "training_cpd_id",
        "cpd_type",
        "Metadata_Compound",
        "Metadata_Plate",
        "Metadata_Well",
        "Metadata_Profile_Source",
        "synthetic_batch",
        "synthetic_scenario",
        "synthetic_label_noised",
        "synthetic_high_missing_row",
        "synthetic_missing_compartment",
        "synthetic_segmentation_outlier",
    ]
    records = []
    for dataset_name, table in datasets.items():
        meta = pd.DataFrame(
            {
                "Dataset": str(dataset_name),
                "Sample": np.arange(table.shape[0], dtype=int),
            }
        )
        for column in metadata_columns:
            if column in table.columns:
                meta[column] = table[column].to_numpy()
        records.append(meta)
    return pd.concat(records, ignore_index=True, sort=False)


def calculate_embedding_retrieval_metrics(
    *,
    embedding: pd.DataFrame,
    id_column: str = "cpd_id",
    label_column: str = "cpd_type",
    dataset_column: str = "Dataset",
    batch_column: str = "synthetic_batch",
    n_neighbours: int = 5,
    metric: str = "cosine",
    threads: int = 1,
    method_name: str = "embedding",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate retrieval and leakage metrics for an embedding table.

    Args:
        embedding: Two-dimensional embedding coordinates aligned to input rows.
        id_column: Column containing stable profile, compound, or sample identifiers.
        label_column: Column containing the class or biological labels used by the analysis.
        dataset_column: Name of the column containing dataset.
        batch_column: Metadata column identifying batches or technical domains.
        n_neighbours: Number of nearest neighbours to calculate or retain.
        metric: Distance or similarity metric used by the calculation.
        threads: Number of CPU threads made available to supported numerical operations.
        method_name: Human-readable name of the method represented in the audit output.

    Returns:
        Tuple containing, in order, the data frame built from the record table, and the
        nearest-neighbour table.
    """
    require_sklearn_for_synthetic(purpose="synthetic embedding retrieval metrics")
    latent_columns = _numeric_embedding_columns(embedding=embedding)
    if len(latent_columns) < 1 or embedding.shape[0] < 3:
        status = pd.DataFrame.from_records(
            [
                {
                    "method": method_name,
                    "metric": "status",
                    "value": np.nan,
                    "message": "Insufficient embedding data.",
                }
            ]
        )
        return status, pd.DataFrame()
    X = embedding.loc[:, latent_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    n_query_neighbours = min(int(max(1, n_neighbours)) + 1, int(X.shape[0]))
    nn_model = NearestNeighbors(
        n_neighbors=n_query_neighbours,
        metric=metric,
        n_jobs=max(1, int(threads)),
    )
    nn_model.fit(X)
    distances, indices = nn_model.kneighbors(X, return_distance=True)
    rows = []
    for query_index in range(X.shape[0]):
        rank = 0
        for neighbour_index, distance in zip(indices[query_index], distances[query_index]):
            if int(neighbour_index) == int(query_index):
                continue
            rank += 1
            row = {
                "method": method_name,
                "query_index": int(query_index),
                "neighbour_index": int(neighbour_index),
                "rank": int(rank),
                "distance": float(distance),
            }
            for column in [id_column, label_column, dataset_column, batch_column]:
                if column in embedding.columns:
                    row[f"Query_{column}"] = embedding.iloc[query_index].get(column)
                    row[f"Neighbour_{column}"] = embedding.iloc[neighbour_index].get(column)
                    row[f"same_{column}"] = bool(
                        str(row[f"Query_{column}"]) == str(row[f"Neighbour_{column}"])
                    )
            rows.append(row)
            if rank >= int(n_neighbours):
                break
    neighbours = pd.DataFrame.from_records(rows)
    first_neighbour = neighbours.loc[neighbours["rank"].eq(1)].copy()
    records = []
    for column, metric_name in [
        (id_column, "top1_same_compound_rate"),
        (label_column, "top1_same_moa_rate"),
        (dataset_column, "top1_same_dataset_rate"),
        (batch_column, "top1_same_batch_rate"),
    ]:
        flag = f"same_{column}"
        if flag in first_neighbour.columns:
            records.append(
                {
                    "method": method_name,
                    "metric": metric_name,
                    "value": float(first_neighbour[flag].mean()),
                }
            )
    for column, metric_name in [
        (id_column, "mean_topk_same_compound_rate"),
        (label_column, "mean_topk_same_moa_rate"),
        (dataset_column, "mean_topk_same_dataset_rate"),
        (batch_column, "mean_topk_same_batch_rate"),
    ]:
        flag = f"same_{column}"
        if flag in neighbours.columns:
            records.append(
                {
                    "method": method_name,
                    "metric": metric_name,
                    "value": float(neighbours[flag].mean()),
                }
            )
    for column in [id_column, label_column, dataset_column, batch_column]:
        if column in embedding.columns and embedding[column].nunique(dropna=True) >= 2:
            values = embedding[column].fillna("missing").astype(str)
            if values.value_counts().min() >= 2:
                try:
                    score = silhouette_score(X, values, metric=metric)
                    records.append(
                        {
                            "method": method_name,
                            "metric": f"silhouette_{column}",
                            "value": float(score),
                        }
                    )
                except Exception:
                    continue
    records.append(
        {
            "method": method_name,
            "metric": "n_embedding_rows",
            "value": float(embedding.shape[0]),
        }
    )
    records.append(
        {
            "method": method_name,
            "metric": "n_embedding_dimensions",
            "value": float(len(latent_columns)),
        }
    )
    return pd.DataFrame.from_records(records), neighbours


def calculate_validation_to_train_retrieval_metrics(
    *,
    embedding: pd.DataFrame,
    id_column: str = "cpd_id",
    label_column: str = "cpd_type",
    dataset_column: str = "Dataset",
    batch_column: str = "synthetic_batch",
    split_column: str = "cpd_id",
    validation_fraction: float = 0.15,
    random_state: int = 42,
    n_neighbours: int = 5,
    metric: str = "cosine",
    threads: int = 1,
    method_name: str = "embedding",
    training_membership: Optional[np.ndarray] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Calculate validation-to-train retrieval metrics for an embedding.

    This deliberately avoids ordinary all-row nearest-neighbour metrics, where training rows can be
    nearest to other training rows. For supervised latent methods, all-row metrics can look good
    even when the model has overfit label structure. The validation-to-train view asks whether
    held-out profiles find matching training profiles in the learned space.

    Args:
        embedding: Two-dimensional embedding coordinates aligned to input rows.
        id_column: Column containing stable profile, compound, or sample identifiers.
        label_column: Column containing the class or biological labels used by the analysis.
        dataset_column: Name of the column containing dataset.
        batch_column: Metadata column identifying batches or technical domains.
        split_column: Name of the column containing split.
        validation_fraction: Fraction of eligible rows assigned to validation.
        random_state: Random seed used to make sampling and model fitting reproducible.
        n_neighbours: Number of nearest neighbours to calculate or retain.
        metric: Distance or similarity metric used by the calculation.
        threads: Number of CPU threads made available to supported numerical operations.
        training_membership: Prespecified Boolean partition shared across benchmark methods.
        method_name: Human-readable name of the method represented in the audit output.

    Returns:
        Tuple containing, in order, the data frame built from the record table, the
        nearest-neighbour table, and the split-audit table.
    """
    require_sklearn_for_synthetic(purpose="validation-to-train retrieval metrics")
    latent_columns = _numeric_embedding_columns(embedding=embedding)
    if len(latent_columns) < 1 or split_column not in embedding.columns:
        status = pd.DataFrame.from_records(
            [
                {
                    "method": method_name,
                    "metric": "validation_to_train_status",
                    "value": np.nan,
                    "message": "Insufficient embedding columns or missing split column.",
                }
            ]
        )
        return status, pd.DataFrame(), pd.DataFrame()

    if training_membership is None:
        train_mask, validation_mask, split_report = make_label_stratified_row_split(
            labels=embedding[split_column].fillna("missing").astype(str).to_numpy(),
            validation_fraction=float(validation_fraction),
            random_state=int(random_state),
        )
    else:
        train_mask = np.asarray(training_membership)
        if train_mask.dtype != bool or train_mask.shape != (len(embedding),):
            raise ValueError("training_membership must be a row-aligned Boolean mask.")
        validation_mask = ~train_mask
        split_report = pd.DataFrame(
            {
                "n_train": [int(train_mask.sum())],
                "n_validation": [int(validation_mask.sum())],
                "split_source": ["shared_prefit_partition"],
            }
        )
    if int(train_mask.sum()) < 2 or int(validation_mask.sum()) < 1:
        status = pd.DataFrame.from_records(
            [
                {
                    "method": method_name,
                    "metric": "validation_to_train_status",
                    "value": np.nan,
                    "message": "Insufficient train/validation rows for retrieval.",
                }
            ]
        )
        return status, pd.DataFrame(), split_report

    X = embedding.loc[:, latent_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    train_indices = np.where(train_mask)[0]
    validation_indices = np.where(validation_mask)[0]
    n_query_neighbours = min(int(max(1, n_neighbours)), int(train_indices.shape[0]))
    nn_model = NearestNeighbors(
        n_neighbors=n_query_neighbours,
        metric=metric,
        n_jobs=max(1, int(threads)),
    )
    nn_model.fit(X.iloc[train_indices, :])
    distances, local_indices = nn_model.kneighbors(
        X.iloc[validation_indices, :],
        return_distance=True,
    )
    rows = []
    for query_position, query_index in enumerate(validation_indices):
        for rank_index, (local_index, distance) in enumerate(
            zip(local_indices[query_position], distances[query_position]),
            start=1,
        ):
            neighbour_index = int(train_indices[int(local_index)])
            row = {
                "method": method_name,
                "query_index": int(query_index),
                "neighbour_index": neighbour_index,
                "query_split": "validation",
                "neighbour_split": "train",
                "rank": int(rank_index),
                "distance": float(distance),
            }
            for column in [id_column, label_column, dataset_column, batch_column]:
                if column in embedding.columns:
                    row[f"Query_{column}"] = embedding.iloc[query_index].get(column)
                    row[f"Neighbour_{column}"] = embedding.iloc[neighbour_index].get(column)
                    row[f"same_{column}"] = bool(
                        str(row[f"Query_{column}"]) == str(row[f"Neighbour_{column}"])
                    )
            rows.append(row)
    neighbours = pd.DataFrame.from_records(rows)
    first_neighbour = neighbours.loc[neighbours["rank"].eq(1)].copy()
    records = []
    for column, metric_name in [
        (id_column, "validation_to_train_top1_same_compound_rate"),
        (label_column, "validation_to_train_top1_same_moa_rate"),
        (dataset_column, "validation_to_train_top1_same_dataset_rate"),
        (batch_column, "validation_to_train_top1_same_batch_rate"),
    ]:
        flag = f"same_{column}"
        if flag in first_neighbour.columns:
            records.append(
                {
                    "method": method_name,
                    "metric": metric_name,
                    "value": float(first_neighbour[flag].mean()),
                }
            )
    for column, metric_name in [
        (id_column, "validation_to_train_mean_topk_same_compound_rate"),
        (label_column, "validation_to_train_mean_topk_same_moa_rate"),
        (dataset_column, "validation_to_train_mean_topk_same_dataset_rate"),
        (batch_column, "validation_to_train_mean_topk_same_batch_rate"),
    ]:
        flag = f"same_{column}"
        if flag in neighbours.columns:
            records.append(
                {
                    "method": method_name,
                    "metric": metric_name,
                    "value": float(neighbours[flag].mean()),
                }
            )
    records.extend(
        [
            {
                "method": method_name,
                "metric": "validation_to_train_n_train_rows",
                "value": float(train_mask.sum()),
            },
            {
                "method": method_name,
                "metric": "validation_to_train_n_validation_rows",
                "value": float(validation_mask.sum()),
            },
        ]
    )
    return pd.DataFrame.from_records(records), neighbours, split_report


def make_label_stratified_row_split(
    *,
    labels: np.ndarray,
    validation_fraction: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Create a deterministic label-stratified row split for benchmark metrics.

    Args:
        labels: One-dimensional labels aligned to the input rows.
        validation_fraction: Fraction of eligible rows assigned to validation.
        random_state: Random seed used to make sampling and model fitting reproducible.

    Returns:
        Tuple containing, in order, the training-row mask, the validation-row mask, and the data
        frame built from the record table.
    """
    rng = np.random.default_rng(seed=int(random_state))
    labels = np.asarray(labels, dtype=str)
    train_mask = np.ones(labels.shape[0], dtype=bool)
    validation_mask = np.zeros(labels.shape[0], dtype=bool)
    records = []
    if validation_fraction <= 0:
        records.append(
            {
                "split_status": "validation_disabled",
                "n_train": int(train_mask.sum()),
                "n_validation": 0,
            }
        )
        return train_mask, validation_mask, pd.DataFrame.from_records(records)
    for label in np.unique(labels):
        indices = np.where(labels == label)[0]
        n_label = int(indices.shape[0])
        if n_label < 4:
            records.append(
                {
                    "label": str(label),
                    "n_profiles": n_label,
                    "n_train": n_label,
                    "n_validation": 0,
                    "reason": "kept_in_train_too_few_profiles_for_validation_pairs",
                }
            )
            continue
        shuffled = indices.copy()
        rng.shuffle(shuffled)
        n_validation = int(round(n_label * float(validation_fraction)))
        n_validation = min(max(2, n_validation), n_label - 2)
        selected_validation = shuffled[:n_validation]
        train_mask[selected_validation] = False
        validation_mask[selected_validation] = True
        records.append(
            {
                "label": str(label),
                "n_profiles": n_label,
                "n_train": int(n_label - n_validation),
                "n_validation": int(n_validation),
                "reason": "split_with_positive_pairs_in_both_sets",
            }
        )
    return train_mask, validation_mask, pd.DataFrame.from_records(records)


def _numeric_embedding_columns(*, embedding: pd.DataFrame) -> list[str]:
    """Infer numeric embedding columns from a benchmark table.

    Args:
        embedding: Two-dimensional embedding coordinates aligned to input rows.

    Returns:
        List containing the generated values in deterministic order.
    """
    preferred = [column for column in embedding.columns if str(column).startswith("latent_")]
    if preferred:
        return preferred
    synthetic = [
        column for column in embedding.columns if str(column).startswith("Cells_Texture_Synthetic_")
    ]
    if synthetic:
        return synthetic
    excluded = {
        "Dataset",
        "Sample",
        "ImageNumber",
        "cpd_id",
        "cpd_type",
        "Metadata_Compound",
        "Metadata_Plate",
        "Metadata_Well",
        "Metadata_Profile_Source",
        "synthetic_batch",
        "synthetic_scenario",
        "synthetic_replicate",
    }
    return [
        str(column)
        for column in embedding.select_dtypes(include=[np.number]).columns
        if str(column) not in excluded
    ]


def build_pca_embedding(
    *,
    profiles: pd.DataFrame,
    feature_columns: Sequence[str],
    n_components: int,
    random_state: int,
    train_mask: Optional[np.ndarray] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a PCA embedding from synthetic profiles.

    Args:
        profiles: Profile table containing metadata and numeric assay features.
        feature_columns: Names of the numeric feature columns to include in the calculation.
        n_components: Number of components used by the operation.
        train_mask: Membership used to fit median imputation, scaling and PCA.
        random_state: Random seed used to make sampling and model fitting reproducible.

    Returns:
        Tuple containing, in order, the transformed output, and the PCA explained-variance table.
    """
    require_sklearn_for_synthetic(purpose="synthetic PCA benchmark")
    X = fit_benchmark_features(
        frame=profiles[list(feature_columns)], train_mask=train_mask, robust=False
    )
    train = X if train_mask is None else X.loc[train_mask]
    model = PCA(n_components=min(int(n_components), *train.shape), random_state=int(random_state))
    model.fit(train)
    scores = model.transform(X)
    latent_columns = [f"latent_{idx + 1}" for idx in range(scores.shape[1])]
    output = pd.DataFrame(scores, columns=latent_columns)
    for column in [
        "Dataset",
        "Sample",
        "cpd_id",
        "cpd_type",
        "Metadata_Compound",
        "Metadata_Plate",
        "Metadata_Well",
        "Metadata_Profile_Source",
        "synthetic_batch",
        "synthetic_scenario",
    ]:
        if column in profiles.columns:
            output[column] = profiles[column].to_numpy()
    explained = pd.DataFrame(
        {
            "component": latent_columns,
            "explained_variance_ratio": model.explained_variance_ratio_,
        }
    )
    return output, explained


def run_synthetic_latent_benchmark(
    *,
    config: LatentBenchmarkConfig,
    logger: Optional[logging.Logger] = None,
) -> dict[str, pd.DataFrame]:
    """Run CPATK synthetic latent benchmarks across configured scenarios.

    Args:
        config: Synthetic benchmark configuration defining scenario design, signal strength,
            confounding, missingness, model settings, seeds, and output options.
        logger: Optional logger used to record progress, warnings, and diagnostic information.

    Returns:
        Named synthetic datasets, embeddings, retrieval metrics, leakage diagnostics, training
        summaries, and scenario decision tables generated by the benchmark.
    """
    config.output_dir.mkdir(parents=True, exist_ok=True)
    threads = configure_threading(n_threads=config.threads, logger=logger)
    config.threads = int(threads)
    all_metrics = []
    all_pass_fail = []
    all_training = []
    all_quality = []
    scenario_tables = []
    seed_values = list(config.seed_values) if config.seed_values else [int(config.random_state)]
    benchmark_records = []
    for seed_index, seed_value in enumerate(seed_values):
        for scenario_index, scenario_name in enumerate(config.scenarios):
            benchmark_run_id = f"{scenario_name}__seed_{int(seed_value)}"
            scenario_directory_name = scenario_name if len(seed_values) == 1 else benchmark_run_id
            scenario_dir = config.output_dir / scenario_directory_name
            scenario_dir.mkdir(parents=True, exist_ok=True)
            base_config = SyntheticCellPaintingConfig(
                scenario_name=scenario_name,
                n_compounds=config.n_compounds,
                n_moa_classes=config.n_moa_classes,
                n_batches=config.n_batches,
                n_datasets=config.n_datasets,
                replicates_per_compound_dataset=config.replicates_per_compound_dataset,
                n_features=config.n_features,
                n_informative_features=config.n_informative_features,
                random_state=int(seed_value + scenario_index * 997),
            )
            synthetic_config = config_for_scenario(
                scenario_name=scenario_name,
                base_config=base_config,
            )
            profiles, truth, scenario_table = generate_synthetic_cell_painting_profiles(
                config=synthetic_config,
                logger=logger,
            )
            feature_columns = infer_synthetic_feature_columns(profiles=profiles)
            write_table(
                data_frame=profiles,
                path=scenario_dir / "synthetic_profiles.tsv.gz",
                logger=logger,
            )
            write_table(
                data_frame=truth,
                path=scenario_dir / "synthetic_ground_truth.tsv",
                logger=logger,
            )
            write_table(
                data_frame=scenario_table,
                path=scenario_dir / "synthetic_scenario_config.tsv",
                logger=logger,
            )
            scenario_table.insert(0, "benchmark_run_id", benchmark_run_id)
            scenario_table.insert(1, "scenario", scenario_name)
            scenario_table.insert(2, "seed", int(seed_value))
            scenario_tables.append(scenario_table)
            benchmark_records.append(
                {
                    "benchmark_run_id": benchmark_run_id,
                    "scenario": scenario_name,
                    "seed": int(seed_value),
                    "n_profiles": int(profiles.shape[0]),
                    "n_features": int(len(feature_columns)),
                }
            )

            blocks, _ = split_profiles_by_dataset(profiles=profiles)
            profiles = pd.concat(blocks.values(), ignore_index=True)
            codes, _ = pd.factorize(profiles["training_cpd_id"].astype(str), sort=True)
            train_mask, _, _ = make_stratified_validation_split(
                labels=codes,
                validation_fraction=config.validation_fraction,
                random_state=int(seed_value),
                domains=profiles["Dataset"].astype(str).to_numpy(),
            )
            partition = profiles[["Dataset", "Sample", "cpd_id", "training_cpd_id"]].copy()
            partition["input_sample"] = partition["Sample"]
            partition["Sample"] = partition.groupby("Dataset", sort=False).cumcount()
            partition["split"] = np.where(train_mask, "train", "validation")
            write_table(
                data_frame=partition, path=scenario_dir / "benchmark_partition.tsv", logger=logger
            )
            raw_embedding = fit_benchmark_features(
                frame=profiles[feature_columns], train_mask=train_mask, robust=True
            )
            for column in [
                "Dataset",
                "Sample",
                "cpd_id",
                "training_cpd_id",
                "cpd_type",
                "Metadata_Compound",
                "Metadata_Plate",
                "Metadata_Well",
                "Metadata_Profile_Source",
                "synthetic_batch",
                "synthetic_scenario",
                "synthetic_label_noised",
                "synthetic_high_missing_row",
                "synthetic_missing_compartment",
                "synthetic_segmentation_outlier",
            ]:
                if column in profiles.columns:
                    raw_embedding[column] = profiles[column].to_numpy()
            raw_metrics, raw_neighbours = calculate_embedding_retrieval_metrics(
                embedding=raw_embedding,
                n_neighbours=config.n_neighbours,
                threads=config.threads,
                method_name="raw_scaled_features",
            )
            raw_validation_metrics, raw_validation_neighbours, raw_validation_split = (
                calculate_validation_to_train_retrieval_metrics(
                    embedding=raw_embedding,
                    training_membership=train_mask,
                    validation_fraction=float(config.validation_fraction),
                    random_state=int(seed_value),
                    n_neighbours=config.n_neighbours,
                    threads=config.threads,
                    method_name="raw_scaled_features",
                )
            )
            raw_metrics = pd.concat(
                [raw_metrics, raw_validation_metrics], ignore_index=True, sort=False
            )
            raw_metrics.insert(0, "benchmark_run_id", benchmark_run_id)
            raw_metrics.insert(1, "scenario", scenario_name)
            raw_metrics.insert(2, "seed", int(seed_value))
            raw_neighbours.insert(0, "benchmark_run_id", benchmark_run_id)
            raw_neighbours.insert(1, "scenario", scenario_name)
            raw_neighbours.insert(2, "seed", int(seed_value))
            if not raw_validation_neighbours.empty:
                raw_validation_neighbours.insert(0, "benchmark_run_id", benchmark_run_id)
                raw_validation_neighbours.insert(1, "scenario", scenario_name)
                raw_validation_neighbours.insert(2, "seed", int(seed_value))
            if not raw_validation_split.empty:
                raw_validation_split.insert(0, "benchmark_run_id", benchmark_run_id)
                raw_validation_split.insert(1, "scenario", scenario_name)
                raw_validation_split.insert(2, "seed", int(seed_value))
            all_metrics.append(raw_metrics)
            write_table(
                data_frame=raw_neighbours,
                path=scenario_dir / "raw_feature_neighbours.tsv.gz",
                logger=logger,
            )
            if not raw_validation_neighbours.empty:
                write_table(
                    data_frame=raw_validation_neighbours,
                    path=scenario_dir / "raw_feature_validation_to_train_neighbours.tsv.gz",
                    logger=logger,
                )
            if not raw_validation_split.empty:
                write_table(
                    data_frame=raw_validation_split,
                    path=scenario_dir / "validation_to_train_split_report.tsv",
                    logger=logger,
                )

            if config.run_pca:
                pca_embedding, explained = build_pca_embedding(
                    profiles=profiles,
                    feature_columns=feature_columns,
                    n_components=config.latent_dim,
                    train_mask=train_mask,
                    random_state=int(seed_value),
                )
                pca_metrics, pca_neighbours = calculate_embedding_retrieval_metrics(
                    embedding=pca_embedding,
                    n_neighbours=config.n_neighbours,
                    threads=config.threads,
                    method_name="pca",
                )
                (
                    pca_validation_metrics,
                    pca_validation_neighbours,
                    _pca_validation_split,
                ) = calculate_validation_to_train_retrieval_metrics(
                    embedding=pca_embedding,
                    training_membership=train_mask,
                    validation_fraction=float(config.validation_fraction),
                    random_state=int(seed_value),
                    n_neighbours=config.n_neighbours,
                    threads=config.threads,
                    method_name="pca",
                )
                pca_metrics = pd.concat(
                    [pca_metrics, pca_validation_metrics], ignore_index=True, sort=False
                )
                pca_metrics.insert(0, "benchmark_run_id", benchmark_run_id)
                pca_metrics.insert(1, "scenario", scenario_name)
                pca_metrics.insert(2, "seed", int(seed_value))
                pca_neighbours.insert(0, "benchmark_run_id", benchmark_run_id)
                pca_neighbours.insert(1, "scenario", scenario_name)
                pca_neighbours.insert(2, "seed", int(seed_value))
                if not pca_validation_neighbours.empty:
                    pca_validation_neighbours.insert(0, "benchmark_run_id", benchmark_run_id)
                    pca_validation_neighbours.insert(1, "scenario", scenario_name)
                    pca_validation_neighbours.insert(2, "seed", int(seed_value))
                all_metrics.append(pca_metrics)
                write_table(
                    data_frame=pca_embedding,
                    path=scenario_dir / "pca_latent.tsv.gz",
                    logger=logger,
                )
                write_table(
                    data_frame=explained,
                    path=scenario_dir / "pca_explained_variance.tsv",
                    logger=logger,
                )
                write_table(
                    data_frame=pca_neighbours,
                    path=scenario_dir / "pca_neighbours.tsv.gz",
                    logger=logger,
                )
                if not pca_validation_neighbours.empty:
                    write_table(
                        data_frame=pca_validation_neighbours,
                        path=scenario_dir / "pca_validation_to_train_neighbours.tsv.gz",
                        logger=logger,
                    )

            if config.run_native_contrastive:
                native_tables = _run_native_for_scenario(
                    train_mask=train_mask,
                    profiles=profiles,
                    feature_columns=feature_columns,
                    scenario_name=scenario_name,
                    benchmark_run_id=benchmark_run_id,
                    seed_value=int(seed_value),
                    scenario_dir=scenario_dir,
                    config=config,
                    logger=logger,
                )
                all_metrics.append(native_tables["metrics"])
                all_training.append(native_tables["training_summary"])
                all_quality.append(native_tables["latent_quality"])

            scenario_metrics = pd.concat(all_metrics, ignore_index=True, sort=False)
            scenario_subset = scenario_metrics.loc[
                scenario_metrics["benchmark_run_id"].eq(benchmark_run_id)
            ].copy()
            scenario_pass_fail = score_synthetic_scenario(
                metrics=scenario_subset,
                scenario_name=scenario_name,
            )
            scenario_pass_fail.insert(0, "benchmark_run_id", benchmark_run_id)
            scenario_pass_fail.insert(2, "seed", int(seed_value))
            all_pass_fail.append(scenario_pass_fail)
            write_table(
                data_frame=scenario_subset,
                path=scenario_dir / "scenario_metric_summary.tsv",
                logger=logger,
            )
            write_table(
                data_frame=scenario_pass_fail,
                path=scenario_dir / "scenario_pass_fail.tsv",
                logger=logger,
            )

    metric_summary = pd.concat(all_metrics, ignore_index=True, sort=False)
    pass_fail_summary = pd.concat(all_pass_fail, ignore_index=True, sort=False)
    decision_summary = summarise_comprehensive_validation(
        metrics=metric_summary,
        pass_fail=pass_fail_summary,
    )
    outputs = {
        "synthetic_metric_summary": metric_summary,
        "synthetic_pass_fail_summary": pass_fail_summary,
        "synthetic_validation_decision_summary": decision_summary,
        "synthetic_benchmark_manifest": pd.DataFrame.from_records(benchmark_records),
        "synthetic_scenario_configs": pd.concat(scenario_tables, ignore_index=True, sort=False),
    }
    if all_training:
        training_table = pd.concat(
            all_training,
            ignore_index=True,
            sort=False,
        )
        outputs["contrastive_learning_training_summary"] = training_table
        outputs["native_contrastive_training_summary"] = training_table.copy()
    if all_quality:
        quality_table = pd.concat(
            all_quality,
            ignore_index=True,
            sort=False,
        )
        outputs["contrastive_learning_quality_summary"] = quality_table
        outputs["native_contrastive_quality_summary"] = quality_table.copy()
    for name, table in outputs.items():
        write_table(data_frame=table, path=config.output_dir / f"{name}.tsv", logger=logger)
    write_excel_workbook(
        tables=outputs,
        path=config.output_dir / "synthetic_latent_benchmark_summary.xlsx",
        logger=logger,
    )
    counts = pd.DataFrame(
        {
            "item": ["Profile simulations", "Scenarios", "Features", "Compounds"],
            "value": [
                len(benchmark_records),
                len(config.scenarios),
                config.n_features,
                config.n_compounds,
            ],
        }
    )
    make_html_report(
        title="Synthetic latent benchmark",
        output_path=config.output_dir / "index.html",
        summary_tables={
            "Run summary": counts,
            "Scenario decisions": decision_summary,
            "Seed results": pass_fail_summary,
        },
        table_paths={
            "Scenario decisions": config.output_dir / "synthetic_validation_decision_summary.tsv",
            "Seed results": config.output_dir / "synthetic_pass_fail_summary.tsv",
        },
        narrative=(
            "Each method uses the same pre-training partition. Compare top-one retrieval, technical"
            " association and negative controls across scenarios."
        ),
        warnings=(
            [
                f"{int(decision_summary['decision'].eq('warn').sum())} scenarios met a warning"
                " criterion."
            ]
            if "decision" in decision_summary and decision_summary["decision"].eq("warn").any()
            else []
        ),
    )
    return outputs


def build_internal_contrastive_validation_metrics(
    *,
    latent: pd.DataFrame,
    validation_neighbours: pd.DataFrame,
    validation_summary: pd.DataFrame,
    split_membership: Optional[pd.DataFrame] = None,
    method_name: str = "cpatk_contrastive",
    logger: Optional[logging.Logger] = None,
    id_column: str = "cpd_id",
    label_column: str = "cpd_type",
    dataset_column: str = "Dataset",
    batch_column: str = "synthetic_batch",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build benchmark metrics from the model's genuine held-out split.

    The native contrastive backend creates its train/validation split before model fitting. This
    function evaluates the already-recorded validation-to-training neighbours from that split and
    enriches them with ground-truth synthetic metadata. It deliberately does not create a second
    post-training split, because rows in such a split may already have contributed to model
    fitting.

    Args:
        latent: Latent-profile table in the same row order used by the native backend.
        validation_neighbours: Native validation-to-training neighbour table containing integer
            ``query_index`` and ``neighbour_index`` columns.
        validation_summary: Native backend summary for the genuine held-out validation split.
        split_membership: Optional row-level native split membership used to calculate random
            expectations from the actual training candidate pool.
        method_name: Method label written to the benchmark metric table.
        logger: Optional logger used to record metric provenance and row counts.
        id_column: Ground-truth compound identifier column.
        label_column: Ground-truth mechanism or class label column.
        dataset_column: Dataset or source-domain column.
        batch_column: Technical batch column.

    Returns:
        Metric table and metadata-enriched validation-neighbour table.

    Raises:
        ValueError: If neighbour indices are missing, non-integer, or outside the latent table row
            range.
    """
    if validation_neighbours.empty:
        status = pd.DataFrame.from_records(
            [
                {
                    "method": method_name,
                    "metric": "validation_to_train_status",
                    "value": np.nan,
                    "message": "Native backend produced no held-out validation neighbours.",
                    "metric_source": "native_internal_split",
                }
            ]
        )
        return status, validation_neighbours.copy()

    required = {"query_index", "neighbour_index", "rank"}
    missing = sorted(required.difference(validation_neighbours.columns))
    if missing:
        raise ValueError(
            "Native validation-neighbour table is missing required columns: " + ", ".join(missing)
        )

    neighbours = validation_neighbours.copy()
    for index_column in ("query_index", "neighbour_index"):
        numeric = pd.to_numeric(neighbours[index_column], errors="coerce")
        if numeric.isna().any():
            raise ValueError(f"{index_column} contains non-numeric values.")
        indices = numeric.astype(int)
        if ((indices < 0) | (indices >= int(latent.shape[0]))).any():
            raise ValueError(f"{index_column} contains out-of-range row indices.")
        neighbours[index_column] = indices

    metadata_columns = [
        column
        for column in (id_column, label_column, dataset_column, batch_column)
        if column in latent.columns
    ]
    for column in metadata_columns:
        query_values = latent.iloc[neighbours["query_index"].to_numpy(dtype=int)][
            column
        ].reset_index(drop=True)
        neighbour_values = latent.iloc[neighbours["neighbour_index"].to_numpy(dtype=int)][
            column
        ].reset_index(drop=True)
        neighbours[f"Query_{column}"] = query_values.to_numpy()
        neighbours[f"Neighbour_{column}"] = neighbour_values.to_numpy()
        neighbours[f"same_{column}"] = (
            query_values.fillna("missing").astype(str).to_numpy()
            == neighbour_values.fillna("missing").astype(str).to_numpy()
        )

    neighbours["metric_source"] = "native_internal_split"
    first_neighbour = neighbours.loc[neighbours["rank"].eq(1)].copy()
    records: list[dict[str, object]] = []
    for column, metric_name in (
        (id_column, "validation_to_train_top1_same_compound_rate"),
        (label_column, "validation_to_train_top1_same_moa_rate"),
        (dataset_column, "validation_to_train_top1_same_dataset_rate"),
        (batch_column, "validation_to_train_top1_same_batch_rate"),
    ):
        flag = f"same_{column}"
        if flag in first_neighbour.columns:
            records.append(
                {
                    "method": method_name,
                    "metric": metric_name,
                    "value": float(first_neighbour[flag].mean()),
                    "metric_source": "native_internal_split",
                }
            )

    if split_membership is not None and not split_membership.empty:
        membership = split_membership.reset_index(drop=True)
        if membership.shape[0] != latent.shape[0]:
            raise ValueError("split_membership must have the same number of rows as latent.")
        if "contrastive_split" not in membership.columns:
            raise ValueError("split_membership is missing the contrastive_split column.")
        train_indices = np.where(
            membership["contrastive_split"].astype(str).eq("train").to_numpy()
        )[0]
        validation_indices = np.where(
            membership["contrastive_split"].astype(str).eq("validation").to_numpy()
        )[0]
        for column, metric_stem in (
            (id_column, "compound"),
            (label_column, "moa"),
            (dataset_column, "dataset"),
            (batch_column, "batch"),
        ):
            if (
                column not in latent.columns
                or train_indices.size == 0
                or validation_indices.size == 0
            ):
                continue
            train_values = latent.iloc[train_indices][column].fillna("missing").astype(str)
            query_values = latent.iloc[validation_indices][column].fillna("missing").astype(str)
            counts = train_values.value_counts()
            expected = float(
                np.mean(
                    [float(counts.get(value, 0) / train_indices.size) for value in query_values]
                )
            )
            observed_records = [
                record
                for record in records
                if record["metric"] == f"validation_to_train_top1_same_{metric_stem}_rate"
            ]
            observed = float(observed_records[0]["value"]) if observed_records else np.nan
            if np.isfinite(observed):
                fold = observed / expected if expected > 0 else np.inf
                adjusted = (observed - expected) / (1.0 - expected) if expected < 1.0 else 0.0
            else:
                fold = np.nan
                adjusted = np.nan
            records.extend(
                [
                    {
                        "method": method_name,
                        "metric": f"validation_to_train_random_expected_same_{metric_stem}_rate",
                        "value": expected,
                        "metric_source": "native_internal_split",
                    },
                    {
                        "method": method_name,
                        "metric": f"validation_to_train_same_{metric_stem}_fold_over_random",
                        "value": float(fold),
                        "metric_source": "native_internal_split",
                    },
                    {
                        "method": method_name,
                        "metric": f"validation_to_train_same_{metric_stem}_chance_adjusted_rate",
                        "value": float(adjusted),
                        "metric_source": "native_internal_split",
                    },
                ]
            )

    for column, metric_name in (
        (id_column, "validation_to_train_mean_topk_same_compound_rate"),
        (label_column, "validation_to_train_mean_topk_same_moa_rate"),
        (dataset_column, "validation_to_train_mean_topk_same_dataset_rate"),
        (batch_column, "validation_to_train_mean_topk_same_batch_rate"),
    ):
        flag = f"same_{column}"
        if flag in neighbours.columns:
            records.append(
                {
                    "method": method_name,
                    "metric": metric_name,
                    "value": float(neighbours[flag].mean()),
                    "metric_source": "native_internal_split",
                }
            )

    if not validation_summary.empty:
        summary_row = validation_summary.iloc[0]
        summary_mapping = {
            "n_train": "validation_to_train_n_train_rows",
            "n_validation": "validation_to_train_n_validation_rows",
            "n_neighbours": "validation_to_train_n_neighbours",
            "random_expected_same_positive_label_rate": (
                "validation_to_train_random_expected_same_training_label_rate"
            ),
            "top1_same_positive_label_fold_over_random": (
                "validation_to_train_training_label_fold_over_random"
            ),
            "top1_same_positive_label_chance_adjusted_rate": (
                "validation_to_train_training_label_chance_adjusted_rate"
            ),
            "cross_domain_top1_same_positive_label_rate": (
                "validation_to_train_cross_domain_same_training_label_rate"
            ),
            "cross_domain_random_expected_same_positive_label_rate": (
                "validation_to_train_cross_domain_random_expected_training_label_rate"
            ),
            "cross_domain_top1_same_positive_label_fold_over_random": (
                "validation_to_train_cross_domain_training_label_fold_over_random"
            ),
            "cross_domain_top1_same_positive_label_chance_adjusted_rate": (
                "validation_to_train_cross_domain_training_label_chance_adjusted_rate"
            ),
        }
        for source_column, metric_name in summary_mapping.items():
            if source_column not in summary_row.index:
                continue
            value = pd.to_numeric(pd.Series([summary_row[source_column]]), errors="coerce").iloc[0]
            records.append(
                {
                    "method": method_name,
                    "metric": metric_name,
                    "value": float(value) if pd.notna(value) else np.nan,
                    "metric_source": "native_internal_split",
                }
            )

    if logger is not None:
        logger.info(
            "Built %d native internal validation metrics from %d held-out neighbour rows.",
            len(records),
            int(neighbours.shape[0]),
        )
    return pd.DataFrame.from_records(records), neighbours


def _run_native_for_scenario(
    *,
    profiles: pd.DataFrame,
    feature_columns: Sequence[str],
    scenario_name: str,
    benchmark_run_id: str,
    seed_value: int,
    train_mask: np.ndarray,
    scenario_dir: Path,
    config: LatentBenchmarkConfig,
    logger: Optional[logging.Logger],
) -> dict[str, pd.DataFrame]:
    """Run the CPATK-native contrastive backend for one scenario.

    Args:
        profiles: Profile table containing metadata and numeric assay features.
        feature_columns: Names of the numeric feature columns to include in the calculation.
        scenario_name: Name of the synthetic benchmark scenario.
        benchmark_run_id: Unique identifier assigned to the benchmark run.
        train_mask: Fixed training membership in dataset-concatenation order.
        seed_value: Random seed used for the current benchmark replicate.
        scenario_dir: Directory containing or receiving scenario resources.
        config: Synthetic benchmark configuration defining scenario design, signal strength,
            confounding, missingness, model settings, seeds, and output options.
        logger: Optional logger used to record progress, warnings, and diagnostic information.

    Returns:
        Mapping of named outputs with keys including ``metrics``, ``training_summary``,
        ``latent_quality``.
    """
    datasets, manifest = split_profiles_by_dataset(profiles=profiles)
    cleaned, metadata, preprocessing_summary = make_cleaned_feature_blocks(
        train_mask=train_mask,
        datasets=datasets,
        feature_columns=feature_columns,
    )
    write_table(
        data_frame=manifest,
        path=scenario_dir / "native_input_manifest.tsv",
        logger=logger,
    )
    write_table(
        data_frame=preprocessing_summary,
        path=scenario_dir / "native_preprocessing_summary.tsv",
        logger=logger,
    )
    native_config = NativeContrastiveConfig(
        latent_dim=int(config.latent_dim),
        hidden_dims=list(config.hidden_dims),
        dropout=float(config.dropout),
        learning_rate=float(config.learning_rate),
        epochs=int(config.epochs),
        batch_size=int(config.batch_size),
        temperature=float(config.temperature),
        validation_fraction=float(config.validation_fraction),
        steps_per_epoch=config.steps_per_epoch,
        random_state=int(seed_value),
        positive_column="training_cpd_id",
        n_threads=int(config.threads),
        domain_column="Dataset",
        cross_domain_positive_fraction=float(config.cross_domain_positive_fraction),
        feature_dropout_fraction=float(config.feature_dropout_fraction),
        gaussian_noise_std=float(config.gaussian_noise_std),
    )
    result = fit_native_contrastive_backend(
        cleaned=cleaned,
        metadata=metadata,
        config=native_config,
        logger=logger,
    )
    actual_training = result.split_membership["contrastive_split"].eq("train").to_numpy()
    if not np.array_equal(actual_training, train_mask):
        raise RuntimeError("Native encoder and preprocessing used different training membership.")
    latent = result.latent_table.copy()
    latent_metrics, latent_neighbours = calculate_embedding_retrieval_metrics(
        embedding=latent,
        n_neighbours=config.n_neighbours,
        threads=config.threads,
        method_name="cpatk_contrastive",
    )
    internal_validation_metrics, latent_validation_neighbours = (
        build_internal_contrastive_validation_metrics(
            latent=latent,
            validation_neighbours=result.validation_to_train_neighbours,
            validation_summary=result.validation_to_train_summary,
            split_membership=result.split_membership,
            method_name="cpatk_contrastive",
            logger=logger,
        )
    )
    latent_metrics = pd.concat(
        [latent_metrics, internal_validation_metrics],
        ignore_index=True,
        sort=False,
    )
    (
        posthoc_metrics,
        posthoc_neighbours,
        posthoc_split_report,
    ) = calculate_validation_to_train_retrieval_metrics(
        embedding=latent,
        validation_fraction=float(config.validation_fraction),
        random_state=int(seed_value),
        n_neighbours=config.n_neighbours,
        threads=config.threads,
        method_name="cpatk_contrastive_posthoc_embedding_split",
    )
    latent_metrics.insert(0, "benchmark_run_id", benchmark_run_id)
    latent_metrics.insert(1, "scenario", scenario_name)
    latent_metrics.insert(2, "seed", int(seed_value))
    latent_neighbours.insert(0, "benchmark_run_id", benchmark_run_id)
    latent_neighbours.insert(1, "scenario", scenario_name)
    latent_neighbours.insert(2, "seed", int(seed_value))
    if not latent_validation_neighbours.empty:
        latent_validation_neighbours.insert(0, "benchmark_run_id", benchmark_run_id)
        latent_validation_neighbours.insert(1, "scenario", scenario_name)
        latent_validation_neighbours.insert(2, "seed", int(seed_value))
    if not posthoc_metrics.empty:
        posthoc_metrics.insert(0, "benchmark_run_id", benchmark_run_id)
        posthoc_metrics.insert(1, "scenario", scenario_name)
        posthoc_metrics.insert(2, "seed", int(seed_value))
    if not posthoc_neighbours.empty:
        posthoc_neighbours.insert(0, "benchmark_run_id", benchmark_run_id)
        posthoc_neighbours.insert(1, "scenario", scenario_name)
        posthoc_neighbours.insert(2, "seed", int(seed_value))
    if not posthoc_split_report.empty:
        posthoc_split_report.insert(0, "benchmark_run_id", benchmark_run_id)
        posthoc_split_report.insert(1, "scenario", scenario_name)
        posthoc_split_report.insert(2, "seed", int(seed_value))
    training_summary = result.training_summary.copy()
    training_summary.insert(0, "benchmark_run_id", benchmark_run_id)
    training_summary.insert(1, "scenario", scenario_name)
    training_summary.insert(2, "seed", int(seed_value))
    training_loss = result.training_loss.copy()
    training_loss.insert(0, "benchmark_run_id", benchmark_run_id)
    training_loss.insert(1, "scenario", scenario_name)
    training_loss.insert(2, "seed", int(seed_value))
    positive_report = result.positive_label_report.copy()
    positive_report.insert(0, "benchmark_run_id", benchmark_run_id)
    positive_report.insert(1, "scenario", scenario_name)
    positive_report.insert(2, "seed", int(seed_value))
    split_report = result.split_report.copy()
    split_report.insert(0, "benchmark_run_id", benchmark_run_id)
    split_report.insert(1, "scenario", scenario_name)
    split_report.insert(2, "seed", int(seed_value))
    latent_config = LatentAdapterConfig(
        backend_module="cpatk_contrastive",
        id_column="cpd_id",
        label_column="cpd_type",
        n_neighbours=int(config.n_neighbours),
        n_threads=int(config.threads),
    )
    diagnostic_tables = calculate_latent_diagnostics(
        latent_table=latent,
        config=latent_config,
    )
    diagnostic_summary = diagnostic_tables.get("latent_diagnostic_summary", pd.DataFrame()).copy()
    if not diagnostic_summary.empty:
        diagnostic_summary.insert(0, "benchmark_run_id", benchmark_run_id)
        diagnostic_summary.insert(1, "scenario", scenario_name)
        diagnostic_summary.insert(2, "seed", int(seed_value))
        diagnostic_summary.insert(3, "method", "cpatk_contrastive")
    latent_path = scenario_dir / "contrastive_learning_latent.tsv.gz"
    write_table(data_frame=latent, path=latent_path, logger=logger)
    legacy_latent_path = scenario_dir / "cpatk_contrastive_latent.tsv.gz"
    if not legacy_latent_path.exists():
        try:
            os.link(latent_path, legacy_latent_path)
        except OSError:
            try:
                legacy_latent_path.symlink_to(latent_path.name)
            except OSError:
                pass
    write_table(
        data_frame=training_loss,
        path=scenario_dir / "contrastive_learning_training_loss.tsv",
        logger=logger,
    )
    write_table(
        data_frame=training_summary,
        path=scenario_dir / "contrastive_learning_training_summary.tsv",
        logger=logger,
    )
    write_table(
        data_frame=positive_report,
        path=scenario_dir / "contrastive_learning_positive_label_report.tsv",
        logger=logger,
    )
    write_table(
        data_frame=split_report,
        path=scenario_dir / "contrastive_learning_split_report.tsv",
        logger=logger,
    )
    split_membership = result.split_membership.copy()
    split_membership.insert(0, "benchmark_run_id", benchmark_run_id)
    split_membership.insert(1, "scenario", scenario_name)
    split_membership.insert(2, "seed", int(seed_value))
    write_table(
        data_frame=split_membership,
        path=scenario_dir / "contrastive_learning_split_membership.tsv.gz",
        logger=logger,
    )
    write_table(
        data_frame=latent_neighbours,
        path=scenario_dir / "contrastive_learning_neighbours.tsv.gz",
        logger=logger,
    )
    if not latent_validation_neighbours.empty:
        write_table(
            data_frame=latent_validation_neighbours,
            path=scenario_dir / "contrastive_learning_validation_to_train_neighbours.tsv.gz",
            logger=logger,
        )
    if not posthoc_metrics.empty:
        write_table(
            data_frame=posthoc_metrics,
            path=scenario_dir / "contrastive_learning_posthoc_embedding_split_summary.tsv",
            logger=logger,
        )
    if not posthoc_neighbours.empty:
        write_table(
            data_frame=posthoc_neighbours,
            path=scenario_dir / "contrastive_learning_posthoc_embedding_split_neighbours.tsv.gz",
            logger=logger,
        )
    if not posthoc_split_report.empty:
        write_table(
            data_frame=posthoc_split_report,
            path=scenario_dir / "contrastive_learning_posthoc_embedding_split_report.tsv",
            logger=logger,
        )
    if not diagnostic_summary.empty:
        write_table(
            data_frame=diagnostic_summary,
            path=scenario_dir / "contrastive_learning_latent_diagnostics.tsv",
            logger=logger,
        )
    return {
        "metrics": latent_metrics,
        "training_summary": training_summary,
        "latent_quality": diagnostic_summary,
    }


def score_synthetic_scenario(
    *,
    metrics: pd.DataFrame,
    scenario_name: str,
) -> pd.DataFrame:
    """Score whether synthetic benchmark behaviour is broadly sensible.

    Validation-to-train retrieval is the primary pass/fail metric. Ordinary all-row retrieval is
    still reported, but it can be inflated by supervised training rows and should not be used alone
    to claim generalisation.

    Args:
        metrics: Names of evaluation metrics to calculate.
        scenario_name: Name of the synthetic benchmark scenario.

    Returns:
        Table of scores for whether synthetic benchmark behaviour is broadly sensible.
    """
    pivot = metrics.pivot_table(
        index="method",
        columns="metric",
        values="value",
        aggfunc="first",
    )
    rows = []
    native_top1_all = _metric_value(
        pivot=pivot,
        method="cpatk_contrastive",
        metric="top1_same_compound_rate",
    )
    native_top1_validation = _metric_value(
        pivot=pivot,
        method="cpatk_contrastive",
        metric="validation_to_train_top1_same_compound_rate",
    )
    pca_top1_validation = _metric_value(
        pivot=pivot,
        method="pca",
        metric="validation_to_train_top1_same_compound_rate",
    )
    raw_top1_validation = _metric_value(
        pivot=pivot,
        method="raw_scaled_features",
        metric="validation_to_train_top1_same_compound_rate",
    )
    native_dataset_validation = _metric_value(
        pivot=pivot,
        method="cpatk_contrastive",
        metric="validation_to_train_top1_same_dataset_rate",
    )
    native_batch_validation = _metric_value(
        pivot=pivot,
        method="cpatk_contrastive",
        metric="validation_to_train_top1_same_batch_rate",
    )
    native_random_expectation = _metric_value(
        pivot=pivot,
        method="cpatk_contrastive",
        metric="validation_to_train_random_expected_same_compound_rate",
    )
    overfit_gap = native_top1_all - native_top1_validation
    if "no_biology" in str(scenario_name):
        negative_control_limit = max(
            0.10,
            2.0 * native_random_expectation if np.isfinite(native_random_expectation) else 0.10,
        )
        passed = bool(
            np.isnan(native_top1_validation) or native_top1_validation <= negative_control_limit
        )
        message = (
            "No-biology negative-control scenarios should not show held-out compound retrieval. "
            "High dataset or batch retrieval is still reported separately as leakage."
        )
    elif scenario_name == "weak_biology":
        passed = bool(np.isfinite(native_top1_validation) and native_top1_validation >= 0.15)
        message = (
            "Weak biology should show modest held-out retrieval, not just in-sample clustering."
        )
    else:
        passed = bool(
            np.isfinite(native_top1_validation)
            and native_top1_validation
            >= max(
                0.40,
                pca_top1_validation - 0.05,
                raw_top1_validation - 0.05,
            )
        )
        message = (
            "Biology-present scenarios should give useful held-out retrieval without major"
            " regression versus PCA/raw."
        )
    rows.append(
        {
            "scenario": scenario_name,
            "check": "native_validation_to_train_top1_same_compound_rate",
            "passed": passed,
            "value": native_top1_validation,
            "comparison_pca": pca_top1_validation,
            "comparison_raw": raw_top1_validation,
            "message": message,
        }
    )
    rows.append(
        {
            "scenario": scenario_name,
            "check": "native_all_row_top1_same_compound_rate",
            "passed": bool(np.isfinite(native_top1_all)),
            "value": native_top1_all,
            "comparison_pca": _metric_value(
                pivot=pivot, method="pca", metric="top1_same_compound_rate"
            ),
            "comparison_raw": _metric_value(
                pivot=pivot,
                method="raw_scaled_features",
                metric="top1_same_compound_rate",
            ),
            "message": (
                "All-row retrieval is reported for context but is not used as the main"
                " generalisation check."
            ),
        }
    )
    rows.append(
        {
            "scenario": scenario_name,
            "check": "native_all_row_minus_validation_gap",
            "passed": bool(
                not np.isfinite(overfit_gap)
                or overfit_gap <= 0.25
                or scenario_name == "no_biology_negative_control"
            ),
            "value": overfit_gap,
            "comparison_pca": np.nan,
            "comparison_raw": np.nan,
            "message": (
                "Large all-row minus held-out retrieval gaps suggest in-sample clustering or"
                " overfit risk. For the no-biology control this is recorded as a warning rather"
                " than the primary pass/fail."
            ),
        }
    )
    if "no_biology" in str(scenario_name):
        leakage_passed = bool(
            not np.isfinite(native_dataset_validation) or native_dataset_validation <= 0.85
        )
    else:
        leakage_passed = bool(
            not np.isfinite(native_dataset_validation) or native_dataset_validation <= 0.90
        )
    rows.append(
        {
            "scenario": scenario_name,
            "check": "native_validation_dataset_leakage_not_extreme",
            "passed": leakage_passed,
            "value": native_dataset_validation,
            "comparison_pca": np.nan,
            "comparison_raw": np.nan,
            "message": (
                "Held-out same-dataset nearest-neighbour rate should not dominate ordinary biology"
                " scenarios."
            ),
        }
    )
    rows.append(
        {
            "scenario": scenario_name,
            "check": "native_validation_batch_leakage_recorded",
            "passed": True,
            "value": native_batch_validation,
            "comparison_pca": np.nan,
            "comparison_raw": np.nan,
            "message": (
                "Held-out batch leakage is recorded as a diagnostic rather than a hard failure in"
                " synthetic stress tests."
            ),
        }
    )
    if str(scenario_name) == "missing_compartment":
        rows.append(
            {
                "scenario": scenario_name,
                "check": "missing_compartment_not_source_dominated",
                "passed": bool(
                    (
                        not np.isfinite(native_dataset_validation)
                        or native_dataset_validation <= 0.85
                    )
                    and (
                        not np.isfinite(native_top1_validation)
                        or not np.isfinite(raw_top1_validation)
                        or native_top1_validation >= (raw_top1_validation - 0.05)
                    )
                ),
                "value": native_dataset_validation,
                "comparison_pca": pca_top1_validation,
                "comparison_raw": raw_top1_validation,
                "message": (
                    "Missing-compartment scenarios should not collapse into dataset/source"
                    " structure, and native retrieval should not substantially underperform raw"
                    " features."
                ),
            }
        )
    return pd.DataFrame.from_records(rows)


def _metric_value(
    *,
    pivot: pd.DataFrame,
    method: str,
    metric: str,
) -> float:
    """Safely fetch a metric value from a method-by-metric table.

    Args:
        pivot: Pivoted result table used to compare benchmark methods.
        method: Name of the algorithm or transformation to apply.
        metric: Distance or similarity metric used by the calculation.

    Returns:
        Floating-point value representing the status or reason string.
    """
    if method not in pivot.index or metric not in pivot.columns:
        return float("nan")
    value = pivot.loc[method, metric]
    try:
        return float(value)
    except Exception:
        return float("nan")


def summarise_comprehensive_validation(
    *,
    metrics: pd.DataFrame,
    pass_fail: pd.DataFrame,
) -> pd.DataFrame:
    """Summarise repeated synthetic runs into scenario-level decisions.

    Args:
        metrics: Names of evaluation metrics to calculate.
        pass_fail: Table containing benchmark acceptance checks and outcomes.

    Returns:
        Summary table describing repeated synthetic runs into scenario-level decisions.
    """
    if metrics.empty:
        return pd.DataFrame()
    pivot = metrics.pivot_table(
        index=["scenario", "seed", "method"],
        columns="metric",
        values="value",
        aggfunc="first",
    ).reset_index()
    rows = []
    for scenario, block in pivot.groupby("scenario", sort=False):
        native = block.loc[block["method"].eq("cpatk_contrastive")].copy()
        raw = block.loc[block["method"].eq("raw_scaled_features")].copy()
        pca = block.loc[block["method"].eq("pca")].copy()
        top_col = "validation_to_train_top1_same_compound_rate"
        dataset_col = "validation_to_train_top1_same_dataset_rate"
        batch_col = "validation_to_train_top1_same_batch_rate"
        expected_col = "validation_to_train_random_expected_same_compound_rate"
        all_col = "top1_same_compound_rate"
        native_top = _series_or_nan(frame=native, column=top_col)
        raw_top = _series_or_nan(frame=raw, column=top_col)
        pca_top = _series_or_nan(frame=pca, column=top_col)
        native_all = _series_or_nan(frame=native, column=all_col)
        overfit_gap = (
            native_all - native_top
            if native_top.shape == native_all.shape
            else np.full(native_top.shape, np.nan)
        )
        failed_checks = pass_fail.loc[
            pass_fail["scenario"].eq(scenario) & ~pass_fail["passed"].astype(bool)
        ]
        if native.empty:
            rows.append(
                {
                    "scenario": scenario,
                    "n_seeds": 0,
                    "decision": "not_run",
                    "native_validation_top1_mean": np.nan,
                    "native_validation_top1_sd": np.nan,
                    "raw_validation_top1_mean": _safe_nanmean(raw_top),
                    "pca_validation_top1_mean": _safe_nanmean(pca_top),
                    "native_minus_best_baseline_mean": np.nan,
                    "native_dataset_leakage_mean": np.nan,
                    "native_batch_leakage_mean": np.nan,
                    "native_all_row_minus_validation_gap_mean": np.nan,
                    "n_failed_checks": int(failed_checks.shape[0]),
                    "target_or_warning_threshold": np.nan,
                    "message": "Native contrastive was not run for this scenario.",
                }
            )
            continue
        if "no_biology" in str(scenario):
            mean_random_expectation = _safe_nanmean(
                _series_or_nan(frame=native, column=expected_col)
            )
            target = max(
                0.10,
                2.0 * mean_random_expectation if np.isfinite(mean_random_expectation) else 0.10,
            )
            mean_dataset_leakage = _safe_nanmean(_series_or_nan(frame=native, column=dataset_col))
            mean_batch_leakage = _safe_nanmean(_series_or_nan(frame=native, column=batch_col))
            if _safe_nanmean(native_top) > target:
                decision = "fail"
            elif mean_dataset_leakage > 0.85 or mean_batch_leakage > 0.85:
                decision = "warn"
            else:
                decision = "pass"
            message = (
                "Negative-control held-out compound retrieval should stay near random; "
                "high dataset/batch leakage is a warning even when compound retrieval is low."
            )
        elif str(scenario) in {
            "weak_biology",
            "label_noise_25pct",
            "high_missingness",
            "missing_compartment",
            "segmentation_outliers",
        }:
            target = 0.15
            decision = "pass" if _safe_nanmean(native_top) >= target else "warn"
            message = "Hard stress scenarios should retain at least modest held-out retrieval."
        else:
            target = 0.40
            decision = "pass" if _safe_nanmean(native_top) >= target else "warn"
            message = "Biology-present scenarios should show useful held-out retrieval."
        if failed_checks.shape[0] > max(0, native.shape[0] // 2) and decision == "pass":
            decision = "warn"
        rows.append(
            {
                "scenario": scenario,
                "n_seeds": int(native.shape[0]),
                "decision": decision,
                "native_validation_top1_mean": _safe_nanmean(native_top),
                "native_validation_top1_sd": _safe_nanstd(native_top),
                "raw_validation_top1_mean": _safe_nanmean(raw_top),
                "pca_validation_top1_mean": _safe_nanmean(pca_top),
                "native_minus_best_baseline_mean": _safe_native_minus_baseline(
                    native=native, raw=raw, pca=pca, column=top_col
                ),
                "native_dataset_leakage_mean": _safe_nanmean(
                    _series_or_nan(frame=native, column=dataset_col)
                ),
                "native_batch_leakage_mean": _safe_nanmean(
                    _series_or_nan(frame=native, column=batch_col)
                ),
                "native_all_row_minus_validation_gap_mean": _safe_nanmean(overfit_gap),
                "n_failed_checks": int(failed_checks.shape[0]),
                "target_or_warning_threshold": float(target),
                "message": message,
            }
        )
    summary = pd.DataFrame.from_records(rows)
    if summary.empty:
        return summary
    decision_order = {"fail": 0, "warn": 1, "pass": 2}
    summary["decision_rank"] = summary["decision"].map(decision_order).fillna(1).astype(int)
    return summary.sort_values(["decision_rank", "scenario"]).drop(columns=["decision_rank"])


def _safe_nanmean(values: np.ndarray) -> float:
    """Return nanmean without runtime warnings for empty arrays.

    Args:
        values: Input values to transform, compare, or encode.

    Returns:
        Floating-point value representing the output of ``np.nanmean``.
    """
    values = np.asarray(values, dtype=float)
    if values.size == 0 or np.all(np.isnan(values)):
        return float("nan")
    return float(np.nanmean(values))


def _safe_nanstd(values: np.ndarray) -> float:
    """Return nanstd without runtime warnings for empty arrays.

    Args:
        values: Input values to transform, compare, or encode.

    Returns:
        Floating-point value representing the output of ``np.nanstd``.
    """
    values = np.asarray(values, dtype=float)
    if values.size == 0 or np.all(np.isnan(values)):
        return float("nan")
    return float(np.nanstd(values))


def _safe_native_minus_baseline(
    *,
    native: pd.DataFrame,
    raw: pd.DataFrame,
    pca: pd.DataFrame,
    column: str,
) -> float:
    """Calculate mean native improvement over the best baseline by seed.

    Args:
        native: Metric value produced by CPATK-native contrastive learning.
        raw: Metric value produced in the untransformed feature space.
        pca: Metric value produced by the PCA baseline.
        column: Column name used by the operation.

    Returns:
        Floating-point value representing the output of ``np.nanmean``.
    """
    if native.empty or column not in native.columns:
        return float("nan")
    records = []
    for _, row in native.iterrows():
        seed = row.get("seed")
        native_value = pd.to_numeric(pd.Series([row.get(column)]), errors="coerce").iloc[0]
        baseline_values = []
        for frame in [raw, pca]:
            if column in frame.columns:
                block = frame.loc[frame.get("seed").eq(seed)] if "seed" in frame.columns else frame
                if not block.empty:
                    baseline_values.append(pd.to_numeric(block[column], errors="coerce").max())
        if baseline_values and np.isfinite(native_value):
            records.append(float(native_value - np.nanmax(baseline_values)))
    if not records:
        return float("nan")
    return float(np.nanmean(records))


def _series_or_nan(*, frame: pd.DataFrame, column: str) -> np.ndarray:
    """Return a numeric series as an array, or NaNs matching frame rows.

    Args:
        frame: Input table to validate, transform, or append.
        column: Column name used by the operation.

    Returns:
        NumPy array containing the calculated values.
    """
    if column not in frame.columns:
        return np.full(frame.shape[0], np.nan, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)


def run_synthetic_latent_benchmark_from_cli(
    *,
    output_dir: Path,
    scenarios: Sequence[str],
    n_compounds: int,
    n_moa_classes: int,
    n_batches: int,
    n_datasets: int,
    replicates_per_compound_dataset: int,
    n_features: int,
    n_informative_features: int,
    latent_dim: int,
    epochs: int,
    batch_size: int,
    steps_per_epoch: int,
    validation_fraction: float,
    learning_rate: float,
    temperature: float,
    hidden_dims: Sequence[int],
    dropout: float,
    cross_domain_positive_fraction: float,
    feature_dropout_fraction: float,
    gaussian_noise_std: float,
    random_state: int,
    seed_values: Optional[Sequence[int]],
    benchmark_mode: str,
    n_neighbours: int,
    threads: int,
    skip_native_contrastive: bool,
    skip_pca: bool,
    log_level: str,
) -> dict[str, pd.DataFrame]:
    """Run the synthetic benchmark using command-line compatible arguments.

    Args:
        output_dir: Directory where generated tables, plots, logs, and audit files are written.
        scenarios: Synthetic benchmark scenario names or configuration objects.
        n_compounds: Number of compounds used by the operation.
        n_moa_classes: Number of moa classes used by the operation.
        n_batches: Number of batches used by the operation.
        n_datasets: Number of datasets used by the operation.
        replicates_per_compound_dataset: Number of profiles generated for each compound within each
            dataset.
        n_features: Number of features used by the operation.
        n_informative_features: Number of informative features used by the operation.
        latent_dim: Number of dimensions in the learned latent representation.
        epochs: Maximum number of training epochs.
        batch_size: Number of profiles sampled for each optimisation mini-batch.
        steps_per_epoch: Number of sampled optimisation mini-batches used in each epoch.
        validation_fraction: Fraction of eligible rows assigned to validation.
        learning_rate: Optimizer learning rate.
        temperature: Positive temperature parameter controlling contrastive-logit scaling.
        hidden_dims: Sizes of hidden encoder layers in order from input to output.
        dropout: Dropout probability applied to hidden encoder layers.
        cross_domain_positive_fraction: Target fraction of sampled positive groups for which
            positives should span different domains when possible.
        feature_dropout_fraction: Fraction of feature entries randomly masked during contrastive
            augmentation.
        gaussian_noise_std: Standard deviation of Gaussian noise added during contrastive
            augmentation.
        random_state: Random seed used to make sampling and model fitting reproducible.
        seed_values: Values used to define or configure seed.
        benchmark_mode: Named operating mode used for benchmark.
        n_neighbours: Number of nearest neighbours to calculate or retain.
        threads: Number of CPU threads made available to supported numerical operations.
        skip_native_contrastive: Whether the native contrastive benchmark is omitted.
        skip_pca: Whether the PCA benchmark is omitted.
        log_level: Minimum logging severity emitted by the command.

    Returns:
        The same named benchmark output tables returned by ``run_synthetic_latent_benchmark`` after
        constructing configuration from CLI-compatible arguments.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(
        log_file=output_dir / "synthetic_latent_benchmark.log",
        log_level=log_level,
    )
    config = LatentBenchmarkConfig(
        output_dir=output_dir,
        scenarios=[str(item) for item in scenarios],
        n_compounds=int(n_compounds),
        n_moa_classes=int(n_moa_classes),
        n_batches=int(n_batches),
        n_datasets=int(n_datasets),
        replicates_per_compound_dataset=int(replicates_per_compound_dataset),
        n_features=int(n_features),
        n_informative_features=int(n_informative_features),
        latent_dim=int(latent_dim),
        epochs=int(epochs),
        batch_size=int(batch_size),
        steps_per_epoch=(None if int(steps_per_epoch) <= 0 else int(steps_per_epoch)),
        validation_fraction=float(validation_fraction),
        learning_rate=float(learning_rate),
        temperature=float(temperature),
        hidden_dims=[int(value) for value in hidden_dims],
        dropout=float(dropout),
        cross_domain_positive_fraction=float(cross_domain_positive_fraction),
        feature_dropout_fraction=float(feature_dropout_fraction),
        gaussian_noise_std=float(gaussian_noise_std),
        random_state=int(random_state),
        seed_values=[int(seed) for seed in (seed_values or [])],
        benchmark_mode=str(benchmark_mode),
        n_neighbours=int(n_neighbours),
        threads=int(threads),
        run_native_contrastive=not bool(skip_native_contrastive),
        run_pca=not bool(skip_pca),
    )
    write_table(
        data_frame=pd.DataFrame([asdict(config)]),
        path=output_dir / "synthetic_benchmark_configuration.tsv",
        logger=logger,
    )
    return run_synthetic_latent_benchmark(config=config, logger=logger)
