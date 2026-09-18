"""CPATK-native contrastive latent embedding backend.

This module implements a supervised contrastive embedding model for Cell
Painting profiles.  It is deliberately independent of the external CLIPn
package.  The goal is not to reproduce CLIPn, but to provide a defensible,
well-logged, testable latent representation for CPATK workflows.
"""

from __future__ import annotations

import copy
import logging
import math
import platform
import sys
from dataclasses import asdict, dataclass, field
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from cpatk.threading_utils import configure_torch_threads, normalise_thread_count

try:  # pragma: no cover - exercised indirectly in environments with torch
    import torch
    from torch import nn

    TORCH_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - broken torch environments
    torch = None
    nn = None
    TORCH_IMPORT_ERROR = exc


_ContrastiveModuleBase = nn.Module if nn is not None else object


@dataclass
class NativeContrastiveConfig:
    """Configuration for the CPATK-native contrastive backend."""

    latent_dim: int = 20
    hidden_dims: list[int] = field(default_factory=lambda: [512, 256])
    activation: str = "gelu"
    normalisation: str = "layernorm"
    dropout: float = 0.10
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 200
    batch_size: int = 256
    positives_per_label: int = 2
    temperature: float = 0.10
    validation_fraction: float = 0.15
    early_stopping_patience: int = 20
    early_stopping_min_delta: float = 1e-4
    eval_batches: int = 4
    steps_per_epoch: Optional[int] = None
    random_state: int = 42
    device: str = "auto"
    positive_column: str = "cpd_id"
    normalise_latent: bool = True
    encode_chunk_size: int = 32768
    n_threads: int = 1
    domain_column: Optional[str] = "Dataset"
    cross_domain_positive_fraction: float = 1.0
    feature_dropout_fraction: float = 0.0
    gaussian_noise_std: float = 0.0
    domain_aware_validation: bool = True
    heldout_positive_values: list[str] = field(default_factory=list)
    ignored_positive_values: list[str] = field(
        default_factory=lambda: ["empty", "blank", "missing", "none", "na", "nan"]
    )


@dataclass
class NativeContrastiveResult:
    """Result container returned by the native contrastive backend."""

    latent_table: pd.DataFrame
    model: object
    training_loss: pd.DataFrame
    training_summary: pd.DataFrame
    positive_label_report: pd.DataFrame
    split_report: pd.DataFrame
    split_membership: pd.DataFrame
    validation_to_train_summary: pd.DataFrame
    validation_to_train_neighbours: pd.DataFrame
    backend_status: pd.DataFrame


def require_torch_stack(*, purpose: str) -> None:
    """Raise a clear error if PyTorch is unavailable.

    Parameters
    ----------
    purpose : str
        Human-readable description used to provide a clear dependency or
        validation error.

    Returns
    -------
    None
        None.


    Raises
    ------
    ImportError
        If a required optional dependency is unavailable.
    """
    if TORCH_IMPORT_ERROR is not None or torch is None or nn is None:
        raise ImportError(
            "PyTorch could not be imported for "
            f"{purpose}. Install a CPU or CUDA PyTorch build in the CPATK "
            "environment before using --backend_module cpatk_contrastive."
        ) from TORCH_IMPORT_ERROR


def validate_native_contrastive_config(*, config: NativeContrastiveConfig) -> None:
    """Validate native contrastive configuration before allocating model resources.

    Parameters
    ----------
    config : NativeContrastiveConfig
        Native contrastive configuration to validate.

    Returns
    -------
    None
        None.


    Raises
    ------
    TypeError
        If ``config`` is not a :class:`NativeContrastiveConfig` instance.
    ValueError
        If one or more configuration values are outside their supported
        ranges or are internally inconsistent.
    """
    if not isinstance(config, NativeContrastiveConfig):
        raise TypeError("config must be a NativeContrastiveConfig instance.")
    errors: list[str] = []
    if int(config.latent_dim) < 2:
        errors.append("latent_dim must be at least 2")
    if not config.hidden_dims or any(int(value) <= 0 for value in config.hidden_dims):
        errors.append("hidden_dims must contain one or more positive integers")
    if not 0.0 <= float(config.dropout) < 1.0:
        errors.append("dropout must be in the interval [0, 1)")
    if float(config.learning_rate) <= 0:
        errors.append("learning_rate must be greater than 0")
    if float(config.weight_decay) < 0:
        errors.append("weight_decay must be non-negative")
    if int(config.epochs) < 1:
        errors.append("epochs must be at least 1")
    if int(config.batch_size) < 2:
        errors.append("batch_size must be at least 2")
    if int(config.positives_per_label) < 2:
        errors.append("positives_per_label must be at least 2")
    if int(config.positives_per_label) > int(config.batch_size):
        errors.append("positives_per_label cannot exceed batch_size")
    if float(config.temperature) <= 0:
        errors.append("temperature must be greater than 0")
    if not 0.0 <= float(config.validation_fraction) < 1.0:
        errors.append("validation_fraction must be in the interval [0, 1)")
    if int(config.early_stopping_patience) < 1:
        errors.append("early_stopping_patience must be at least 1")
    if float(config.early_stopping_min_delta) < 0:
        errors.append("early_stopping_min_delta must be non-negative")
    if int(config.eval_batches) < 1:
        errors.append("eval_batches must be at least 1")
    if config.steps_per_epoch is not None and int(config.steps_per_epoch) < 1:
        errors.append("steps_per_epoch must be None or at least 1")
    if int(config.encode_chunk_size) < 1:
        errors.append("encode_chunk_size must be at least 1")
    if int(config.n_threads) < 1:
        errors.append("n_threads must be at least 1")
    if not 0.0 <= float(config.cross_domain_positive_fraction) <= 1.0:
        errors.append("cross_domain_positive_fraction must be in [0, 1]")
    if not 0.0 <= float(config.feature_dropout_fraction) < 1.0:
        errors.append("feature_dropout_fraction must be in [0, 1)")
    if float(config.gaussian_noise_std) < 0:
        errors.append("gaussian_noise_std must be non-negative")
    if errors:
        raise ValueError(
            "Invalid native contrastive configuration: " + "; ".join(errors)
        )


def get_native_contrastive_status() -> pd.DataFrame:
    """Return a one-row status table for the native contrastive backend.

    Returns
    -------
    pd.DataFrame
        Data frame containing a one-row status table for the native contrastive backend.
    """
    available = TORCH_IMPORT_ERROR is None and torch is not None
    version = (
        str(getattr(torch, "__version__", "not_imported"))
        if torch is not None
        else "not_imported"
    )
    cuda_available = False
    cuda_count = 0
    cuda_names = ""
    if available:
        try:
            cuda_available = bool(torch.cuda.is_available())
            cuda_count = int(torch.cuda.device_count())
            cuda_names = ";".join(
                str(torch.cuda.get_device_name(index)) for index in range(cuda_count)
            )
        except Exception:
            cuda_available = False
            cuda_count = 0
            cuda_names = "unavailable"
    return pd.DataFrame.from_records(
        [
            {
                "backend_module": "cpatk_contrastive",
                "available": bool(available),
                "module_file": __file__,
                "message": (
                    "CPATK-native contrastive backend is available."
                    if available
                    else str(TORCH_IMPORT_ERROR)
                ),
                "torch_version": version,
                "torch_cuda_available": cuda_available,
                "torch_cuda_device_count": cuda_count,
                "torch_cuda_device_names": cuda_names,
                "python_version": sys.version.replace("\n", " "),
                "platform": platform.platform(),
            }
        ]
    )


class ContrastiveEncoder(_ContrastiveModuleBase):
    """Simple MLP encoder for Cell Painting contrastive learning."""

    def __init__(
        self,
        *,
        input_dim: int,
        latent_dim: int,
        hidden_dims: Sequence[int],
        activation: str = "gelu",
        dropout: float = 0.10,
        normalisation: str = "layernorm",
    ) -> None:
        """Initialise the encoder.

        Parameters
        ----------
        input_dim : int
            Number of numeric input features accepted by the encoder.
        latent_dim : int
            Number of dimensions in the learned latent representation.
        hidden_dims : Sequence[int]
            Sizes of hidden encoder layers in order from input to output.
        activation : str
            Name of the nonlinear activation function used by the encoder.
        dropout : float
            Dropout probability applied to hidden encoder layers.
        normalisation : str
            Name of the neural-network normalisation layer to use.

        Returns
        -------
        None
            None.
        """
        require_torch_stack(purpose="native contrastive encoder construction")
        super().__init__()
        layers: list[nn.Module] = []
        previous_dim = int(input_dim)
        activation_layer = _activation_layer(name=activation)
        norm_name = str(normalisation).lower()
        for hidden_dim in hidden_dims:
            hidden_dim = int(hidden_dim)
            if hidden_dim <= 0:
                continue
            layers.append(nn.Linear(previous_dim, hidden_dim))
            if norm_name == "batchnorm":
                layers.append(nn.BatchNorm1d(hidden_dim))
            elif norm_name == "layernorm":
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(copy.deepcopy(activation_layer))
            if float(dropout) > 0:
                layers.append(nn.Dropout(p=float(dropout)))
            previous_dim = hidden_dim
        layers.append(nn.Linear(previous_dim, int(latent_dim)))
        self.network = nn.Sequential(*layers)

    def forward(self, values: "torch.Tensor") -> "torch.Tensor":
        """Encode input values and L2-normalise latent vectors.

        Parameters
        ----------
        values : torch.Tensor
            Input values to transform, compare, or encode.

        Returns
        -------
        torch.Tensor
            L2-normalised latent embedding tensor with one row per input profile.
        """
        latent = self.network(values)
        return torch.nn.functional.normalize(latent, p=2, dim=1)


def _activation_layer(*, name: str) -> "nn.Module":
    """Return an activation layer from a user-facing name.

    Parameters
    ----------
    name : str
        Name identifying the requested option, component, or output.

    Returns
    -------
    nn.Module
        Object of type ``'nn.Module'`` representing the output of ``nn.GELU``.

    Raises
    ------
    ValueError
        If an argument is invalid or the inputs do not satisfy the
        requirements of the operation.
    """
    require_torch_stack(purpose="native contrastive activation construction")
    value = str(name).lower()
    if value == "relu":
        return nn.ReLU()
    if value == "elu":
        return nn.ELU()
    if value == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.1)
    if value == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported native contrastive activation: {name}")


def resolve_torch_device(*, requested: str = "auto") -> "torch.device":
    """Resolve a requested device string into a torch device.

    Parameters
    ----------
    requested : str
        User-requested option or resource value to resolve.

    Returns
    -------
    torch.device
        Object of type ``'torch.device'`` representing the device.

    Raises
    ------
    ValueError
        If an argument is invalid or the inputs do not satisfy the
        requirements of the operation.
    """
    require_torch_stack(purpose="native contrastive device resolution")
    value = str(requested or "auto").lower()
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but torch.cuda.is_available() is False.")
    return device


def supervised_contrastive_loss(
    *,
    embeddings: "torch.Tensor",
    labels: "torch.Tensor",
    temperature: float = 0.10,
) -> "torch.Tensor":
    """Calculate supervised contrastive loss for a mini-batch.

            Anchors that have no positive partner in the current mini-batch are ignored.
            A clear error is raised when the whole batch has no positive pairs, because
            such a batch cannot train a supervised contrastive objective.

    Parameters
    ----------
    embeddings : torch.Tensor
        Two-dimensional latent embedding tensor or matrix.
    labels : torch.Tensor
        One-dimensional labels aligned to the input rows.
    temperature : float
        Positive temperature parameter controlling contrastive-logit
        scaling.

    Returns
    -------
    torch.Tensor
        Scalar PyTorch tensor containing the mean supervised contrastive loss for anchors with at least one positive partner.

    Raises
    ------
    ValueError
        If an argument is invalid or the inputs do not satisfy the
        requirements of the operation.
    """
    require_torch_stack(purpose="native contrastive loss")
    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a two-dimensional tensor.")
    if labels.ndim != 1:
        raise ValueError("Labels must be a one-dimensional tensor.")
    if embeddings.shape[0] != labels.shape[0]:
        raise ValueError("Embeddings and labels must have the same row count.")
    if embeddings.shape[0] < 2:
        raise ValueError("At least two samples are required for contrastive loss.")

    labels = labels.reshape(-1, 1)
    positive_mask = torch.eq(labels, labels.T).float().to(embeddings.device)
    logits_mask = torch.ones_like(positive_mask) - torch.eye(
        positive_mask.shape[0], device=embeddings.device
    )
    positive_mask = positive_mask * logits_mask
    positives_per_anchor = positive_mask.sum(dim=1)
    valid_anchor_mask = positives_per_anchor > 0
    if not bool(valid_anchor_mask.any()):
        raise ValueError("The mini-batch contains no positive label pairs.")

    logits = torch.matmul(embeddings, embeddings.T) / max(float(temperature), 1e-8)
    logits = logits - torch.max(logits, dim=1, keepdim=True).values.detach()
    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)
    mean_log_prob_pos = (positive_mask * log_prob).sum(dim=1) / torch.clamp(
        positives_per_anchor,
        min=1.0,
    )
    return -mean_log_prob_pos[valid_anchor_mask].mean()


def combine_cleaned_matrices(
    *,
    cleaned: Mapping[str, pd.DataFrame],
    metadata: pd.DataFrame,
    config: NativeContrastiveConfig,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Combine cleaned per-dataset matrices and construct labels.

    Parameters
    ----------
    cleaned : Mapping[str, pd.DataFrame]
        Mapping of dataset names to cleaned, feature-aligned profile matrices.
    metadata : pd.DataFrame
        Metadata table aligned to the feature matrix rows.
    config : NativeContrastiveConfig
        Native contrastive configuration defining architecture, optimisation, positive-pair sampling, validation, augmentation, device, and threading settings.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]
        Tuple containing, in order, the X, the type-normalised codes, the row-aligned combined metadata, and the label report.

    Raises
    ------
    ValueError
        If an argument is invalid or the inputs do not satisfy the
        requirements of the operation.
    """
    frames = []
    meta_frames = []
    feature_counts = []
    for dataset_name, matrix in cleaned.items():
        if matrix.empty:
            continue
        matrix_frame = matrix.reset_index(drop=True).copy()
        matrix_frame.insert(0, "Dataset", str(dataset_name))
        matrix_frame.insert(1, "Sample", np.arange(matrix_frame.shape[0], dtype=int))
        frames.append(matrix_frame)
        meta = metadata.loc[metadata["Dataset"].astype(str) == str(dataset_name)].copy()
        meta = meta.sort_values("Sample").reset_index(drop=True)
        meta_frames.append(meta)
        feature_counts.append(int(matrix.shape[1]))
    if not frames:
        raise ValueError(
            "No non-empty matrices were supplied to the native contrastive backend."
        )
    if len(set(feature_counts)) != 1:
        raise ValueError(
            "All native contrastive matrices must have the same number of features."
        )

    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined_metadata = pd.concat(meta_frames, ignore_index=True, sort=False)
    combined_metadata = combined_metadata.merge(
        combined.loc[:, ["Dataset", "Sample"]],
        on=["Dataset", "Sample"],
        how="right",
    )
    feature_cols = [
        column for column in combined.columns if column not in {"Dataset", "Sample"}
    ]
    positive_column = config.positive_column
    if positive_column not in combined_metadata.columns:
        raise ValueError(
            "The configured native contrastive positive column is missing from "
            f"metadata: {positive_column}"
        )
    positive_values = combined_metadata[positive_column].fillna("missing").astype(str)
    valid_mask = positive_values.str.len() > 0
    if not bool(valid_mask.all()):
        positive_values.loc[~valid_mask] = "missing"
    ignored_values = normalise_positive_value_set(values=config.ignored_positive_values)
    codes, _ = pd.factorize(positive_values, sort=True)
    label_report = _make_positive_label_report(
        positive_values=positive_values,
        codes=codes,
        positive_column=positive_column,
        ignored_values=ignored_values,
    )
    X = combined.loc[:, feature_cols].to_numpy(dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError(
            "Native contrastive input contains non-finite values after preprocessing."
        )
    return (
        X,
        codes.astype(np.int64),
        combined_metadata.reset_index(drop=True),
        label_report,
    )


def normalise_positive_value(*, value: object) -> str:
    """Return a normalised positive-label value for control-label matching.

    Parameters
    ----------
    value : object
        Input value to validate, normalise, or transform.

    Returns
    -------
    str
        Lower-case, stripped positive-label value used for control exclusion and exact matching.
    """
    text = str(value).strip().lower()
    return " ".join(text.replace("_", " ").replace("-", " ").split())


def normalise_positive_value_set(*, values: Sequence[str] | None) -> set[str]:
    """Normalise a sequence of positive-label values for robust matching.

    Parameters
    ----------
    values : Sequence[str] | None
        Input values to transform, compare, or encode.

    Returns
    -------
    set[str]
        Normalised, lower-case set of non-empty positive-label values with duplicates removed.
    """
    if not values:
        return set()
    return {
        normalise_positive_value(value=value) for value in values if str(value).strip()
    }


def _make_positive_label_report(
    *,
    positive_values: pd.Series,
    codes: np.ndarray,
    positive_column: str,
    ignored_values: set[str] | None = None,
) -> pd.DataFrame:
    """Summarise positive-label replication for contrastive learning.

    Parameters
    ----------
    positive_values : pd.Series
        Labels treated as eligible biological positives.
    codes : np.ndarray
        Integer-encoded positive labels aligned to profile rows.
    positive_column : str
        Metadata column defining positive pairs for supervised contrastive
        learning.
    ignored_values : set[str] | None
        Label values excluded from training, holdout selection, or summary
        metrics.

    Returns
    -------
    pd.DataFrame
        Summary table describing positive-label replication for contrastive learning.
    """
    ignored_values = ignored_values or set()
    counts = positive_values.value_counts(dropna=False).rename_axis("positive_label")
    report = counts.reset_index(name="n_profiles")
    report.insert(0, "positive_column", positive_column)
    report["normalised_positive_label"] = report["positive_label"].map(
        lambda value: normalise_positive_value(value=value)
    )
    report["excluded_from_contrastive_training"] = report[
        "normalised_positive_label"
    ].isin(ignored_values)
    report["exclusion_reason"] = np.where(
        report["excluded_from_contrastive_training"],
        "ignored_control_or_empty_label",
        "",
    )
    report["usable_for_contrastive_training"] = (report["n_profiles"] >= 2) & (
        ~report["excluded_from_contrastive_training"]
    )
    report["is_singleton"] = report["n_profiles"] == 1
    report["encoded_label"] = report["positive_label"].map(
        {label: int(code) for label, code in zip(positive_values, codes)}
    )
    return report


def _select_domain_aware_validation_indices(
    *,
    indices: np.ndarray,
    domains: np.ndarray,
    n_validation: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, str]:
    """Select validation rows while retaining domain diversity in training.

    Parameters
    ----------
    indices : np.ndarray
        Integer row indices defining the profiles included in the operation.
    domains : np.ndarray
        Domain labels, such as dataset, plate, or batch, aligned to profile rows.
    n_validation : int
        Number of validation used by the operation.
    rng : np.random.Generator
        NumPy random-number generator used for reproducible sampling.

    Returns
    -------
    tuple[np.ndarray, str]
        Tuple containing, in order, the selected, and the status or reason string.
    """
    indices = np.asarray(indices, dtype=int)
    local_domains = np.asarray(domains, dtype=object)[indices]
    unique_domains = pd.unique(local_domains)
    if unique_domains.size < 2 or int(n_validation) < 2:
        shuffled = indices.copy()
        rng.shuffle(shuffled)
        return shuffled[: int(n_validation)], "random_within_label"

    domain_to_indices = {
        domain: indices[local_domains == domain].copy() for domain in unique_domains
    }
    for values in domain_to_indices.values():
        rng.shuffle(values)

    selected: list[int] = []
    # Prefer domains with at least two rows, so one can remain in training.
    eligible_domains = [
        domain for domain, values in domain_to_indices.items() if values.size >= 2
    ]
    rng.shuffle(eligible_domains)
    for domain in eligible_domains:
        if len(selected) >= min(2, int(n_validation)):
            break
        selected.append(int(domain_to_indices[domain][0]))

    # If necessary, use singleton domains. With all-singleton domains this still
    # creates domain diversity in both train and validation when enough rows exist.
    if len(selected) < min(2, int(n_validation)):
        remaining_domains = [
            domain
            for domain in unique_domains
            if not any(index in selected for index in domain_to_indices[domain])
        ]
        rng.shuffle(remaining_domains)
        for domain in remaining_domains:
            if len(selected) >= min(2, int(n_validation)):
                break
            selected.append(int(domain_to_indices[domain][0]))

    remaining_indices = np.asarray(
        [index for index in indices if int(index) not in set(selected)],
        dtype=int,
    )
    rng.shuffle(remaining_indices)
    needed = int(n_validation) - len(selected)
    if needed > 0:
        selected.extend(int(value) for value in remaining_indices[:needed])
    return np.asarray(
        selected[: int(n_validation)], dtype=int
    ), "domain_aware_within_label"


def make_stratified_validation_split(
    *,
    labels: np.ndarray,
    validation_fraction: float,
    random_state: int,
    domains: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Create a label-stratified split, preserving domain diversity when possible.

    Parameters
    ----------
    labels : np.ndarray
        One-dimensional labels aligned to the input rows.
    validation_fraction : float
        Fraction of eligible rows assigned to validation.
    random_state : int
        Random seed used to make sampling and model fitting reproducible.
    domains : Optional[np.ndarray]
        Domain labels, such as dataset, plate, or batch, aligned to profile rows.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, pd.DataFrame]
        Tuple containing, in order, the training-row mask, the validation-row mask, and the split-audit table.

    Raises
    ------
    ValueError
        If an argument is invalid or the inputs do not satisfy the
        requirements of the operation.
    """
    fraction = float(validation_fraction)
    if not 0.0 <= fraction < 1.0:
        raise ValueError("validation_fraction must be in the interval [0, 1).")
    rng = np.random.default_rng(seed=int(random_state))
    labels = np.asarray(labels, dtype=np.int64)
    if labels.ndim != 1:
        raise ValueError("labels must be a one-dimensional array.")
    if domains is not None:
        domains = np.asarray(domains, dtype=object)
        if domains.shape[0] != labels.shape[0]:
            raise ValueError("domains must have the same number of rows as labels.")
    train_mask = np.ones(labels.shape[0], dtype=bool)
    val_mask = np.zeros(labels.shape[0], dtype=bool)
    records: list[dict[str, object]] = []
    if fraction <= 0:
        records.append(
            {
                "split_status": "validation_disabled",
                "n_train": int(train_mask.sum()),
                "n_validation": 0,
                "domain_aware": bool(domains is not None),
            }
        )
        return train_mask, val_mask, pd.DataFrame.from_records(records)

    for label in np.unique(labels):
        indices = np.where(labels == label)[0]
        n_label = int(indices.shape[0])
        n_domains = int(pd.unique(domains[indices]).size) if domains is not None else 0
        if n_label < 4:
            records.append(
                {
                    "encoded_label": int(label),
                    "n_profiles": n_label,
                    "n_train": n_label,
                    "n_validation": 0,
                    "n_domains": n_domains,
                    "domain_aware": bool(domains is not None),
                    "reason": ("kept_in_train_too_few_profiles_for_validation_pairs"),
                }
            )
            continue
        n_val = int(round(n_label * fraction))
        n_val = min(max(2, n_val), n_label - 2)
        if domains is None:
            shuffled = indices.copy()
            rng.shuffle(shuffled)
            val_indices = shuffled[:n_val]
            selection_reason = "random_within_label"
        else:
            val_indices, selection_reason = _select_domain_aware_validation_indices(
                indices=indices,
                domains=domains,
                n_validation=n_val,
                rng=rng,
            )
        train_mask[val_indices] = False
        val_mask[val_indices] = True
        train_domains = (
            int(pd.unique(domains[indices[train_mask[indices]]]).size)
            if domains is not None
            else 0
        )
        validation_domains = (
            int(pd.unique(domains[val_indices]).size) if domains is not None else 0
        )
        records.append(
            {
                "encoded_label": int(label),
                "n_profiles": n_label,
                "n_train": int(n_label - n_val),
                "n_validation": int(n_val),
                "n_domains": n_domains,
                "n_train_domains": train_domains,
                "n_validation_domains": validation_domains,
                "domain_aware": bool(domains is not None),
                "reason": selection_reason,
            }
        )
    split_report = pd.DataFrame.from_records(records)
    return train_mask, val_mask, split_report


def _usable_positive_groups(
    *, labels: np.ndarray, indices: np.ndarray
) -> dict[int, np.ndarray]:
    """Return label groups with at least two rows in the supplied index pool.

    Parameters
    ----------
    labels : np.ndarray
        One-dimensional labels aligned to the input rows.
    indices : np.ndarray
        Integer row indices defining the profiles included in the operation.

    Returns
    -------
    dict[int, np.ndarray]
        Mapping from encoded label to row indices for labels represented by at least two profiles in the supplied pool.
    """
    groups = {}
    labels = np.asarray(labels, dtype=np.int64)
    indices = np.asarray(indices, dtype=int)
    for label in np.unique(labels[indices]):
        label_indices = indices[labels[indices] == label]
        if label_indices.shape[0] >= 2:
            groups[int(label)] = label_indices
    return groups


def _domain_aware_label_sample(
    *,
    label_indices: np.ndarray,
    domains: Optional[np.ndarray],
    per_label: int,
    cross_domain_positive_fraction: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, bool]:
    """Sample one positive group, preferring different domains when possible.

    Parameters
    ----------
    label_indices : np.ndarray
        Integer row indices belonging to one positive-label group.
    domains : Optional[np.ndarray]
        Domain labels, such as dataset, plate, or batch, aligned to profile rows.
    per_label : int
        Number of profiles selected from each positive-label group.
    cross_domain_positive_fraction : float
        Target fraction of sampled positive groups for which positives
        should span different domains when possible.
    rng : np.random.Generator
        NumPy random-number generator used for reproducible sampling.

    Returns
    -------
    tuple[np.ndarray, bool]
        Tuple containing, in order, the selected, and the used cross domain.

    Raises
    ------
    ValueError
        If an argument is invalid or the inputs do not satisfy the
        requirements of the operation.
    """
    label_indices = np.asarray(label_indices, dtype=int)
    if label_indices.size < 2:
        raise ValueError("At least two label indices are required.")
    if int(per_label) < 2:
        raise ValueError("per_label must be at least 2.")
    if not 0.0 <= float(cross_domain_positive_fraction) <= 1.0:
        raise ValueError("cross_domain_positive_fraction must be in [0, 1].")
    if domains is not None and np.asarray(domains).shape[0] <= int(label_indices.max()):
        raise ValueError("domains must contain an entry for every sampled index.")
    selected: list[int] = []
    used_cross_domain = False
    if domains is not None and float(cross_domain_positive_fraction) > 0:
        local_domains = np.asarray(domains, dtype=object)[label_indices]
        unique_domains = pd.unique(local_domains)
        if unique_domains.size >= 2 and rng.random() <= float(
            cross_domain_positive_fraction
        ):
            chosen_domains = rng.choice(unique_domains, size=2, replace=False)
            for domain in chosen_domains:
                candidates = label_indices[local_domains == domain]
                selected.append(int(rng.choice(candidates)))
            used_cross_domain = True
    remaining = int(per_label) - len(selected)
    if remaining > 0:
        available = np.asarray(
            [index for index in label_indices if index not in set(selected)],
            dtype=int,
        )
        if available.size == 0:
            available = label_indices
        extra = rng.choice(
            available,
            size=remaining,
            replace=remaining > available.size,
        )
        selected.extend(int(value) for value in np.asarray(extra).tolist())
    return np.asarray(selected[: int(per_label)], dtype=int), used_cross_domain


def sample_positive_batch_with_audit(
    *,
    labels: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    positives_per_label: int,
    rng: np.random.Generator,
    domains: Optional[np.ndarray] = None,
    cross_domain_positive_fraction: float = 0.0,
) -> tuple[np.ndarray, dict[str, int]]:
    """Sample a label-balanced mini-batch and return sampling diagnostics.

    Parameters
    ----------
    labels : np.ndarray
        One-dimensional labels aligned to the input rows.
    indices : np.ndarray
        Integer row indices defining the profiles included in the operation.
    batch_size : int
        Number of profiles sampled for each optimisation mini-batch.
    positives_per_label : int
        Number of profiles sampled from each positive-label group per mini-batch.
    rng : np.random.Generator
        NumPy random-number generator used for reproducible sampling.
    domains : Optional[np.ndarray]
        Domain labels, such as dataset, plate, or batch, aligned to profile rows.
    cross_domain_positive_fraction : float
        Target fraction of sampled positive groups for which positives
        should span different domains when possible.

    Returns
    -------
    tuple[np.ndarray, dict[str, int]]
        Tuple containing, in order, the type-normalised batch, and the audit table.

    Raises
    ------
    ValueError
        If an argument is invalid or the inputs do not satisfy the
        requirements of the operation.
    """
    labels = np.asarray(labels)
    indices = np.asarray(indices, dtype=int)
    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional.")
    if indices.ndim != 1 or indices.size == 0:
        raise ValueError("indices must be a non-empty one-dimensional array.")
    if np.any(indices < 0) or np.any(indices >= labels.shape[0]):
        raise ValueError("indices contain values outside the labels array.")
    if int(batch_size) < 2:
        raise ValueError("batch_size must be at least 2.")
    if int(positives_per_label) < 2:
        raise ValueError("positives_per_label must be at least 2.")
    if int(positives_per_label) > int(batch_size):
        raise ValueError("positives_per_label cannot exceed batch_size.")
    if not 0.0 <= float(cross_domain_positive_fraction) <= 1.0:
        raise ValueError("cross_domain_positive_fraction must be in [0, 1].")
    if domains is not None and np.asarray(domains).shape[0] != labels.shape[0]:
        raise ValueError("domains must have the same row count as labels.")
    groups = _usable_positive_groups(labels=labels, indices=indices)
    if not groups:
        raise ValueError(
            "No repeated positive labels are available for batch sampling."
        )
    label_values = np.asarray(sorted(groups), dtype=int)
    per_label = int(max(2, positives_per_label))
    n_labels = int(max(1, batch_size // per_label))
    replace_labels = n_labels > label_values.shape[0]
    chosen_labels = rng.choice(label_values, size=n_labels, replace=replace_labels)
    batch_parts = []
    cross_domain_groups = 0
    for label in chosen_labels:
        sampled, used_cross_domain = _domain_aware_label_sample(
            label_indices=groups[int(label)],
            domains=domains,
            per_label=per_label,
            cross_domain_positive_fraction=cross_domain_positive_fraction,
            rng=rng,
        )
        batch_parts.append(sampled)
        cross_domain_groups += int(used_cross_domain)
    batch = np.concatenate(batch_parts)
    if batch.shape[0] > int(batch_size):
        batch = batch[: int(batch_size)]
    rng.shuffle(batch)
    audit = {
        "n_labels_sampled": int(len(chosen_labels)),
        "n_cross_domain_positive_groups": int(cross_domain_groups),
        "n_batch_rows": int(batch.shape[0]),
    }
    return batch.astype(int), audit


def sample_positive_batch(
    *,
    labels: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    positives_per_label: int,
    rng: np.random.Generator,
    domains: Optional[np.ndarray] = None,
    cross_domain_positive_fraction: float = 0.0,
) -> np.ndarray:
    """Sample a mini-batch that contains label-balanced positive pairs.

    Parameters
    ----------
    labels : np.ndarray
        One-dimensional labels aligned to the input rows.
    indices : np.ndarray
        Integer row indices defining the profiles included in the operation.
    batch_size : int
        Number of profiles sampled for each optimisation mini-batch.
    positives_per_label : int
        Number of profiles sampled from each positive-label group per mini-batch.
    rng : np.random.Generator
        NumPy random-number generator used for reproducible sampling.
    domains : Optional[np.ndarray]
        Domain labels, such as dataset, plate, or batch, aligned to profile rows.
    cross_domain_positive_fraction : float
        Target fraction of sampled positive groups for which positives
        should span different domains when possible.

    Returns
    -------
    np.ndarray
        NumPy array containing the calculated values.
    """
    batch, _ = sample_positive_batch_with_audit(
        labels=labels,
        indices=indices,
        batch_size=batch_size,
        positives_per_label=positives_per_label,
        rng=rng,
        domains=domains,
        cross_domain_positive_fraction=cross_domain_positive_fraction,
    )
    return batch


def augment_contrastive_batch(
    *,
    values: "torch.Tensor",
    feature_dropout_fraction: float,
    gaussian_noise_std: float,
) -> "torch.Tensor":
    """Apply optional training-only feature dropout and Gaussian jitter.

    Parameters
    ----------
    values : torch.Tensor
        Input values to transform, compare, or encode.
    feature_dropout_fraction : float
        Fraction of feature entries randomly masked during contrastive
        augmentation.
    gaussian_noise_std : float
        Standard deviation of Gaussian noise added during contrastive
        augmentation.

    Returns
    -------
    torch.Tensor
        Augmented tensor with the same shape as ``values`` after optional feature dropout and Gaussian jitter.
    """
    require_torch_stack(purpose="contrastive batch augmentation")
    if values.ndim != 2:
        raise ValueError("values must be a two-dimensional tensor.")
    if not 0.0 <= float(feature_dropout_fraction) < 1.0:
        raise ValueError("feature_dropout_fraction must be in [0, 1).")
    if float(gaussian_noise_std) < 0:
        raise ValueError("gaussian_noise_std must be non-negative.")
    output = values
    dropout = float(feature_dropout_fraction)
    if dropout > 0:
        keep_mask = (torch.rand_like(output) >= dropout).to(output.dtype)
        output = output * keep_mask / max(1.0 - dropout, 1e-6)
    noise_std = float(gaussian_noise_std)
    if noise_std > 0:
        output = output + torch.randn_like(output) * noise_std
    return output


def expected_random_same_label_rate(
    *,
    labels: np.ndarray,
    include_mask: Optional[np.ndarray] = None,
) -> float:
    """Return leave-one-out random same-label retrieval expectation.

    Parameters
    ----------
    labels : np.ndarray
        One-dimensional labels aligned to the input rows.
    include_mask : Optional[np.ndarray]
        Optional Boolean row mask restricting the diagnostic to selected profiles; all rows are used when omitted.

    Returns
    -------
    float
        Expected leave-one-out same-label retrieval probability under random neighbour assignment, accounting for observed label frequencies.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional.")
    if include_mask is not None:
        include_mask = np.asarray(include_mask, dtype=bool)
        if include_mask.shape[0] != labels.shape[0]:
            raise ValueError("include_mask must have the same row count as labels.")
        labels = labels[include_mask]
    n_rows = int(labels.shape[0])
    if n_rows < 2:
        return float("nan")
    _, counts = np.unique(labels, return_counts=True)
    numerator = float(np.sum(counts * np.maximum(counts - 1, 0)))
    return numerator / float(n_rows * (n_rows - 1))


def chance_corrected_rate(*, observed: float, expected: float) -> tuple[float, float]:
    """Return fold enrichment and chance-adjusted retrieval rate.

    Parameters
    ----------
    observed : float
        Observed retrieval or agreement rate.
    expected : float
        Expected retrieval or agreement rate under the stated random model.

    Returns
    -------
    tuple[float, float]
        Tuple containing observed-to-expected fold enrichment and the chance-adjusted rate ``(observed - expected) / (1 - expected)``.
    """
    if not np.isfinite(observed) or not np.isfinite(expected):
        return float("nan"), float("nan")
    fold = float(observed / expected) if expected > 0 else float("inf")
    adjusted = float((observed - expected) / max(1.0 - expected, 1e-12))
    return fold, adjusted


def _cross_domain_same_label_rate(
    *,
    latent: np.ndarray,
    labels: np.ndarray,
    domains: np.ndarray,
    include_mask: Optional[np.ndarray] = None,
    n_jobs: int = 1,
) -> tuple[float, float]:
    """Evaluate same-label retrieval using candidates from other domains only.

    Parameters
    ----------
    latent : np.ndarray
        Numeric latent representation with one row per input profile.
    labels : np.ndarray
        One-dimensional labels aligned to the input rows.
    domains : np.ndarray
        Domain labels, such as dataset, plate, or batch, aligned to profile rows.
    include_mask : Optional[np.ndarray]
        Optional Boolean row mask restricting the diagnostic to selected profiles; all rows are used when omitted.
    n_jobs : int
        Number of parallel worker processes or threads used by the
        underlying estimator.

    Returns
    -------
    tuple[float, float]
        Tuple containing observed cross-domain top-1 same-label retrieval and its label-frequency-based random expectation.
    """
    try:
        from sklearn.neighbors import NearestNeighbors
    except Exception:
        return float("nan"), float("nan")
    mask = np.ones(latent.shape[0], dtype=bool)
    if include_mask is not None:
        mask &= np.asarray(include_mask, dtype=bool)
    indices = np.where(mask)[0]
    if indices.size < 2:
        return float("nan"), float("nan")
    labels = np.asarray(labels)
    domains = np.asarray(domains, dtype=object)
    observed: list[bool] = []
    expected: list[float] = []
    for domain in pd.unique(domains[indices]):
        query_indices = indices[domains[indices] == domain]
        candidate_indices = indices[domains[indices] != domain]
        if query_indices.size == 0 or candidate_indices.size == 0:
            continue
        model = NearestNeighbors(
            n_neighbors=1,
            metric="cosine",
            n_jobs=max(1, int(n_jobs)),
        )
        model.fit(latent[candidate_indices])
        _, local = model.kneighbors(latent[query_indices], return_distance=True)
        neighbours = candidate_indices[local[:, 0]]
        observed.extend((labels[query_indices] == labels[neighbours]).tolist())
        candidate_labels = labels[candidate_indices]
        candidate_counts = pd.Series(candidate_labels).value_counts()
        expected.extend(
            float(candidate_counts.get(label, 0) / candidate_indices.size)
            for label in labels[query_indices]
        )
    if not observed:
        return float("nan"), float("nan")
    return float(np.mean(observed)), float(np.mean(expected))


def calculate_validation_to_train_retrieval(
    *,
    latent: np.ndarray,
    labels: np.ndarray,
    train_mask: np.ndarray,
    validation_mask: np.ndarray,
    domains: Optional[np.ndarray] = None,
    n_neighbours: int = 5,
    n_jobs: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate held-out validation profiles against training candidates only.

    This diagnostic is stricter than all-row nearest-neighbour retrieval because
    validation profiles cannot retrieve themselves or another validation row.
    It reports top-one and mean top-k same-label retrieval, chance expectations,
    and optional domain-leakage and cross-domain retrieval statistics.

    Parameters
    ----------
    latent : np.ndarray
        Two-dimensional latent matrix with one row per profile.
    labels : np.ndarray
        Positive-label values aligned to ``latent``.
    train_mask : np.ndarray
        Boolean mask identifying profiles used for model training.
    validation_mask : np.ndarray
        Boolean mask identifying held-out validation profiles.
    domains : Optional[np.ndarray]
        Optional dataset, plate, or batch labels aligned to ``latent``.
    n_neighbours : int
        Maximum number of training neighbours retained for each validation
        profile.
    n_jobs : int
        Number of worker threads used by scikit-learn nearest-neighbour search.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        One-row summary table and a long-form validation-to-training neighbour
        table. A status row and an empty neighbour table are returned when the
        split cannot be evaluated.


    Raises
    ------
    ValueError
        If arrays are misaligned, masks overlap, or ``latent`` is not a finite
        two-dimensional matrix.
    """
    try:
        from sklearn.neighbors import NearestNeighbors
    except Exception as exc:  # pragma: no cover - core dependency failure
        raise ImportError(
            "scikit-learn is required for validation-to-training retrieval."
        ) from exc

    latent = np.asarray(latent, dtype=float)
    labels = np.asarray(labels)
    train_mask = np.asarray(train_mask, dtype=bool)
    validation_mask = np.asarray(validation_mask, dtype=bool)
    if latent.ndim != 2:
        raise ValueError("latent must be a two-dimensional matrix.")
    n_rows = latent.shape[0]
    for name, values in (
        ("labels", labels),
        ("train_mask", train_mask),
        ("validation_mask", validation_mask),
    ):
        if values.shape[0] != n_rows:
            raise ValueError(f"{name} must have the same row count as latent.")
    if np.any(train_mask & validation_mask):
        raise ValueError("train_mask and validation_mask must not overlap.")
    if not np.isfinite(latent).all():
        raise ValueError("latent contains non-finite values.")
    if domains is not None:
        domains = np.asarray(domains, dtype=object)
        if domains.shape[0] != n_rows:
            raise ValueError("domains must have the same row count as latent.")

    train_indices = np.where(train_mask)[0]
    validation_indices = np.where(validation_mask)[0]
    if train_indices.size < 1 or validation_indices.size < 1:
        status = pd.DataFrame.from_records(
            [
                {
                    "status": "not_evaluable",
                    "message": (
                        "Validation-to-training retrieval requires at least one "
                        "training and one validation profile."
                    ),
                    "n_train": int(train_indices.size),
                    "n_validation": int(validation_indices.size),
                }
            ]
        )
        return status, pd.DataFrame()

    n_top = min(max(1, int(n_neighbours)), int(train_indices.size))
    model = NearestNeighbors(
        n_neighbors=n_top,
        metric="cosine",
        n_jobs=max(1, int(n_jobs)),
    )
    model.fit(latent[train_indices])
    distances, local_indices = model.kneighbors(
        latent[validation_indices],
        return_distance=True,
    )
    candidate_counts = pd.Series(labels[train_indices]).value_counts()
    domain_counts = (
        pd.Series(domains[train_indices]).value_counts()
        if domains is not None
        else pd.Series(dtype=int)
    )
    neighbour_rows: list[dict[str, object]] = []
    top1_same_label: list[bool] = []
    topk_same_label_fraction: list[float] = []
    expected_same_label: list[float] = []
    top1_same_domain: list[bool] = []
    expected_same_domain: list[float] = []
    for query_position, query_index in enumerate(validation_indices):
        neighbours = train_indices[local_indices[query_position]]
        same_labels = labels[neighbours] == labels[query_index]
        top1_same_label.append(bool(same_labels[0]))
        topk_same_label_fraction.append(float(np.mean(same_labels)))
        expected_same_label.append(
            float(candidate_counts.get(labels[query_index], 0) / train_indices.size)
        )
        if domains is not None:
            top1_same_domain.append(
                bool(domains[neighbours[0]] == domains[query_index])
            )
            expected_same_domain.append(
                float(domain_counts.get(domains[query_index], 0) / train_indices.size)
            )
        for rank, (neighbour_index, distance) in enumerate(
            zip(neighbours, distances[query_position]),
            start=1,
        ):
            row: dict[str, object] = {
                "comparison": "validation_to_train",
                "query_index": int(query_index),
                "neighbour_index": int(neighbour_index),
                "rank": int(rank),
                "distance": float(distance),
                "query_label": labels[query_index],
                "neighbour_label": labels[neighbour_index],
                "same_label": bool(labels[query_index] == labels[neighbour_index]),
            }
            if domains is not None:
                row.update(
                    {
                        "query_domain": domains[query_index],
                        "neighbour_domain": domains[neighbour_index],
                        "same_domain": bool(
                            domains[query_index] == domains[neighbour_index]
                        ),
                    }
                )
            neighbour_rows.append(row)

    observed_top1 = float(np.mean(top1_same_label))
    observed_topk = float(np.mean(topk_same_label_fraction))
    expected_label = float(np.mean(expected_same_label))
    label_fold, label_adjusted = chance_corrected_rate(
        observed=observed_top1,
        expected=expected_label,
    )
    summary_record: dict[str, object] = {
        "status": "ok",
        "n_train": int(train_indices.size),
        "n_validation": int(validation_indices.size),
        "n_neighbours": int(n_top),
        "top1_same_positive_label_rate": observed_top1,
        "mean_topk_same_positive_label_fraction": observed_topk,
        "random_expected_same_positive_label_rate": expected_label,
        "top1_same_positive_label_fold_over_random": label_fold,
        "top1_same_positive_label_chance_adjusted_rate": label_adjusted,
    }
    if domains is not None:
        observed_domain = float(np.mean(top1_same_domain))
        expected_domain = float(np.mean(expected_same_domain))
        domain_fold, domain_adjusted = chance_corrected_rate(
            observed=observed_domain,
            expected=expected_domain,
        )
        cross_observed, cross_expected = _cross_domain_validation_to_train_rate(
            latent=latent,
            labels=labels,
            domains=domains,
            train_indices=train_indices,
            validation_indices=validation_indices,
            n_jobs=n_jobs,
        )
        cross_fold, cross_adjusted = chance_corrected_rate(
            observed=cross_observed,
            expected=cross_expected,
        )
        summary_record.update(
            {
                "top1_same_domain_rate": observed_domain,
                "random_expected_same_domain_rate": expected_domain,
                "top1_same_domain_fold_over_random": domain_fold,
                "top1_same_domain_chance_adjusted_rate": domain_adjusted,
                "cross_domain_top1_same_positive_label_rate": cross_observed,
                "cross_domain_random_expected_same_positive_label_rate": (
                    cross_expected
                ),
                "cross_domain_top1_same_positive_label_fold_over_random": (cross_fold),
                "cross_domain_top1_same_positive_label_chance_adjusted_rate": (
                    cross_adjusted
                ),
            }
        )
    return (
        pd.DataFrame.from_records([summary_record]),
        pd.DataFrame.from_records(neighbour_rows),
    )


def _cross_domain_validation_to_train_rate(
    *,
    latent: np.ndarray,
    labels: np.ndarray,
    domains: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    n_jobs: int,
) -> tuple[float, float]:
    """Calculate validation retrieval when candidates must be in another domain.

    Parameters
    ----------
    latent : np.ndarray
        Two-dimensional latent matrix.
    labels : np.ndarray
        Positive-label values aligned to ``latent``.
    domains : np.ndarray
        Domain values aligned to ``latent``.
    train_indices : np.ndarray
        Row indices available as retrieval candidates.
    validation_indices : np.ndarray
        Row indices used as held-out queries.
    n_jobs : int
        Number of worker threads used by nearest-neighbour search.

    Returns
    -------
    tuple[float, float]
        Observed top-one same-label rate and its query-specific random
        expectation. NaN values are returned if no cross-domain query has a
        training candidate.
    """
    from sklearn.neighbors import NearestNeighbors

    observed: list[bool] = []
    expected: list[float] = []
    for domain in pd.unique(domains[validation_indices]):
        query_indices = validation_indices[domains[validation_indices] == domain]
        candidate_indices = train_indices[domains[train_indices] != domain]
        if query_indices.size == 0 or candidate_indices.size == 0:
            continue
        model = NearestNeighbors(
            n_neighbors=1,
            metric="cosine",
            n_jobs=max(1, int(n_jobs)),
        )
        model.fit(latent[candidate_indices])
        _, local_indices = model.kneighbors(
            latent[query_indices],
            return_distance=True,
        )
        neighbours = candidate_indices[local_indices[:, 0]]
        observed.extend((labels[query_indices] == labels[neighbours]).tolist())
        counts = pd.Series(labels[candidate_indices]).value_counts()
        expected.extend(
            float(counts.get(label, 0) / candidate_indices.size)
            for label in labels[query_indices]
        )
    if not observed:
        return float("nan"), float("nan")
    return float(np.mean(observed)), float(np.mean(expected))


def _evaluate_sampled_loss(
    *,
    model: ContrastiveEncoder,
    X_tensor: "torch.Tensor",
    y_tensor: "torch.Tensor",
    labels_np: np.ndarray,
    indices: np.ndarray,
    config: NativeContrastiveConfig,
    rng: np.random.Generator,
    device: "torch.device",
    domains: Optional[np.ndarray] = None,
) -> float:
    """Evaluate sampled supervised contrastive loss.

    Parameters
    ----------
    model : ContrastiveEncoder
        Fitted model or encoder used for prediction or transformation.
    X_tensor : torch.Tensor
        Torch feature tensor containing profiles in rows.
    y_tensor : torch.Tensor
        Torch label tensor aligned to the feature rows.
    labels_np : np.ndarray
        NumPy label array aligned to the feature rows.
    indices : np.ndarray
        Integer row indices defining the profiles included in the operation.
    config : NativeContrastiveConfig
        Native contrastive configuration defining architecture, optimisation, positive-pair sampling, validation, augmentation, device, and threading settings.
    rng : np.random.Generator
        NumPy random-number generator used for reproducible sampling.
    device : torch.device
        Requested compute device, such as auto, cpu, or cuda.
    domains : Optional[np.ndarray]
        Domain labels, such as dataset, plate, or batch, aligned to profile rows.

    Returns
    -------
    float
        Mean supervised contrastive loss across the sampled evaluation batches, or ``NaN`` when no valid batch can be formed.
    """
    usable = _usable_positive_groups(labels=labels_np, indices=indices)
    if not usable:
        return float("nan")
    losses = []
    model.eval()
    with torch.no_grad():
        for _ in range(int(max(1, config.eval_batches))):
            batch = sample_positive_batch(
                labels=labels_np,
                indices=indices,
                batch_size=int(config.batch_size),
                positives_per_label=int(config.positives_per_label),
                rng=rng,
                domains=domains,
                cross_domain_positive_fraction=float(
                    config.cross_domain_positive_fraction
                ),
            )
            embeddings = model(X_tensor[batch].to(device))
            loss = supervised_contrastive_loss(
                embeddings=embeddings,
                labels=y_tensor[batch].to(device),
                temperature=float(config.temperature),
            )
            losses.append(float(loss.detach().cpu().item()))
    model.train()
    return float(np.nanmean(losses)) if losses else float("nan")


def _same_label_neighbour_rate(
    *,
    latent: np.ndarray,
    labels: np.ndarray,
    n_jobs: int = 1,
    include_mask: Optional[np.ndarray] = None,
) -> float:
    """Calculate nearest-neighbour same-label rate for diagnostics.

    Parameters
    ----------
    latent : np.ndarray
        Numeric latent representation with one row per input profile.
    labels : np.ndarray
        One-dimensional labels aligned to the input rows.
    n_jobs : int
        Number of parallel worker processes or threads used by the
        underlying estimator.
    include_mask : Optional[np.ndarray]
        Optional Boolean row mask restricting the diagnostic to selected profiles; all rows are used when omitted.

    Returns
    -------
    float
        Floating-point value representing the status or reason string.
    """
    if latent.shape[0] < 2:
        return float("nan")
    try:
        from sklearn.neighbors import NearestNeighbors

        if include_mask is None:
            fit_latent = latent
            fit_labels = labels
        else:
            include_mask = np.asarray(include_mask, dtype=bool)
            fit_latent = latent[include_mask]
            fit_labels = labels[include_mask]
        if fit_latent.shape[0] < 2:
            return float("nan")
        nn_model = NearestNeighbors(
            n_neighbors=2,
            metric="cosine",
            n_jobs=max(1, int(n_jobs)),
        )
        nn_model.fit(fit_latent)
        _, indices = nn_model.kneighbors(fit_latent, return_distance=True)
        neighbour_indices = indices[:, 1]
        return float(np.mean(fit_labels[neighbour_indices] == fit_labels))
    except Exception:
        return float("nan")


def encode_matrix(
    *,
    model: ContrastiveEncoder,
    X: np.ndarray,
    device: "torch.device",
    chunk_size: int,
) -> np.ndarray:
    """Encode a full matrix in row chunks.

    Parameters
    ----------
    model : ContrastiveEncoder
        Fitted model or encoder used for prediction or transformation.
    X : np.ndarray
        Numeric feature matrix with profiles in rows and features in columns.
    device : torch.device
        Requested compute device, such as auto, cpu, or cuda.
    chunk_size : int
        Number of elements used for chunk.

    Returns
    -------
    np.ndarray
        NumPy array containing the calculated values.
    """
    model.eval()
    encoded = []
    with torch.no_grad():
        for start in range(0, X.shape[0], max(1, int(chunk_size))):
            end = min(start + int(chunk_size), X.shape[0])
            batch = torch.as_tensor(X[start:end], dtype=torch.float32, device=device)
            latent = model(batch).detach().cpu().numpy()
            encoded.append(latent)
    if not encoded:
        return np.empty((0, 0), dtype=float)
    return np.concatenate(encoded, axis=0)


def fit_native_contrastive_backend(
    *,
    cleaned: Mapping[str, pd.DataFrame],
    metadata: pd.DataFrame,
    config: NativeContrastiveConfig,
    logger: Optional[logging.Logger] = None,
) -> NativeContrastiveResult:
    """Fit and project the CPATK-native contrastive backend.

    Parameters
    ----------
    cleaned : Mapping[str, pd.DataFrame]
        Mapping of dataset names to cleaned, feature-aligned profile matrices.
    metadata : pd.DataFrame
        Metadata table aligned to the feature matrix rows.
    config : NativeContrastiveConfig
        Native contrastive configuration defining architecture, optimisation, positive-pair sampling, validation, augmentation, device, and threading settings.
    logger : Optional[logging.Logger]
        Optional logger used to record progress, warnings, and diagnostic
        information.

    Returns
    -------
    NativeContrastiveResult
        Result object containing the fitted model outputs, diagnostics, and
        audit tables.


    Raises
    ------
    ValueError
        If an argument is invalid or the inputs do not satisfy the
        requirements of the operation.
    """
    require_torch_stack(purpose="CPATK-native contrastive backend")
    validate_native_contrastive_config(config=config)
    if logger is not None:
        logger.info(
            "Starting CPATK-native contrastive backend with config: %s", asdict(config)
        )
    threads = configure_torch_threads(n_threads=config.n_threads, logger=logger)
    config.n_threads = normalise_thread_count(value=threads, default=1)
    _set_reproducible_seeds(seed=int(config.random_state))
    device = resolve_torch_device(requested=config.device)
    X, labels, metadata_aligned, label_report = combine_cleaned_matrices(
        cleaned=cleaned,
        metadata=metadata,
        config=config,
    )
    usable_mask = label_report["usable_for_contrastive_training"].astype(bool)
    usable_label_count = int(usable_mask.sum())
    usable_profile_count = int(label_report.loc[usable_mask, "n_profiles"].sum())
    if usable_label_count < 1:
        raise ValueError(
            "CPATK-native contrastive learning needs at least one positive label "
            "with two or more profiles. Use a less granular positive column or run PCA."
        )
    if usable_profile_count < 2:
        raise ValueError(
            "Fewer than two profiles are available for contrastive training."
        )

    positive_strings = (
        metadata_aligned[str(config.positive_column)]
        .fillna("missing")
        .astype(str)
        .to_numpy()
    )
    ignored_values = normalise_positive_value_set(values=config.ignored_positive_values)
    ignored_mask = np.asarray(
        [
            normalise_positive_value(value=value) in ignored_values
            for value in positive_strings
        ],
        dtype=bool,
    )
    eligible_training_mask = ~ignored_mask
    domain_values: Optional[np.ndarray] = None
    if config.domain_column and str(config.domain_column) in metadata_aligned.columns:
        domain_values = (
            metadata_aligned[str(config.domain_column)]
            .fillna("missing")
            .astype(str)
            .to_numpy()
        )
    elif config.domain_column and logger is not None:
        logger.warning(
            "Configured contrastive domain column '%s' is unavailable; domain-aware sampling is disabled.",
            config.domain_column,
        )
    heldout_values = {
        str(value) for value in getattr(config, "heldout_positive_values", [])
    }
    if logger is not None and int(ignored_mask.sum()) > 0:
        logger.info(
            "Excluding %d profiles from supervised contrastive training because their %s value is configured as ignored/control-like.",
            int(ignored_mask.sum()),
            str(config.positive_column),
        )
    if heldout_values:
        if str(config.positive_column) not in metadata_aligned.columns:
            raise ValueError(
                "The configured positive column is missing from aligned metadata: "
                f"{config.positive_column}"
            )
        holdout_mask = np.asarray(
            [value in heldout_values for value in positive_strings],
            dtype=bool,
        )
        eligible_training_mask = eligible_training_mask & (~holdout_mask)
        if int(eligible_training_mask.sum()) < 2:
            raise ValueError(
                "Compound-holdout native contrastive training left fewer than two "
                "training profiles. Reduce the holdout fraction."
            )

    if bool(eligible_training_mask.all()):
        train_mask, val_mask, split_report = make_stratified_validation_split(
            labels=labels,
            validation_fraction=float(config.validation_fraction),
            random_state=int(config.random_state),
            domains=(domain_values if bool(config.domain_aware_validation) else None),
        )
    else:
        eligible_indices = np.where(eligible_training_mask)[0]
        local_train_mask, local_val_mask, local_split_report = (
            make_stratified_validation_split(
                labels=labels[eligible_indices],
                validation_fraction=float(config.validation_fraction),
                random_state=int(config.random_state),
                domains=(
                    domain_values[eligible_indices]
                    if bool(config.domain_aware_validation)
                    and domain_values is not None
                    else None
                ),
            )
        )
        train_mask = np.zeros(labels.shape[0], dtype=bool)
        val_mask = np.zeros(labels.shape[0], dtype=bool)
        train_mask[eligible_indices[local_train_mask]] = True
        val_mask[eligible_indices[local_val_mask]] = True
        split_report = local_split_report.copy()
        split_report.insert(
            0, "heldout_positive_values", ";".join(sorted(heldout_values))
        )
        split_report.insert(
            1, "ignored_positive_values", ";".join(sorted(ignored_values))
        )
        split_report.insert(
            2, "n_profiles_excluded_ignored_positive_values", int(ignored_mask.sum())
        )
        split_report.insert(
            3, "n_profiles_excluded_from_training", int((~eligible_training_mask).sum())
        )
    if bool(eligible_training_mask.all()):
        split_report.insert(
            0, "ignored_positive_values", ";".join(sorted(ignored_values))
        )
        split_report.insert(
            1, "n_profiles_excluded_ignored_positive_values", int(ignored_mask.sum())
        )
        split_report.insert(
            2, "n_profiles_excluded_from_training", int((~eligible_training_mask).sum())
        )
    split_membership = metadata_aligned.copy().reset_index(drop=True)
    split_membership.insert(0, "row_index", np.arange(labels.shape[0], dtype=int))
    split_membership["contrastive_split"] = "excluded"
    split_membership.loc[train_mask, "contrastive_split"] = "train"
    split_membership.loc[val_mask, "contrastive_split"] = "validation"
    split_membership.loc[ignored_mask, "contrastive_split"] = "ignored_control"
    if heldout_values:
        holdout_membership_mask = np.asarray(
            [value in heldout_values for value in positive_strings],
            dtype=bool,
        )
        split_membership.loc[holdout_membership_mask, "contrastive_split"] = (
            "heldout_positive_value"
        )
    split_membership["encoded_positive_label"] = labels.astype(int)
    split_membership["eligible_for_training"] = eligible_training_mask.astype(bool)

    train_indices = np.where(train_mask)[0]
    val_indices = np.where(val_mask)[0]
    if not _usable_positive_groups(labels=labels, indices=train_indices):
        raise ValueError(
            "The training split contains no repeated positive labels. Reduce the "
            "validation fraction or use a less granular positive column."
        )
    validation_has_pairs = bool(
        _usable_positive_groups(labels=labels, indices=val_indices)
    )
    if logger is not None and not validation_has_pairs:
        logger.warning(
            "Native contrastive validation split has no repeated positive labels; "
            "early stopping will monitor sampled training loss."
        )

    X_tensor = torch.as_tensor(X, dtype=torch.float32)
    y_tensor = torch.as_tensor(labels, dtype=torch.long)
    model = ContrastiveEncoder(
        input_dim=int(X.shape[1]),
        latent_dim=int(config.latent_dim),
        hidden_dims=list(config.hidden_dims),
        activation=str(config.activation),
        dropout=float(config.dropout),
        normalisation=str(config.normalisation),
    ).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )
    rng = np.random.default_rng(seed=int(config.random_state))
    best_state = copy.deepcopy(model.state_dict())
    best_monitor = math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    records = []
    stopping_reason = "completed_max_epochs"
    monitor_name = "validation_loss" if validation_has_pairs else "train_loss"

    if config.steps_per_epoch is None or int(config.steps_per_epoch) <= 0:
        steps_per_epoch = int(
            max(1, math.ceil(train_indices.shape[0] / max(1, int(config.batch_size))))
        )
    else:
        steps_per_epoch = int(config.steps_per_epoch)
    if logger is not None:
        logger.info(
            "Native contrastive training will use %d sampled mini-batches per epoch.",
            steps_per_epoch,
        )

    for epoch in range(1, int(max(1, config.epochs)) + 1):
        step_losses = []
        sampled_rows = 0
        cross_domain_positive_groups = 0
        sampled_positive_groups = 0
        model.train()
        for _step in range(steps_per_epoch):
            batch_indices, batch_audit = sample_positive_batch_with_audit(
                labels=labels,
                indices=train_indices,
                batch_size=int(config.batch_size),
                positives_per_label=int(config.positives_per_label),
                rng=rng,
                domains=domain_values,
                cross_domain_positive_fraction=float(
                    config.cross_domain_positive_fraction
                ),
            )
            optimiser.zero_grad(set_to_none=True)
            batch_values = X_tensor[batch_indices].to(device)
            batch_values = augment_contrastive_batch(
                values=batch_values,
                feature_dropout_fraction=float(config.feature_dropout_fraction),
                gaussian_noise_std=float(config.gaussian_noise_std),
            )
            embeddings = model(batch_values)
            loss = supervised_contrastive_loss(
                embeddings=embeddings,
                labels=y_tensor[batch_indices].to(device),
                temperature=float(config.temperature),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimiser.step()
            step_losses.append(float(loss.detach().cpu().item()))
            sampled_rows += int(batch_indices.shape[0])
            cross_domain_positive_groups += int(
                batch_audit["n_cross_domain_positive_groups"]
            )
            sampled_positive_groups += int(batch_audit["n_labels_sampled"])
        train_loss = float(np.nanmean(step_losses)) if step_losses else float("nan")
        train_loss_min = float(np.nanmin(step_losses)) if step_losses else float("nan")
        train_loss_max = float(np.nanmax(step_losses)) if step_losses else float("nan")
        validation_loss = _evaluate_sampled_loss(
            model=model,
            X_tensor=X_tensor,
            y_tensor=y_tensor,
            labels_np=labels,
            indices=val_indices if validation_has_pairs else train_indices,
            config=config,
            rng=rng,
            device=device,
            domains=domain_values,
        )
        monitor_loss = validation_loss if validation_has_pairs else train_loss
        if np.isfinite(monitor_loss) and (best_monitor - monitor_loss) > float(
            config.early_stopping_min_delta
        ):
            best_monitor = float(monitor_loss)
            best_epoch = int(epoch)
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        records.append(
            {
                "epoch": int(epoch),
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "monitor_loss": monitor_loss,
                "monitor_name": monitor_name,
                "batch_size": int(config.batch_size),
                "n_train_steps": int(steps_per_epoch),
                "n_training_examples_sampled": int(sampled_rows),
                "train_loss_min": train_loss_min,
                "train_loss_max": train_loss_max,
                "learning_rate": float(config.learning_rate),
                "temperature": float(config.temperature),
                "n_sampled_positive_groups": int(sampled_positive_groups),
                "n_cross_domain_positive_groups": int(cross_domain_positive_groups),
                "fraction_cross_domain_positive_groups": float(
                    cross_domain_positive_groups / max(1, sampled_positive_groups)
                ),
            }
        )
        if logger is not None and (epoch == 1 or epoch % 10 == 0):
            logger.info(
                "Native contrastive epoch %d/%d: train_loss=%.5f, %s=%.5f",
                epoch,
                int(config.epochs),
                train_loss,
                monitor_name,
                monitor_loss,
            )
        if epochs_without_improvement >= int(max(1, config.early_stopping_patience)):
            stopping_reason = "early_stopping_monitor_plateau"
            break
    model.load_state_dict(best_state)
    latent = encode_matrix(
        model=model,
        X=X,
        device=device,
        chunk_size=int(config.encode_chunk_size),
    )
    if config.normalise_latent:
        latent = _normalise_numpy_rows(values=latent)
    latent_cols = [f"latent_{idx + 1}" for idx in range(latent.shape[1])]
    latent_table = pd.DataFrame(latent, columns=latent_cols)
    latent_table.insert(0, "Dataset", metadata_aligned["Dataset"].to_numpy())
    latent_table.insert(1, "Sample", metadata_aligned["Sample"].to_numpy())
    for column in metadata_aligned.columns:
        if column not in latent_table.columns:
            latent_table[column] = metadata_aligned[column].to_numpy()

    nn_rate = _same_label_neighbour_rate(
        latent=latent,
        labels=labels,
        n_jobs=int(config.n_threads),
    )
    trainable_nn_rate = _same_label_neighbour_rate(
        latent=latent,
        labels=labels,
        n_jobs=int(config.n_threads),
        include_mask=~ignored_mask,
    )
    random_nn_rate = expected_random_same_label_rate(labels=labels)
    trainable_random_nn_rate = expected_random_same_label_rate(
        labels=labels,
        include_mask=~ignored_mask,
    )
    nn_fold, nn_adjusted = chance_corrected_rate(
        observed=nn_rate,
        expected=random_nn_rate,
    )
    trainable_fold, trainable_adjusted = chance_corrected_rate(
        observed=trainable_nn_rate,
        expected=trainable_random_nn_rate,
    )
    cross_domain_rate = float("nan")
    cross_domain_expected = float("nan")
    cross_domain_fold = float("nan")
    cross_domain_adjusted = float("nan")
    if domain_values is not None:
        cross_domain_rate, cross_domain_expected = _cross_domain_same_label_rate(
            latent=latent,
            labels=labels,
            domains=domain_values,
            include_mask=~ignored_mask,
            n_jobs=int(config.n_threads),
        )
        cross_domain_fold, cross_domain_adjusted = chance_corrected_rate(
            observed=cross_domain_rate,
            expected=cross_domain_expected,
        )
    validation_to_train_summary, validation_to_train_neighbours = (
        calculate_validation_to_train_retrieval(
            latent=latent,
            labels=labels,
            train_mask=train_mask,
            validation_mask=val_mask,
            domains=domain_values,
            n_neighbours=5,
            n_jobs=int(config.n_threads),
        )
    )
    loss_table = pd.DataFrame.from_records(records)
    summary = pd.DataFrame.from_records(
        [
            {
                "backend": "cpatk_contrastive",
                "training_policy": "supervised_contrastive_with_validation_early_stopping",
                "positive_column": str(config.positive_column),
                "n_profiles": int(X.shape[0]),
                "n_features": int(X.shape[1]),
                "n_positive_labels": int(label_report.shape[0]),
                "n_repeated_positive_labels": usable_label_count,
                "n_profiles_in_repeated_positive_labels": usable_profile_count,
                "n_profiles_excluded_from_training_holdout": int(
                    (~eligible_training_mask).sum()
                ),
                "n_profiles_excluded_ignored_positive_values": int(ignored_mask.sum()),
                "ignored_positive_values": ";".join(sorted(ignored_values)),
                "n_heldout_positive_values": int(len(heldout_values)),
                "latent_dim": int(config.latent_dim),
                "hidden_dims": ";".join(map(str, config.hidden_dims)),
                "activation": str(config.activation),
                "normalisation": str(config.normalisation),
                "dropout": float(config.dropout),
                "batch_size": int(config.batch_size),
                "steps_per_epoch": int(steps_per_epoch),
                "positives_per_label": int(config.positives_per_label),
                "temperature": float(config.temperature),
                "requested_epochs": int(config.epochs),
                "epochs_completed": int(loss_table.shape[0]),
                "best_epoch": int(best_epoch),
                "best_monitor_loss": float(best_monitor)
                if np.isfinite(best_monitor)
                else np.nan,
                "monitor_name": monitor_name,
                "stopping_reason": stopping_reason,
                "validation_fraction": float(config.validation_fraction),
                "validation_has_positive_pairs": validation_has_pairs,
                "nearest_neighbour_same_positive_label_rate": nn_rate,
                "nearest_neighbour_random_expected_same_positive_label_rate": random_nn_rate,
                "nearest_neighbour_same_positive_label_fold_over_random": nn_fold,
                "nearest_neighbour_same_positive_label_chance_adjusted_rate": nn_adjusted,
                "nearest_neighbour_same_trainable_positive_label_rate": trainable_nn_rate,
                "nearest_neighbour_random_expected_same_trainable_positive_label_rate": trainable_random_nn_rate,
                "nearest_neighbour_same_trainable_positive_label_fold_over_random": trainable_fold,
                "nearest_neighbour_same_trainable_positive_label_chance_adjusted_rate": trainable_adjusted,
                "cross_domain_nearest_neighbour_same_trainable_positive_label_rate": cross_domain_rate,
                "cross_domain_random_expected_same_trainable_positive_label_rate": cross_domain_expected,
                "cross_domain_same_trainable_positive_label_fold_over_random": cross_domain_fold,
                "cross_domain_same_trainable_positive_label_chance_adjusted_rate": cross_domain_adjusted,
                "domain_column": str(config.domain_column or ""),
                "cross_domain_positive_fraction": float(
                    config.cross_domain_positive_fraction
                ),
                "feature_dropout_fraction": float(config.feature_dropout_fraction),
                "gaussian_noise_std": float(config.gaussian_noise_std),
                "domain_aware_validation": bool(config.domain_aware_validation),
                "device": str(device),
                "n_threads": int(config.n_threads),
                "torch_version": str(torch.__version__),
            }
        ]
    )
    if not validation_to_train_summary.empty:
        for column, value in validation_to_train_summary.iloc[0].items():
            if column in {"status", "message"}:
                continue
            summary[f"validation_to_train_{column}"] = value
    if logger is not None:
        logger.info(
            "CPATK-native contrastive backend complete: %s",
            summary.to_dict(orient="records"),
        )
    return NativeContrastiveResult(
        latent_table=latent_table,
        model=model,
        training_loss=loss_table,
        training_summary=summary,
        positive_label_report=label_report,
        split_report=split_report,
        split_membership=split_membership,
        validation_to_train_summary=validation_to_train_summary,
        validation_to_train_neighbours=validation_to_train_neighbours,
        backend_status=get_native_contrastive_status(),
    )


def _normalise_numpy_rows(*, values: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2-normalise a NumPy matrix.

    Parameters
    ----------
    values : np.ndarray
        Input values to transform, compare, or encode.
    eps : float
        Small positive constant used to prevent unstable numerical operations.

    Returns
    -------
    np.ndarray
        NumPy array containing the calculated values.
    """
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return values / norms


def _set_reproducible_seeds(*, seed: int) -> None:
    """Set NumPy and torch seeds for reproducibility.

    Parameters
    ----------
    seed : int
        Random seed used to make stochastic behaviour reproducible.

    Returns
    -------
    None
        None.
    """
    require_torch_stack(purpose="native contrastive reproducibility")
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
