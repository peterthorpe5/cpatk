"""Profile aggregation helpers for classical and latent CPATK analyses."""

from __future__ import annotations

import logging
from typing import Optional, Sequence

import pandas as pd

from cpatk.features import infer_feature_columns, infer_metadata_columns


def aggregate_profile_table(
    *,
    data_frame: pd.DataFrame,
    group_columns: Sequence[str],
    feature_columns: Optional[Sequence[str]] = None,
    metadata_columns: Optional[Sequence[str]] = None,
    statistic: str = "median",
    minimum_rows_per_group: int = 1,
    preserve_metadata_columns: Optional[Sequence[str]] = None,
    logger: Optional[logging.Logger] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate profiles while preserving explicit replicate structure.

    Parameters
    ----------
    data_frame:
        Input profile table containing metadata and numeric measurements.
    group_columns:
        Columns defining the desired output unit, for example source, plate,
        well and compound for a replicate-preserving latent matrix.
    feature_columns:
        Optional explicit feature columns. When omitted, CPATK infers them.
    metadata_columns:
        Optional explicit metadata columns used during feature inference.
    statistic:
        ``median`` or ``mean``.
    minimum_rows_per_group:
        Minimum number of input profiles required for an output group.
    preserve_metadata_columns:
        Additional metadata columns preserved when constant within a group.
    """
    if not isinstance(data_frame, pd.DataFrame):
        raise TypeError("data_frame must be a pandas DataFrame.")
    if data_frame.empty:
        raise ValueError("data_frame is empty.")
    if statistic not in {"median", "mean"}:
        raise ValueError("statistic must be median or mean.")
    if int(minimum_rows_per_group) < 1:
        raise ValueError("minimum_rows_per_group must be at least 1.")

    valid_groups = [column for column in group_columns if column in data_frame.columns]
    missing_groups = [column for column in group_columns if column not in data_frame.columns]
    if missing_groups:
        raise ValueError(
            "Aggregation group columns are missing: " + ", ".join(missing_groups)
        )
    if not valid_groups:
        raise ValueError("At least one aggregation group column is required.")

    if feature_columns is None:
        inferred_metadata = infer_metadata_columns(
            data_frame=data_frame,
            additional_metadata_columns=list(metadata_columns or []) + valid_groups,
        )
        selected_features = infer_feature_columns(
            data_frame=data_frame,
            metadata_columns=inferred_metadata,
        )
    else:
        selected_features = [
            column for column in feature_columns if column in data_frame.columns
        ]
        missing_features = [
            column for column in feature_columns if column not in data_frame.columns
        ]
        if missing_features:
            raise ValueError(
                "Requested feature columns are missing: " + ", ".join(missing_features)
            )
    selected_features = [
        column
        for column in selected_features
        if pd.api.types.is_numeric_dtype(data_frame[column])
    ]
    if not selected_features:
        raise ValueError("No numeric feature columns are available for aggregation.")

    grouped = data_frame.groupby(valid_groups, dropna=False, sort=False)
    counts = grouped.size().rename("n_input_profiles").reset_index()
    eligible_counts = counts.loc[
        counts["n_input_profiles"] >= int(minimum_rows_per_group)
    ].copy()
    if eligible_counts.empty:
        raise ValueError(
            "No aggregation groups meet minimum_rows_per_group="
            f"{minimum_rows_per_group}."
        )

    numeric = data_frame.loc[:, valid_groups + selected_features].copy()
    for feature in selected_features:
        numeric[feature] = pd.to_numeric(numeric[feature], errors="coerce")
    if statistic == "median":
        aggregated = numeric.groupby(valid_groups, dropna=False, sort=False)[
            selected_features
        ].median()
    else:
        aggregated = numeric.groupby(valid_groups, dropna=False, sort=False)[
            selected_features
        ].mean()
    aggregated = aggregated.reset_index().merge(
        eligible_counts,
        on=valid_groups,
        how="inner",
        validate="one_to_one",
    )

    preserved = [
        column
        for column in (preserve_metadata_columns or [])
        if column in data_frame.columns and column not in valid_groups
    ]
    preservation_records: list[dict[str, object]] = []
    if preserved:
        for column in preserved:
            nunique = grouped[column].nunique(dropna=False).rename("n_unique")
            first = grouped[column].first().rename(column)
            audit = pd.concat([first, nunique], axis=1).reset_index()
            constant = audit.loc[audit["n_unique"] <= 1, valid_groups + [column]]
            aggregated = aggregated.merge(
                constant,
                on=valid_groups,
                how="left",
                validate="one_to_one",
            )
            preservation_records.append(
                {
                    "metadata_column": column,
                    "n_groups": int(audit.shape[0]),
                    "n_constant_groups": int((audit["n_unique"] <= 1).sum()),
                    "n_nonconstant_groups": int((audit["n_unique"] > 1).sum()),
                    "status": (
                        "fully_preserved"
                        if int((audit["n_unique"] > 1).sum()) == 0
                        else "partially_preserved_constant_groups_only"
                    ),
                }
            )

    aggregate_audit = pd.DataFrame.from_records(
        [
            {
                "statistic": statistic,
                "n_input_rows": int(data_frame.shape[0]),
                "n_input_features": int(len(selected_features)),
                "n_all_groups": int(counts.shape[0]),
                "n_output_groups": int(aggregated.shape[0]),
                "minimum_rows_per_group": int(minimum_rows_per_group),
                "minimum_group_size": int(eligible_counts["n_input_profiles"].min()),
                "median_group_size": float(eligible_counts["n_input_profiles"].median()),
                "maximum_group_size": int(eligible_counts["n_input_profiles"].max()),
                "group_columns": ";".join(valid_groups),
                "feature_columns": ";".join(selected_features),
                "n_preserved_metadata_columns": int(len(preserved)),
            }
        ]
    )
    if preservation_records:
        preservation_table = pd.DataFrame.from_records(preservation_records)
        aggregate_audit["metadata_preservation_warnings"] = int(
            preservation_table["n_nonconstant_groups"].sum()
        )
    else:
        aggregate_audit["metadata_preservation_warnings"] = 0

    if logger is not None:
        logger.info(
            "Aggregated %s input profiles into %s groups using %s across %s features",
            data_frame.shape[0],
            aggregated.shape[0],
            statistic,
            len(selected_features),
        )
        if preservation_records and aggregate_audit[
            "metadata_preservation_warnings"
        ].iloc[0]:
            logger.warning(
                "Some requested metadata columns varied within aggregation groups; "
                "only constant group values were retained."
            )

    return aggregated, aggregate_audit


def summarise_replicate_structure(
    *,
    data_frame: pd.DataFrame,
    positive_column: str,
    ignored_values: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Summarise whether an aggregated table supports contrastive positives."""
    if positive_column not in data_frame.columns:
        raise ValueError(f"positive_column is missing: {positive_column}")
    ignored = {
        " ".join(str(value).strip().lower().replace("_", " ").split())
        for value in (ignored_values or [])
    }
    labels = data_frame[positive_column].fillna("missing").astype(str)
    normalised = labels.map(
        lambda value: " ".join(value.strip().lower().replace("_", " ").split())
    )
    counts = labels.value_counts(dropna=False)
    records: list[dict[str, object]] = []
    for label, count in counts.items():
        normalised_label = " ".join(
            str(label).strip().lower().replace("_", " ").split()
        )
        records.append(
            {
                "positive_label": str(label),
                "normalised_positive_label": normalised_label,
                "n_profiles": int(count),
                "ignored": bool(normalised_label in ignored),
                "has_positive_pair": bool(int(count) >= 2 and normalised_label not in ignored),
            }
        )
    report = pd.DataFrame.from_records(records)
    if report.empty:
        return report
    report["n_total_profiles"] = int(data_frame.shape[0])
    report["n_distinct_labels"] = int(labels.nunique(dropna=False))
    report["n_repeated_trainable_labels"] = int(report["has_positive_pair"].sum())
    report["n_profiles_in_repeated_trainable_labels"] = int(
        report.loc[report["has_positive_pair"], "n_profiles"].sum()
    )
    report["fraction_profiles_in_repeated_trainable_labels"] = float(
        report["n_profiles_in_repeated_trainable_labels"].iloc[0]
        / max(1, data_frame.shape[0])
    )
    return report
