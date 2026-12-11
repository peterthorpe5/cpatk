"""Assess treatment retrieval against candidate wells outside a held-out block."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


def blocked_retrieval(
    *,
    wells: pd.DataFrame,
    features: list[str],
    label: str,
    block: str,
    exclude_labels: tuple[str, ...] = (),
    exclude_same_position: bool = False,
) -> pd.DataFrame:
    """Score each well against other blocks using a candidate-fitted transformation.

    Query rows with missing identity, excluded labels, insufficient candidates or no
    measurements have an explicit status. Each scored row carries its own random
    expectation. Exact-distance ties receive fractional credit.

    Args:
        wells: One row per physical assay plate and well with raw site-median features.
        features: Explicit numeric morphology columns shared between sources.
        label: Identity to retrieve, such as a compound or guide identifier.
        block: Column that must differ between a query and every candidate.
        exclude_same_position: Exclude candidates at the same assay-well address as the query.
        exclude_labels: Labels to remove from both query and candidate roles.

    Returns:
        Query identifiers, status, usable dimension count, candidate pool size,
        same-label top-one credit and expected credit for a uniform random candidate.

    Raises:
        ValueError: A key is missing, a physical well repeats or a feature is unsuitable.
    """
    keys = ["Metadata_Plate", "Metadata_Well"]
    columns = list(dict.fromkeys([*keys, label, block]))
    if not features or len(set(features)) != len(features) or set(features) & set(columns):
        raise ValueError("Specify distinct morphology features outside the identity columns.")
    if missing := set(columns + features) - set(wells):
        raise ValueError(f"Missing retrieval columns: {sorted(missing)}")
    if wells[keys].isna().any().any() or wells.duplicated(keys).any():
        raise ValueError("Each assay plate and well must be complete and unique.")
    metadata = wells[columns].reset_index(drop=True)
    x = wells[features].to_numpy(dtype=float, na_value=np.nan, copy=True)
    x[~np.isfinite(x)] = np.nan
    labels = metadata[label].astype("string").str.strip()
    domains = metadata[block].astype("string").str.strip()
    valid = (labels.notna() & domains.notna() & labels.ne("") & domains.ne("")).fillna(False)
    excluded = labels.str.casefold().isin({v.strip().casefold() for v in exclude_labels})
    eligible = valid & ~excluded
    result = metadata.assign(
        status="missing_label_or_block",
        n_candidates=0,
        n_features=0,
        top1_credit=np.nan,
        expected=np.nan,
    )
    result.loc[excluded & valid, "status"] = "excluded"
    for domain in domains.loc[eligible].unique():
        query = np.flatnonzero((eligible & domains.eq(domain)).fillna(False))
        pool = np.flatnonzero((eligible & domains.ne(domain)).fillna(False))
        result.loc[query, "status"] = "no_candidates"
        if not len(pool):
            continue
        measured = np.isfinite(x[pool]).sum(axis=0) >= max(2, (len(pool) + 1) // 2)
        if measured.any():
            train = x[pool][:, measured]
            q1, centre, q3 = np.nanpercentile(train, [25, 50, 75], axis=0)
            scale = q3 - q1
            varying = scale > 0
        if not measured.any() or not varying.any():
            result.loc[query, "status"] = "no_usable_features"
            continue
        train = (train[:, varying] - centre[varying]) / scale[varying]
        keep = np.isfinite(train).any(axis=1)
        train = np.where(np.isfinite(train[keep]), train[keep], 0.0)
        addresses = metadata["Metadata_Well"].iloc[pool[keep]].to_numpy()
        train_labels = labels.iloc[pool[keep]].to_numpy(dtype=str)
        result.loc[query, ["n_candidates", "n_features"]] = [len(train), int(varying.sum())]
        if not len(train):
            continue
        scaled = (x[query][:, measured][:, varying] - centre[varying]) / scale[varying]
        for start in range(0, len(query), 128):
            batch = scaled[start : start + 128]
            distances = cdist(np.where(np.isfinite(batch), batch, 0.0), train, metric="sqeuclidean")
            for q, row, distance in zip(query[start : start + 128], batch, distances):
                allowed = (
                    addresses != metadata.at[q, "Metadata_Well"]
                    if exclude_same_position
                    else np.ones(len(train_labels), dtype=bool)
                )
                result.at[q, "n_candidates"] = int(allowed.sum())
                if not allowed.any():
                    result.at[q, "status"] = "no_candidates"
                    continue
                matches = train_labels[allowed] == labels.iloc[q]
                distance = distance[allowed]
                if not np.isfinite(row).any():
                    result.at[q, "status"] = "no_query_measurements"
                elif not matches.any():
                    result.at[q, "status"] = "unseen_label"
                    result.at[q, "expected"] = 0.0
                else:
                    tied = distance == distance.min()
                    result.loc[q, ["status", "top1_credit", "expected"]] = [
                        "scored",
                        float(matches[tied].mean()),
                        float(matches.mean()),
                    ]
    return result
