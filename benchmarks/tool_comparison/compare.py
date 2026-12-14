"""Matched Cell Health retrieval with a separate scaling sensitivity analysis."""

from __future__ import annotations

import hashlib
import logging
import time

import numpy as np
import pandas as pd
from copairs import compute, matching
from pycytominer import normalize

from cpatk.distances import calculate_pairwise_distance_matrix
from cpatk.plate_retrieval import blocked_retrieval

LOG = logging.getLogger(__name__)
KEYS = ["cell_line", "plate", "well", "guide", "rule"]
RULES = ("other_plate", "other_plate_different_well")
ARMS = ("cpatk", "robustize", "standardize")
IDENTITIES = ["cell_line", "plate", "well", "guide"]
METRICS = ["nearest", "min_ties", "credit", "ap"]


def native_scores(*, wells: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Run unmodified CPATK retrieval, including EMPTY statuses.

    Args:
        wells: Raw profiles from a single cell line.
        features: Alphabetised shared feature names.

    Returns:
        One row per physical well per address rule, with native CPATK scores.
    """
    names = {"plate": "Metadata_Plate", "well": "Metadata_Well"}
    rows = []
    for rule in RULES:
        result = blocked_retrieval(
            wells=wells.rename(columns=names),
            features=features,
            label="guide",
            block="Metadata_Plate",
            exclude_labels=("EMPTY",),
            exclude_same_position=rule == RULES[1],
        )
        rows.append(
            result.rename(columns={v: k for k, v in names.items()}).assign(
                cell_line=wells.cell_line.iloc[0], rule=rule
            )
        )
    return pd.concat(rows, ignore_index=True)


def pair_masks(*, meta: pd.DataFrame, n_query: int) -> dict[str, np.ndarray]:
    """Select cross-role pairs in copairs and independently confirm their membership.

    Args:
        meta: One cell line, with query rows first and reference rows last.
        n_query: Number of leading rows from the single test plate.

    Returns:
        Two Boolean query-by-reference masks sharing the same coordinates.

    Raises:
        ValueError: The physical plate split or a library candidate set is wrong.
    """
    m = meta[IDENTITIES].reset_index(drop=True).copy()
    if (
        not 0 < n_query < len(m)
        or m.cell_line.nunique() != 1
        or m.plate.iloc[:n_query].nunique() != 1
        or (m.plate.iloc[n_query:] == m.plate.iat[0]).any()
        or m.duplicated(["plate", "well"]).any()
    ):
        raise ValueError("Expected distinct physical wells and a single disjoint test plate.")
    m["sample_role"] = np.where(m.index < n_query, "test", "reference")
    any_address = np.ones((n_query, len(m) - n_query), dtype=bool)
    different = m.well.to_numpy()[:n_query, None] != m.well.to_numpy()[None, n_query:]
    masks = {}
    for rule, expected in zip(RULES, (any_address, different), strict=True):
        diff = ["sample_role"] + (["well"] if rule == RULES[1] else [])
        pairs = matching.find_pairs(dframe=m, sameby=["cell_line"], diffby=diff)
        indices = np.asarray(pairs, dtype=np.int64)
        if (
            indices.shape != (int(expected.sum()), 2)
            or (indices[:, 0] < 0).any()
            or (indices[:, 0] >= n_query).any()
            or (indices[:, 1] < n_query).any()
            or (indices[:, 1] >= len(m)).any()
        ):
            raise ValueError("copairs returned unexpected cross-plate pairs.")
        seen = np.zeros_like(expected)
        seen[indices[:, 0], indices[:, 1] - n_query] = True
        if not np.array_equal(seen, expected):
            raise ValueError("copairs and the independent address mask disagree.")
        masks[rule] = seen
    return masks


def scale_profiles(*, data: pd.DataFrame, n_query: int, arm: str) -> np.ndarray:
    """Transform a fixed feature panel using only the reference wells for fitting.

    Args:
        data: Complete finite features with positive reference IQR, test wells first.
        n_query: Number of leading wells excluded from estimating the transformation.
        arm: CPATK arithmetic audit, Pycytominer robustize or standardize.

    Returns:
        Transformed rows in their original order, including the held-out wells.

    Raises:
        ValueError: An unknown arm, missing data or a change of row identity occurs.
    """
    if (
        arm not in ARMS
        or not 0 < n_query < len(data)
        or data.empty
        or not np.isfinite(data.to_numpy()).all()
        or not data.index.is_unique
    ):
        raise ValueError("Check the arm, reference data and feature matrix.")
    x = pd.DataFrame(data.to_numpy(dtype=np.float64), columns=data.columns)
    if arm == "cpatk":
        low, mid, high = np.percentile(x.iloc[n_query:].to_numpy(), [25, 50, 75], axis=0)
        if (high <= low).any():
            raise ValueError("Reference IQR must be positive.")
        return (x.to_numpy() - mid) / (high - low)
    normalised = normalize(
        profiles=x.assign(Metadata_Reference=x.index >= n_query, Metadata_Index=x.index),
        features=list(x.columns),
        meta_features=["Metadata_Reference", "Metadata_Index"],
        samples="Metadata_Reference == True",
        method=arm,
    )
    if (
        not np.array_equal(normalised.Metadata_Index, x.index)
        or not np.isfinite(normalised[x.columns].to_numpy()).all()
    ):
        raise ValueError("Unexpected rows or non-finite values from Pycytominer.")
    return normalised[x.columns].to_numpy(dtype=np.float64)


def measure(*, values: np.ndarray, n_query: int, external: bool) -> np.ndarray:
    """Compute Euclidean rankings without a large three-dimensional cross-product.

    Args:
        values: Transformed query and reference rows.
        n_query: Number of test wells.
        external: Use copairs similarity when true, otherwise audit CPATK distances.

    Returns:
        A matrix where smaller values rank first. Library similarity is negated.
    """
    if external:
        reference = values[n_query:]
        scores = np.empty((n_query, len(reference)), dtype=float)
        for i, point in enumerate(values[:n_query]):
            scores[i] = -compute.pairwise_euclidean(
                x_sample=np.broadcast_to(point, reference.shape), y_sample=reference
            )
        return scores
    square = calculate_pairwise_distance_matrix(
        features=pd.DataFrame(values), metric="sqeuclidean", n_jobs=1
    )
    return square.to_numpy()[:n_query, n_query:]


def rank(
    *, meta: pd.DataFrame, scores: np.ndarray, allowed: np.ndarray, external: bool
) -> pd.DataFrame:
    """Score nearest matches and the ranks of all matching guides.

    Args:
        meta: Well identities ordered as queries and then references.
        scores: Query-by-reference matrix where smaller is better.
        allowed: Candidate eligibility in the same array order.
        external: Use copairs AP for the external pipeline or direct arithmetic for the audit.

    Returns:
        Candidate and positive counts, chance, first match, ties, top-one score and AP.

    Raises:
        ValueError: An invalid comparison or a query without positives is encountered.
    """
    nq, nr = scores.shape
    if (
        allowed.shape != scores.shape
        or allowed.dtype != bool
        or nq + nr != len(meta)
        or not np.isfinite(scores).all()
        or not allowed.any(axis=1).all()
    ):
        raise ValueError("A valid, finite comparison with candidates is required.")
    q = meta.iloc[:nq]
    r = meta.iloc[nq:]
    same = q.guide.to_numpy()[:, None] == r.guide.to_numpy()[None, :]
    pos = (allowed & same).sum(axis=1)
    if not pos.all():
        raise ValueError("The pinned study must have a valid positive for every query.")
    counts = allowed.sum(axis=1)
    filtered = np.where(allowed, scores, np.inf)
    order = np.argsort(filtered, axis=1, kind="stable")
    tied = filtered == filtered.min(axis=1)[:, None]
    credit = (tied & same).sum(axis=1) / tied.sum(axis=1)
    hits = np.take_along_axis(same & allowed, order, axis=1)
    if external:
        valid = np.arange(nr)[None, :] < counts[:, None]
        ap, conf = compute.ap_contiguous(rel_k_list=hits[valid].astype(np.uint8), counts=counts)
        if not np.array_equal(conf, np.column_stack((pos, counts))):
            raise ValueError("Unexpected number of positives or candidates from copairs.")
    else:
        precision = np.cumsum(hits, axis=1) / np.arange(1, nr + 1)
        ap = (precision * hits).sum(axis=1) / pos
    nearest = (r.plate.astype(str) + "/" + r.well.astype(str)).to_numpy()[order[:, 0]]
    return pd.DataFrame(
        dict(
            candidates=counts,
            positives=pos,
            chance=pos / counts,
            nearest=nearest,
            min_ties=tied.sum(axis=1),
            credit=credit,
            ap=ap,
        )
    )


def score_fold(
    *, wells: pd.DataFrame, features: list[str], plate: str
) -> tuple[pd.DataFrame, dict]:
    """Hold out a complete plate and compare three analyses on identical queries.

    Args:
        wells: Non-empty treated wells from one cell line, sorted by plate and address.
        features: Shared input columns.
        plate: Test plate identifier.

    Returns:
        Per-well comparisons under both address rules and a fold audit record.
    """
    test = wells.plate.eq(plate)
    nq = int(test.sum())
    frame = pd.concat([wells[test], wells[~test]], ignore_index=True)
    meta = frame[IDENTITIES]
    masks = pair_masks(meta=meta, n_query=nq)
    reference = frame.iloc[nq:][features]
    limits = reference.quantile([0.25, 0.75])
    retained = limits.columns[limits.iloc[1] > limits.iloc[0]].tolist()
    panel = frame[retained]
    audit = dict(
        cell_line=frame.cell_line.iat[0],
        plate=plate,
        queries=nq,
        reference_wells=len(reference),
        features=len(retained),
        reference_plates="|".join(sorted(frame.plate.iloc[nq:].unique())),
        feature_sha256=hashlib.sha256("\n".join(retained).encode()).hexdigest(),
    )
    rows = {rule: meta.iloc[:nq].copy().assign(rule=rule) for rule in RULES}
    for arm in ARMS:
        start = time.perf_counter()
        scaled = np.ascontiguousarray(scale_profiles(data=panel, n_query=nq, arm=arm))
        if arm == "cpatk":
            baseline = scaled
        if arm == "robustize":
            audit["max_abs_scale_delta"] = float(np.abs(scaled - baseline).max())
        scores = measure(values=scaled, n_query=nq, external=arm != "cpatk")
        for rule, allowed in masks.items():
            ranked = rank(meta=meta, scores=scores, allowed=allowed, external=arm != "cpatk")
            if arm == "cpatk":
                for field in ["candidates", "positives", "chance"]:
                    rows[rule][field] = ranked[field]
            for field in METRICS:
                rows[rule][f"{arm}_{field}"] = ranked[field]
        audit[f"{arm}_seconds"] = time.perf_counter() - start
    return pd.concat(rows.values(), ignore_index=True), audit


def compare(*, wells: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare native retrieval with an independent external implementation.

    Args:
        wells: Verified Cell Health input, including EMPTY wells.
        features: Ordered numeric morphology columns.

    Returns:
        Matched evidence including excluded wells, and nine reference-fold audit records.
    """
    if (
        wells[IDENTITIES].isna().any().any()
        or wells.duplicated(["plate", "well"]).any()
        or not np.isfinite(wells[features].to_numpy()).all()
    ):
        raise ValueError("This protocol requires complete, unique Cell Health profiles.")
    native, details, folds = [], [], []
    for line, group in wells.sort_values(["plate", "well"]).groupby("cell_line", sort=True):
        LOG.info("CPATK blocked retrieval on %s", line)
        native.append(native_scores(wells=group, features=features))
        treated = group.loc[group.guide != "EMPTY"]
        for plate in sorted(treated.plate.unique()):
            LOG.info("Comparing %s with %s reserved for testing", line, plate)
            scores, audit = score_fold(wells=treated, features=features, plate=plate)
            folds.append(audit)
            details.append(scores)
    df = pd.concat(native).merge(pd.concat(details), on=KEYS, how="outer", validate="one_to_one")
    active = df.status.eq("scored")
    x = df[active]
    fold_data = pd.DataFrame(folds)
    size = x.plate.map(fold_data.set_index("plate").features)
    if (
        not active.equals(df.guide.ne("EMPTY"))
        or not df.loc[~active, "status"].eq("excluded").all()
        or not df.loc[~active, "candidates"].isna().all()
        or not x.n_features.eq(size).all()
        or not x.n_candidates.eq(x.candidates).all()
        or not np.allclose(x.expected, x.chance, rtol=0, atol=1e-14)
        or not np.allclose(x.top1_credit, x.cpatk_credit, rtol=0, atol=1e-14)
    ):
        raise ValueError("Native CPATK, eligibility or its independent rank audit disagreed.")
    df["same_nearest"] = df.cpatk_nearest.eq(df.robustize_nearest).where(active)
    df["same_credit"] = df.top1_credit.eq(df.robustize_credit).where(active)
    df["ap_delta_abs"] = (df.robustize_ap - df.cpatk_ap).abs()
    df["standard_change"] = df.standardize_credit - df.top1_credit
    return df.sort_values(KEYS).reset_index(drop=True), fold_data
