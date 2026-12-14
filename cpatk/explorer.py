"""Build a self-contained profile explorer from one common feature space."""

from __future__ import annotations

import logging
import re
from importlib.resources import files
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from jinja2 import Environment
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from cpatk.clustering import run_kmeans

LOG = logging.getLogger(__name__)
DEFAULT_LABELS = (
    "cell_line",
    "plate",
    "well",
    "guide",
    "target",
    "Dataset",
    "Sample",
    "cpd_id",
    "cpd_type",
    "Metadata_Plate",
    "Metadata_Well",
    "Metadata_pert_name",
    "Metadata_CellLine",
    "Metadata_Donor",
)


def profile_explorer(
    *,
    table: pd.DataFrame,
    features: Optional[Sequence[str]] = None,
    labels: Sequence[str] = DEFAULT_LABELS,
    limit: int = 5000,
    clusters: int = 8,
) -> str:
    """Cluster profiles before projecting them onto two principal components for display.

    Only combine rows from one fitted coordinate system. This view never supplies a score,
    fitting statistic or class label to the predictive analysis.

    Args:
        table: Rows of one common representation, with optional annotation columns.
        features: Ordered processed measurements. Omit to use numbered latent coordinates.
        labels: Metadata fields allowed in the portable report and visible-row export.
        limit: Maximum rows sampled without replacement for both clustering and the plot.
        clusters: Upper bound on the number of descriptive k-means groups.

    Returns:
        An offline HTML fragment, or an empty string for insufficient usable variation.

    Raises:
        ValueError: Bounds are invalid or columns are ambiguous, missing or duplicated.
    """
    if limit < 3 or clusters < 2:
        raise ValueError("Use at least three rows and two clusters.")
    latent = features is None
    columns = (
        [c for c in table if re.fullmatch(r"latent_\d+", str(c))] if latent else list(features)
    )
    if (
        not table.columns.is_unique
        or len(set(columns)) != len(columns)
        or set(columns) - set(table)
    ):
        raise ValueError("Expected distinct, present feature columns and unique table headings.")
    if len(columns) < 2 or len(table) < 3:
        return ""
    fields = [c for c in dict.fromkeys(labels) if c in table and c not in columns]
    frame = table.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    valid = np.flatnonzero(np.isfinite(frame.to_numpy(dtype=float, na_value=np.nan)).all(axis=1))
    chosen = valid
    if len(valid) > limit:
        chosen = np.sort(np.random.default_rng(42).choice(valid, size=limit, replace=False))
    matrix = frame.iloc[chosen]
    if len(matrix) < 3 or matrix.drop_duplicates().shape[0] < 2:
        LOG.warning("No profile map because fewer than three complete or two distinct rows remain.")
        return ""
    k = min(clusters, len(matrix.drop_duplicates()), max(2, int(np.sqrt(len(matrix)))))
    with threadpool_limits(limits=1):
        assignment = (
            run_kmeans(features=matrix, n_clusters=k, random_state=42).cluster.to_numpy() + 1
        )
        pca = PCA(
            n_components=2,
            svd_solver="full" if len(columns) <= 64 else "randomized",
            random_state=42,
        )
        xy = pca.fit_transform(matrix)
    points = []
    meta = table.iloc[chosen][fields].astype("string").fillna("Unrecorded")
    for i, row in enumerate(chosen):
        points.append(
            [
                int(row) + 1,
                round(float(xy[i, 0]), 7),
                round(float(xy[i, 1]), 7),
                str(assignment[i]),
                *meta.iloc[i].tolist(),
            ]
        )
    payload = dict(
        fields=["Input row", "PC1", "PC2", "Cluster", *fields],
        points=points,
        variance=[f"{v:.1%}" for v in pca.explained_variance_ratio_],
    )
    assets = files("cpatk.resources")
    env = Environment(autoescape=True)
    template = env.from_string(assets.joinpath("explorer.html").read_text(encoding="utf-8"))
    LOG.info("Mapped %d of %d rows across %d dimensions.", len(points), len(table), len(columns))
    return template.render(
        data=payload,
        kind="Latent" if latent else "Well profile",
        total=f"{len(table):,}",
        n=f"{len(chosen):,}",
        sampled=len(valid) > limit,
        excluded=len(table) - len(valid),
        dimensions=len(columns),
        k=k,
        coverage=f"{sum(pca.explained_variance_ratio_):.1%}",
        css=assets.joinpath("explorer.css").read_text(encoding="utf-8"),
        js=assets.joinpath("explorer.js").read_text(encoding="utf-8"),
    )
