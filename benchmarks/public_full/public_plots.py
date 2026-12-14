"""Publication plots for the measured Cell Health comparison and the common embedding."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.decomposition import PCA

LINES = ["A549", "ES2", "HCC44"]
METHODS = ["Scaled features", "PCA", "CPATK encoder"]
COLOURS = ["#677c91", "#cf8337", "#00786d"]
RULES = ["other_plate", "other_plate_different_well"]


def project_common(*, coordinates: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Fit a common two-dimensional display to the labelled and EMPTY wells together.

    Args:
        coordinates: Identified wells from the single pooled encoder.

    Returns:
        Identified well positions and the first two explained variance fractions.
    """
    columns = [c for c in coordinates if c.startswith("latent_")]
    if len(columns) < 2 or coordinates.duplicated(["plate", "well"]).any():
        raise ValueError("Expected unique physical wells with at least two common coordinates.")
    projector = PCA(n_components=2, svd_solver="full")
    values = projector.fit_transform(coordinates[columns])
    frame = coordinates[["cell_line", "plate", "well", "guide"]].copy()
    frame[["PC1", "PC2"]] = values
    return frame, projector.explained_variance_ratio_


def plot_public(*, summary: pd.DataFrame):
    """Draw observed retrieval and candidate-frequency expectations for both address rules.

    Args:
        summary: Aggregated scores by cell line, method and candidate set.

    Returns:
        A two-panel Matplotlib figure with a shared performance axis.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4), sharey=True)
    y = np.arange(len(LINES))
    maximum = max(0.25, np.ceil(summary.retrieval.max() * 20) / 20)
    for panel, (axis, rule, title) in enumerate(
        zip(axes, RULES, ["All other-plate addresses", "Different well address"])
    ):
        sub = summary.loc[summary.candidate_set.eq(rule)]
        for i, (method, colour) in enumerate(zip(METHODS, COLOURS)):
            rows = sub.loc[sub.method.eq(method)].set_index("cell_line").loc[LINES]
            axis.barh(y + (i - 1) * 0.23, rows.retrieval, 0.20, color=colour, label=method)
        axis.axvline(rows.expected.mean(), color="#3b4249", lw=1.25, ls="--", label="Chance")
        axis.set(
            xlim=(0, maximum + 0.006), yticks=y, yticklabels=LINES, xlabel="Same-guide retrieval"
        )
        axis.set_title(f"{'AB'[panel]}   {title}", loc="left", fontweight="bold", fontsize=13)
        axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.grid(axis="x", alpha=0.17)
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.90, bottom=0.26, wspace=0.18)
    return fig


def plot_embedding(*, projected: pd.DataFrame, variance: np.ndarray):
    """Display one common projection with identical scales in three cell-line panels.

    Args:
        projected: Common projection with cell line, guide and plate identifiers.
        variance: Proportion explained by each displayed component.

    Returns:
        Matplotlib figure coloured by guide-bearing and EMPTY wells.
    """
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(10.4, 3.8))
    for axis, line in zip(axes, LINES):
        sub = projected.loc[projected.cell_line.eq(line)]
        for mask, name, colour in [
            (sub.guide.ne("EMPTY"), "Guide-bearing", "#217d83"),
            (sub.guide.eq("EMPTY"), "EMPTY", "#c27834"),
        ]:
            axis.scatter(
                sub.loc[mask, "PC1"],
                sub.loc[mask, "PC2"],
                s=8,
                alpha=0.55,
                color=colour,
                linewidths=0,
                label=name,
            )
        axis.set_title(line, loc="left", fontweight="bold", fontsize=13)
        axis.set_xlabel(f"PC1 ({variance[0]:.1%})")
        axis.grid(alpha=0.12)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"PC2 ({variance[1]:.1%})")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.89, bottom=0.25, wspace=0.16)
    return fig
