"""Reproduce the published Cell Health notebook's replicate correlations with CPATK."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from cpatk.distances import calculate_pairwise_distance_matrix

LOG = logging.getLogger(__name__)
LINE = "Metadata_cell_line"
TARGET = "Metadata_gene_name"
GUIDE = "Metadata_pert_name"
ENDPOINTS = ("Within-guide", "Between guides for one target")


def read_notebook_reference(*, path: Path) -> pd.DataFrame:
    """Read the authors' displayed fractions and null cut-offs before any recomputation.

    Args:
        path: Original saved 0.analyze-audit.ipynb notebook.

    Returns:
        One published reference per cell line and replicate definition.
    """
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    references = {}
    for cell_id, endpoint in [(13, ENDPOINTS[0]), (12, ENDPOINTS[1])]:
        text = "".join(cells[cell_id]["outputs"][0]["data"]["text/plain"])
        for line in text.splitlines():
            fields = line.split()
            if len(fields) > 2 and fields[0].isdigit():
                references[fields[1], endpoint] = float(fields[2])
    fractions = "".join(cells[14]["outputs"][0]["data"]["text/plain"])
    rows = []
    for line in fractions.splitlines():
        fields = line.split()
        if len(fields) > 3 and (fields[1], ENDPOINTS[0]) in references:
            for endpoint, col in [(ENDPOINTS[0], 3), (ENDPOINTS[1], 2)]:
                rows.append(
                    {
                        "cell_line": fields[1],
                        "endpoint": endpoint,
                        "published_fraction": float(fields[col]),
                        "published_null": references[fields[1], endpoint],
                    }
                )
    frame = pd.DataFrame(rows)
    if len(frame) != 6 or frame.duplicated(["cell_line", "endpoint"]).any():
        raise ValueError("Expected the six reference rows in the saved publication notebook.")
    return frame


def correlation_audit(*, profiles: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute the notebook's same-guide and different-guide, same-target median correlations.

    Args:
        profiles: The authors' ordered, processed matrix, including EMPTY and its annotations.

    Returns:
        Per-target medians and the numbers of contributing pairs.
    """
    keys = [LINE, TARGET, GUIDE, "Metadata_Plate", "Metadata_Well"]
    if (
        not set(keys).issubset(profiles)
        or profiles[keys].isna().any().any()
        or profiles.duplicated(["Metadata_Plate", "Metadata_Well"]).any()
    ):
        raise ValueError("Missing metadata or duplicate physical wells in the profile matrix.")
    feature_cols = [c for c in profiles if c.startswith(("Cells_", "Cytoplasm_", "Nuclei_"))]
    features = profiles[feature_cols]
    if (
        len(features) < 2
        or len(feature_cols) < 2
        or not np.isfinite(features.to_numpy()).all()
        or features.nunique(axis=1).le(1).any()
    ):
        raise ValueError("Pearson similarity requires finite, varying profiles.")
    # The order belongs to the reference protocol: each lower-triangle pair is grouped
    # by the later row's cell line and target. Cross-line non-replicates are retained.
    distance = calculate_pairwise_distance_matrix(features=features, metric="correlation", n_jobs=1)
    similarity = 1.0 - distance.to_numpy(copy=False)
    lines, targets, guides = (profiles[col].to_numpy() for col in (LINE, TARGET, GUIDE))
    rows, counts = [], []
    for (cell_line, target), indices in (
        profiles.reset_index(drop=True).groupby([LINE, TARGET]).indices.items()
    ):
        bucket = {
            key: []
            for key in ("same_guide", "other_guide", "same_target_other_guide", "other_target")
        }
        for i in indices:
            same_target = (lines[:i] == cell_line) & (targets[:i] == target)
            same_guide = same_target & (guides[:i] == guides[i])
            for name, mask in [
                ("same_guide", same_guide),
                ("other_guide", ~same_guide),
                ("same_target_other_guide", same_target & ~same_guide),
                ("other_target", ~same_target),
            ]:
                bucket[name].append(similarity[i, :i][mask])
        values = {name: np.concatenate(arrays) for name, arrays in bucket.items()}
        counts.append(
            {"cell_line": cell_line, "target": target, **{k: len(v) for k, v in values.items()}}
        )
        for endpoint, positive, negative in [
            (ENDPOINTS[0], "same_guide", "other_guide"),
            (ENDPOINTS[1], "same_target_other_guide", "other_target"),
        ]:
            rows.append(
                {
                    "cell_line": cell_line,
                    "target": target,
                    "endpoint": endpoint,
                    "n_positive_pairs": len(values[positive]),
                    "n_negative_pairs": len(values[negative]),
                    "positive_median": np.median(values[positive])
                    if len(values[positive])
                    else np.nan,
                    "negative_median": np.median(values[negative])
                    if len(values[negative])
                    else np.nan,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(counts)


def summarise(*, per_target: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Apply the authors' 95th-percentile rule and compare the six displayed outcomes.

    Args:
        per_target: Per-cell-line and target replicate/non-replicate medians.
        reference: Independently read results from the authors' saved notebook.

    Returns:
        Observed counts, fractions and numerical differences from the published display.
    """
    rows = []
    for (line, endpoint), block in per_target.groupby(["cell_line", "endpoint"]):
        threshold = block.negative_median.quantile(0.95)
        valid = block.positive_median.dropna()
        if valid.empty or pd.isna(threshold):
            raise ValueError(f"No assessable groups or null values for {line}, {endpoint}.")
        positives = int((valid > threshold).sum())
        rows.append(
            {
                "cell_line": line,
                "endpoint": endpoint,
                "strong_groups": positives,
                "tested_groups": len(valid),
                "recomputed_fraction": positives / len(valid),
                "recomputed_null": threshold,
            }
        )
    result = pd.DataFrame(rows).merge(
        reference, on=["cell_line", "endpoint"], how="outer", validate="one_to_one", indicator=True
    )
    if not result.pop("_merge").eq("both").all():
        raise ValueError("Calculated and published endpoints differ.")
    result["fraction_difference"] = result.recomputed_fraction - result.published_fraction
    result["null_difference"] = result.recomputed_null - result.published_null
    result["matches_reference_precision"] = (
        result.fraction_difference.abs() <= 5e-7 + np.finfo(float).eps
    ) & (result.null_difference.abs() <= 5e-7 + np.finfo(float).eps)
    return result


def main(*, argv: list[str] | None = None) -> None:
    """Check the pinned source files and write separate target and summary tables.

    Args:
        argv: Named command-line arguments, or None for the process arguments.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--published-notebook", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    manifest = pd.read_table(Path(__file__).with_name("way_inputs.tsv"))
    for name, path in [
        ("profiles", args.profiles),
        ("published_notebook", args.published_notebook),
    ]:
        expected = manifest.loc[manifest.role.eq(name), "sha256"].item()
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input identity mismatch for {name}: {path}")
    reference = read_notebook_reference(path=args.published_notebook)
    table = pd.read_table(args.profiles)
    LOG.info("Scoring %d wells from the published processed matrix", len(table))
    medians, counts = correlation_audit(profiles=table)
    total = int((counts.same_guide + counts.other_guide).sum())
    if total != len(table) * (len(table) - 1) // 2:
        raise ValueError("The pair count does not cover the upper or lower triangle exactly once.")
    comparison = summarise(per_target=medians, reference=reference)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    for name, frame in [
        ("way_target_medians", medians),
        ("way_pair_counts", counts),
        ("way_reproduction", comparison),
    ]:
        frame.to_csv(args.output_dir / f"{name}.tsv", sep="\t", index=False)
    if not comparison.matches_reference_precision.all():
        raise ValueError(
            "Some results differ from the original displayed precision. Inspect the TSV."
        )
    LOG.info("Matched all six reference endpoints across %d distinct profile pairs", total)


if __name__ == "__main__":
    main()
