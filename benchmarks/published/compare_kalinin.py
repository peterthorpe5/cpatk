"""Recompute Cell Health Fig. 3A guide retrieval using CPATK distances and copairs."""

from __future__ import annotations

import argparse
import itertools
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from copairs import map as copairs_map
from scipy.stats import combine_pvalues

from cpatk.distances import calculate_pairwise_distance_matrix

LOG = logging.getLogger(__name__)
PLATE = "Metadata_Plate"
WELL = "Metadata_Well"
GUIDE = "Metadata_pert_name"
TARGET = "Metadata_gene_name"
LINE = "Metadata_cell_line"
CONTROL = "Metadata_control_index"
RULES = {
    "different plate, different well": ([], [PLATE, WELL]),
    "different plate, same well": ([WELL], [PLATE]),
    "same plate, different well": ([PLATE], [WELL]),
}
SCHEMES = {
    "Standardisation": "cell_health_profiles_merged_standardized_featureselected.tsv.gz",
    "Median/MAD": "cell_health_profiles_merged_wholeplate_normalized_featureselected.tsv.gz",
}
CELLS = ("A549", "ES2", "HCC44")


def eligible_profiles(*, profiles: pd.DataFrame, cell_line: str) -> pd.DataFrame:
    """Select six-replicate guides and the study's cutting-control wells.

    Args:
        profiles: The authors' preprocessed profiles with physical well metadata.
        cell_line: Cell line to score.

    Returns:
        Ordered, indexed data with distinct identifiers for each control well.
    """
    keys = [LINE, GUIDE, TARGET, PLATE, WELL]
    if not set(keys) <= set(profiles) or profiles[keys].isna().any().any():
        raise ValueError("Incomplete Cell Health identifiers.")
    if profiles.duplicated([PLATE, WELL]).any():
        raise ValueError("Duplicate physical wells.")
    controls = profiles.loc[profiles[TARGET].isin(["Chr2", "Luc", "LacZ"]), GUIDE].unique()
    line = profiles.loc[profiles[LINE].eq(cell_line)]
    counts = line[GUIDE].value_counts()
    keep = line[GUIDE].isin(counts.index[counts.eq(6)]) | line[GUIDE].isin(controls)
    chosen = line.loc[keep].copy().reset_index(drop=True)
    is_control = chosen[GUIDE].isin(controls)
    if not is_control.any() or is_control.all():
        raise ValueError(f"No usable guide/control comparison in {cell_line}.")
    chosen[CONTROL] = np.where(is_control, chosen.index, -1)
    return chosen


def score_ranks(*, metadata: pd.DataFrame, distances: np.ndarray, rule: str) -> pd.DataFrame:
    """Rank each guide's single eligible replicate against cutting controls.

    Args:
        metadata: Two plates from one line in the order of the distance matrix.
        distances: Square cosine-distance matrix for those wells.
        rule: Published plate/address rule for the positive replicate.

    Returns:
        Per-query rank, AP, candidate counts and exact negative distance ties.
    """
    if rule not in RULES or distances.shape != (len(metadata), len(metadata)):
        raise ValueError("Unknown pairing rule or incompatible distance matrix.")
    if not np.isfinite(distances).all():
        raise ValueError("Non-finite profile distances.")
    same, different = RULES[rule]
    query = np.flatnonzero(metadata[CONTROL].to_numpy() < 0)
    control = np.flatnonzero(metadata[CONTROL].to_numpy() >= 0)
    if not len(control) or not len(query):
        raise ValueError("The candidate pool needs at least one control and one guide.")
    fields = {key: metadata[key].to_numpy() for key in (GUIDE, PLATE, WELL)}
    records = []
    for i in query:
        mask = (fields[GUIDE] == fields[GUIDE][i]) & (metadata[CONTROL].to_numpy() < 0)
        mask[i] = False
        for key in same:
            mask &= fields[key] == fields[key][i]
        for key in different:
            mask &= fields[key] != fields[key][i]
        positive = np.flatnonzero(mask)
        if len(positive) != 1:
            raise ValueError(
                f"Expected one positive replicate under {rule}, found {len(positive)}."
            )
        positive_distance = distances[i, positive[0]]
        negatives = distances[i, control]
        rank = 1 + int((negatives < positive_distance).sum())
        records.append(
            (i, 1, len(control) + 1, rank, 1.0 / rank, int((negatives == positive_distance).sum()))
        )
    scores = pd.DataFrame.from_records(
        records,
        columns=[
            "query_row",
            "n_pos_pairs",
            "n_total_pairs",
            "rank",
            "average_precision",
            "tied_controls",
        ],
    ).set_index("query_row")
    return metadata.reset_index(drop=True).loc[scores.index, [GUIDE, PLATE, WELL]].join(scores)


def score_pair(
    *, data: pd.DataFrame, cache_dir: Path, workers: int, null_size: int = 1_000_000
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare two implementations of well AP and apply the reference significance procedure.

    Args:
        data: Eligible wells on one physical plate pair.
        cache_dir: Location of random rank draws used by copairs.
        workers: Threads for the guide-level null calculation.
        null_size: Draws per null configuration. The published setting is one million.

    Returns:
        Individual well ranks checked against copairs and guide-level statistics.
    """
    metadata = data.filter(regex="^Metadata_").reset_index(drop=True)
    features = data.loc[:, ~data.columns.str.startswith("Metadata")].reset_index(drop=True)
    if metadata[PLATE].nunique() != 2 or metadata[LINE].nunique() != 1:
        raise ValueError("Exactly two plates from one cell line are required.")
    if features.empty or not np.isfinite(features.to_numpy()).all():
        raise ValueError("Missing or non-finite feature matrix.")
    matrix = calculate_pairwise_distance_matrix(features=features, metric="cosine", n_jobs=1)
    wells, guides = [], []
    for rule, (same, different) in RULES.items():
        ranked = score_ranks(metadata=metadata, distances=matrix.to_numpy(copy=False), rule=rule)
        reference = copairs_map.average_precision(
            meta=metadata,
            feats=features.to_numpy(),
            pos_sameby=[GUIDE, CONTROL, *same],
            pos_diffby=different,
            neg_sameby=[],
            neg_diffby=[GUIDE, CONTROL],
        ).dropna(subset=["average_precision"])
        if not ranked.index.equals(reference.index):
            raise ValueError("CPATK and copairs selected different query wells.")
        for key in ["n_pos_pairs", "n_total_pairs"]:
            if not np.array_equal(ranked[key], reference[key]):
                raise ValueError(f"Different pair counts for {key}.")
        ranked["copairs_ap"] = reference["average_precision"]
        if not np.allclose(ranked.average_precision, ranked.copairs_ap, atol=1e-12, rtol=0):
            raise ValueError("At least one CPATK rank disagrees with copairs AP.")
        stats = copairs_map.mean_average_precision(
            ap_scores=ranked,
            sameby=[GUIDE],
            null_size=null_size,
            threshold=0.05,
            seed=0,
            max_workers=workers,
            cache_dir=cache_dir,
        )
        wells.append(ranked.assign(rule=rule))
        guides.append(stats[[GUIDE, "mean_average_precision", "p_value"]].assign(rule=rule))
    return pd.concat(wells, ignore_index=True), pd.concat(guides, ignore_index=True)


def summarise(*, pairs: pd.DataFrame, published: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Combine three plate-pair probabilities and compare the printed guide percentages.

    Args:
        pairs: Per-guide mAP and raw probability on each plate pair.
        published: The eighteen percentages transcribed from the publication figure.

    Returns:
        Guide-level results and matched publication/recomputed rows.
    """
    keys = ["normalisation", "cell_line", "rule"]
    groups = pairs.groupby([*keys, GUIDE], sort=True)
    if not groups.plate_pair.nunique().eq(3).all() or not groups.size().eq(3).all():
        raise ValueError("Each guide must have exactly three distinct plate comparisons.")
    guides = groups.agg(
        mean_ap=("mean_average_precision", "mean"),
        combined_p=("p_value", lambda values: combine_pvalues(values, method="stouffer").pvalue),
    ).reset_index()
    guides["retrieved"] = guides.combined_p.lt(0.05)
    summary = (
        guides.groupby(keys)
        .retrieved.agg(["size", "sum"])
        .reset_index()
        .rename(columns={"size": "tested_guides", "sum": "retrieved_guides"})
    )
    summary["recomputed_percent"] = 100.0 * summary.retrieved_guides / summary.tested_guides
    out = summary.merge(published, on=keys, how="outer", validate="one_to_one", indicator=True)
    if not out.pop("_merge").eq("both").all():
        raise ValueError("Published and recomputed comparison cells differ.")
    out["difference_pp"] = out.recomputed_percent - out.published_percent
    return guides, out


def main(*, argv: list[str] | None = None) -> None:
    """Write query, guide and published-reference tables using named arguments.

    Args:
        argv: Named command-line arguments or None for the process arguments.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    logging.getLogger("copairs").setLevel(logging.WARNING)
    published = pd.read_table(Path(__file__).with_name("kalinin_figure3a.tsv"))
    all_wells, all_pairs = [], []
    for scheme, filename in SCHEMES.items():
        profiles = pd.read_table(args.profiles_dir / filename)
        for cell_line in CELLS:
            eligible = eligible_profiles(profiles=profiles, cell_line=cell_line)
            for plates in itertools.combinations(eligible[PLATE].unique(), 2):
                tag = dict(normalisation=scheme, cell_line=cell_line, plate_pair="/".join(plates))
                LOG.info("Scoring %s %s %s", scheme, cell_line, plates)
                selected = eligible.loc[eligible[PLATE].isin(plates)].reset_index(drop=True)
                wells, pairs = score_pair(
                    data=selected, cache_dir=args.cache_dir, workers=args.workers
                )
                all_wells.append(wells.assign(**tag))
                all_pairs.append(pairs.assign(**tag))
    queries = pd.concat(all_wells, ignore_index=True)
    pairs = pd.concat(all_pairs, ignore_index=True)
    guides, table = summarise(pairs=pairs, published=published)
    if not table.tested_guides.eq(100).all() or len(table) != 18:
        raise ValueError("The figure requires 100 eligible guides per comparison and 18 cells.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in [
        ("kalinin_query_ap.tsv.gz", queries),
        ("kalinin_pair_map.tsv.gz", pairs),
        ("kalinin_guide_map.tsv.gz", guides),
        ("kalinin_reproduction.tsv", table),
    ]:
        frame.to_csv(args.output_dir / name, sep="\t", index=False)
    matched = int(table.difference_pp.eq(0).sum())
    LOG.info("%d of %d figure percentages match", matched, len(table))
    if matched != len(table):
        raise ValueError("Figure percentages differ. Inspect kalinin_reproduction.tsv.")


if __name__ == "__main__":
    main()
