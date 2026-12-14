"""Descriptive CPATK analysis of complete Cell Health well profiles."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from profile_inputs import META, input_manifest, load_plates

from cpatk.batch import (
    calculate_metadata_association_with_pcs,
    cross_validated_batch_prediction,
)
from cpatk.clustering import run_kmeans
from cpatk.distances import (
    calculate_nearest_neighbours,
    calculate_pairwise_distance_matrix,
)
from cpatk.embedding import run_pca
from cpatk.layout import add_plate_position_columns, summarise_layout_axis
from cpatk.preprocessing import preprocess_profiles
from cpatk.reproducibility import (
    bootstrap_cluster_stability,
    bootstrap_neighbour_stability,
    calculate_replicate_correlations,
)

LOG = logging.getLogger(__name__)


def describe_profiles(
    *, wells: pd.DataFrame, features: list[str], output: Path, seed: int, repeats: int
) -> None:
    """Write cohort QC, classical structure, plate diagnostics and resampling evidence.

    Args:
        wells: Annotated physical wells including EMPTY controls.
        features: Validated morphology features.
        output: Fresh stage directory.
        seed: Reproducible seed.
        repeats: Number of cluster and neighbour stability resamples.

    Returns:
        None.
    """
    output.mkdir(parents=True, exist_ok=False)
    results = preprocess_profiles(
        data_frame=wells,
        metadata_columns=META,
        feature_columns=features,
        standardise_metadata=False,
        logger=LOG,
    )
    clean = results["preprocessed"].reset_index(drop=True)
    if not set(META).issubset(clean) or clean.duplicated(["plate", "well"]).any():
        raise RuntimeError("CPATK preprocessing lost the physical well identity.")
    morph = [c for c in clean if c in features]
    if not morph or not np.isfinite(clean[morph]).all().all():
        raise ValueError("No finite descriptive matrix is available.")
    clean.to_parquet(output / "preprocessed_wells.parquet", index=False)
    for name in [
        "sample_qc",
        "feature_qc",
        "retained_features",
        "feature_selection_report",
        "correlation_filter_report",
        "preprocessing_config",
        "preprocessing_decision_log",
        "final_matrix_validation",
        "transformation_value_diagnostics",
    ]:
        results[name].to_csv(output / f"{name}.tsv.gz", sep="\t", index=False)
    del results
    coords, variance = run_pca(features=clean[morph], n_components=5, random_state=seed)
    clusters = run_kmeans(features=clean[morph], n_clusters=8, random_state=seed)
    pc = pd.concat([clean[META], coords, clusters[["cluster"]]], axis=1)
    pc.to_csv(output / "well_pca.tsv.gz", index=False, sep="\t")
    variance.to_csv(output / "pca_variance.tsv", index=False, sep="\t")
    incoming = wells[META].assign(
        missing_fraction=wells[features].isna().mean(axis=1),
        all_zero=(wells[features].fillna(0).eq(0).all(axis=1)),
    )
    layout = add_plate_position_columns(data_frame=incoming, well_column="well")
    layout.merge(pc, on=META, how="left", validate="1:1").to_csv(
        output / "layout_wells.tsv.gz", sep="\t", index=False
    )
    coverage, associations, prediction, positions = [], [], [], []
    for plate, tab in incoming.groupby("plate"):
        coverage.append(
            {
                "plate": plate,
                "cell_line": tab.cell_line.iloc[0],
                "input_wells": len(tab),
                "retained_wells": int(clean.plate.eq(plate).sum()),
                "input_features": len(features),
                "retained_features": len(morph),
                "empty_wells": int(tab.guide.eq("EMPTY").sum()),
                "mean_missing_fraction": tab.missing_fraction.mean(),
            }
        )
        local = layout.loc[layout.plate.eq(plate)].merge(pc, on=META, how="left", validate="1:1")
        positions.append(
            summarise_layout_axis(
                data_frame=local,
                metric_columns=["missing_fraction", "PC1"],
                axis_columns=["plate_row", "plate_column"],
            ).assign(plate=plate)
        )
    for line, tab in clean.loc[clean.guide.ne("EMPTY")].groupby("cell_line"):
        x = tab[morph].reset_index(drop=True)
        meta = tab[META].reset_index(drop=True)
        associations.append(
            calculate_metadata_association_with_pcs(
                features=x,
                metadata=meta,
                columns_to_test=["plate", "guide", "target"],
                n_components=5,
            ).assign(cell_line=line)
        )
        prediction.append(
            cross_validated_batch_prediction(
                features=x,
                metadata=meta,
                batch_column="plate",
                n_splits=3,
                random_state=seed,
                n_jobs=1,
                logger=LOG,
            ).assign(cell_line=line)
        )
    for name, frame in [
        ("coverage", pd.DataFrame(coverage)),
        ("pc_associations", pd.concat(associations)),
        ("plate_prediction", pd.concat(prediction)),
        ("plate_layout", pd.concat(positions)),
    ]:
        frame.to_csv(output / f"{name}.tsv", index=False, sep="\t")
    LOG.info("Estimating replicate correlations and consensus stability")
    cor = calculate_replicate_correlations(
        features=clean[morph],
        metadata=clean[META],
        replicate_group_columns=["cell_line", "guide"],
        excluded_group_values=["EMPTY"],
        random_state=seed,
        logger=LOG,
    )
    for endpoint in (1, 2):
        matched = clean.iloc[cor[f"row_index_{endpoint}"]]
        for col in ["plate", "well", "cell_line", "guide"]:
            cor[f"{col}_{endpoint}"] = matched[col].to_numpy()
    cor["cross_plate"] = cor.plate_1.ne(cor.plate_2)
    cor["different_address"] = cor.well_1.ne(cor.well_2)
    cor.to_csv(output / "replicate_pairs.tsv.gz", index=False, sep="\t")
    cor.groupby(["cell_line_1", "cross_plate", "different_address"]).correlation.agg(
        ["count", "median", "mean"]
    ).reset_index().to_csv(output / "replicate_summary.tsv", index=False, sep="\t")
    group = clean.loc[clean.guide.ne("EMPTY")].groupby(["cell_line", "guide"], sort=True)
    consensus = group[morph].median().reset_index()
    consensus["consensus_id"] = consensus.cell_line + " / " + consensus.guide
    consensus.to_parquet(output / "guide_consensus.parquet", index=False)
    matrix = consensus[morph]
    consensus_meta = consensus[["cell_line", "guide", "consensus_id"]]
    distance = calculate_pairwise_distance_matrix(features=matrix, metric="cosine", n_jobs=1)
    neighbours = calculate_nearest_neighbours(
        distance_matrix=distance, metadata=consensus_meta, id_column="consensus_id", n_neighbours=10
    )
    neighbours.to_csv(output / "consensus_neighbours.tsv.gz", index=False, sep="\t")
    samples = bootstrap_cluster_stability(
        features=matrix,
        n_clusters=8,
        n_bootstraps=repeats,
        sample_fraction=0.8,
        random_state=seed,
        logger=LOG,
    )
    columns = bootstrap_neighbour_stability(
        features=matrix,
        n_neighbours=10,
        n_bootstraps=repeats,
        feature_fraction=0.8,
        random_state=seed,
        logger=LOG,
    )
    samples.to_csv(output / "cluster_stability.tsv", index=False, sep="\t")
    columns.to_csv(output / "neighbour_stability.tsv", index=False, sep="\t")
    (output / "COMPLETE").write_text("Descriptive stages completed.\n")


def main(*, argv: list[str] | None = None) -> None:
    """Run well-level and consensus-level diagnostics with named options.

    Args:
        argv: Optional argument list for programmatic calls.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    wells, features = load_plates(profiles=args.profiles, manifest=input_manifest())
    describe_profiles(
        wells=wells, features=features, output=args.output_dir, seed=args.seed, repeats=args.repeats
    )


if __name__ == "__main__":
    main()
