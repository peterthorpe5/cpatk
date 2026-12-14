"""Recover figure denominators and nearest-neighbour counts from the completed benchmark."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from cpatk.assay_validation import verify_assay
from cpatk.plate_retrieval import blocked_retrieval

METHODS = {
    "raw_scaled_features": "raw_feature",
    "pca": "pca",
    "cpatk_contrastive": "contrastive_learning",
}


def recheck_wells(*, folder: Path) -> pd.DataFrame:
    """Rebuild object counts, physical-well medians and retrieval from raw benchmark files.

    Args:
        folder: Generated design and seed folder with data and analysis subdirectories.

    Returns:
        Independently reconstructed query statuses, candidate counts and match credits.
    """
    data, analysis = folder / "data", folder / "analysis"
    keys = ["Metadata_Plate", "Metadata_Well"]
    truth = pd.read_table(data / "truth/images.tsv")
    for source, expected in truth.groupby("source"):
        images = pd.read_table(data / "raw" / source / "Image.tsv")
        nuclei = pd.read_table(data / "raw" / source / "Nuclei.tsv")
        if nuclei.duplicated(["ImageNumber", "ObjectNumber"]).any():
            raise ValueError("Duplicate nucleus identity in a raw export.")
        measures = nuclei.groupby("ImageNumber").AreaShape_Area.agg(["size", "median"])
        joined = images.merge(
            expected,
            on=[*keys, "ImageNumber", "Metadata_Site"],
            how="outer",
            validate="one_to_one",
            indicator=True,
        )
        if not joined["_merge"].eq("both").all() or set(measures.index) != set(images.ImageNumber):
            raise ValueError("Raw image inventory differs from truth.")
        calculated = measures.loc[joined.ImageNumber]
        if (
            not np.array_equal(calculated["size"], joined.Count_Nuclei)
            or not np.array_equal(calculated["size"], joined.n_nuclei)
            or not np.allclose(
                calculated["median"], joined.median_nuclei_area, rtol=1e-10, atol=1e-10
            )
        ):
            raise ValueError("Raw nucleus counts or medians differ from truth.")
    sites = pd.read_table(analysis / "site_profiles.tsv.gz")
    wells = pd.read_table(analysis / "well_profiles.tsv.gz")
    features = [
        c
        for c in wells
        if c.startswith(("Cells__", "Cytoplasm__", "Nuclei__")) and not c.endswith("__n_objects")
    ]
    pd.testing.assert_frame_equal(
        sites.groupby(keys)[features].median(),
        wells.set_index(keys)[features].sort_index(),
        rtol=1e-10,
        atol=1e-10,
    )
    queries = blocked_retrieval(
        wells=wells,
        features=features,
        label="cpd_id",
        block="Metadata_Plate",
        exclude_labels=("DMSO",),
    )
    reference = pd.read_table(analysis / "retrieval_queries.tsv")
    pd.testing.assert_frame_equal(
        queries.sort_values(keys).reset_index(drop=True),
        reference.sort_values(keys).reset_index(drop=True),
        check_dtype=False,
        atol=1e-12,
        rtol=1e-12,
    )
    return queries


def raw_counts(*, raw: Path) -> pd.DataFrame:
    """Check the project truth audit and count the scored, excluded and unseen wells.

    Args:
        raw: Completed ten-design raw suite.

    Returns:
        One row per design and seed with verified identity and retrieval.
    """
    runs = pd.read_table(raw / "assay_runs.tsv")
    records = []
    for row in runs.itertuples(index=False):
        folder = raw / row.design / f"seed_{row.seed}"
        checked = verify_assay(dataset=folder / "data", analysis=folder / "analysis")
        for field, value in checked.items():
            original = getattr(row, field)
            if isinstance(value, str):
                if original != value:
                    raise ValueError(f"Mismatch in {folder}: {field}")
            elif not np.isclose(value, original, rtol=1e-12, atol=1e-12, equal_nan=True):
                raise ValueError(f"Mismatch in {folder}: {field}")
        queries = recheck_wells(folder=folder)
        if queries.status.eq("scored").sum() != row.scored:
            raise ValueError(f"Incorrect well denominator for {folder}")
        records.append(
            {
                **row._asdict(),
                "excluded_controls": int(queries.status.eq("excluded").sum()),
                "unseen_labels": int(queries.status.eq("unseen_label").sum()),
            }
        )
    return pd.DataFrame(records)


def latent_counts(*, latent: Path) -> pd.DataFrame:
    """Reconstruct the top-one count for each method using held-out and reference identities.

    Args:
        latent: Completed comprehensive synthetic latent directory.

    Returns:
        Seed-level matched compound, batch and source counts per representation.
    """
    fits = pd.read_table(latent / "contrastive_learning_training_summary.tsv")
    metrics = pd.read_table(latent / "synthetic_metric_summary.tsv")
    metric = metrics.loc[
        metrics.metric.eq("validation_to_train_top1_same_compound_rate")
    ].set_index(["scenario", "seed", "method"], verify_integrity=True)
    rows = []
    for fit in fits.itertuples(index=False):
        folder = latent / fit.benchmark_run_id
        partition = pd.read_table(folder / "benchmark_partition.tsv")
        membership = pd.read_table(
            folder / "contrastive_learning_split_membership.tsv.gz"
        ).sort_values("row_index")
        if not np.array_equal(membership.row_index, np.arange(len(partition))):
            raise ValueError("Invalid split membership ordering")
        for field in ["Dataset", "Sample", "split"]:
            native = "contrastive_split" if field == "split" else field
            if not np.array_equal(partition[field], membership[native]):
                raise ValueError(f"Partition and native membership disagree on {field}")
        truth = pd.read_table(folder / "synthetic_ground_truth.tsv").rename(
            columns={"Sample": "input_sample"}
        )
        joined = partition.merge(
            truth,
            on=["Dataset", "input_sample"],
            how="left",
            sort=False,
            suffixes=("_partition", ""),
            validate="one_to_one",
            indicator=True,
        )
        if (
            not joined["_merge"].eq("both").all()
            or not joined.cpd_id.eq(joined.cpd_id_partition).all()
        ):
            raise ValueError("Synthetic truth and split labels disagree")
        valid = np.flatnonzero(partition.split.eq("validation"))
        train = np.flatnonzero(partition.split.eq("train"))
        for method, prefix in METHODS.items():
            neighbours = pd.read_table(folder / f"{prefix}_validation_to_train_neighbours.tsv.gz")
            top = neighbours.loc[neighbours["rank"].eq(1)]
            q, n = top.query_index.to_numpy(), top.neighbour_index.to_numpy()
            if not np.array_equal(np.sort(q), valid) or not np.isin(n, train).all():
                raise ValueError("Ineligible query or reference row in the rank-one records")
            counts = {}
            for field, label in [
                ("cpd_id", "same_compound"),
                ("synthetic_batch", "same_batch"),
                ("Dataset", "same_source"),
            ]:
                identities = joined[field].to_numpy()
                if not np.array_equal(identities[q], top["Query_" + field]) or not np.array_equal(
                    identities[n], top["Neighbour_" + field]
                ):
                    raise ValueError(f"Neighbour and ground-truth identity differ for {field}")
                counts[label] = int((identities[q] == identities[n]).sum())
            rate = counts["same_compound"] / len(valid)
            if not np.isclose(rate, metric.loc[(fit.scenario, fit.seed, method), "value"]):
                raise ValueError(
                    f"Validation match count differs from published run metric for {method}"
                )
            native = method == "cpatk_contrastive"
            rows.append(
                dict(
                    scenario=fit.scenario,
                    seed=fit.seed,
                    method=method,
                    validation=len(valid),
                    train=len(train),
                    **counts,
                    rate=rate,
                    device=fit.device if native else "",
                    epochs=fit.epochs_completed if native else pd.NA,
                )
            )
    return pd.DataFrame(rows)


def main(*, argv: list[str] | None = None) -> None:
    """Stage fresh figure data from the selected run and record the job/device source.

    Args:
        argv: Named command-line arguments, or None for the process arguments.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    root, output = args.run_dir, args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO)
    logging.info("Checking neighbours and query denominators under %s", root)
    raw_counts(raw=root / "raw").to_csv(output / "raw_seed_audit.tsv", sep="\t", index=False)
    latent_counts(latent=root / "latent").to_csv(
        output / "model_seed_audit.tsv", sep="\t", index=False, na_rep="NA"
    )
    for source in [
        root / "latent/synthetic_validation_decision_summary.tsv",
        root / "public-full/models/by_line.tsv",
        root / "public-full/models/by_plate.tsv",
        root / "public-full/models/run.json",
        root / "public-full/models/joint/display_coordinates.tsv.gz",
        root / "public-full/models/joint/display_variance.tsv",
    ]:
        shutil.copyfile(source, output / source.name)
    origins = {
        stage: json.loads((root / stage / "benchmark_complete.json").read_text(encoding="utf-8"))
        for stage in ("raw", "latent", "public")
    }
    (output / "benchmark_sources.json").write_text(json.dumps(origins, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
