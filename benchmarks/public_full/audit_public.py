"""Recount the public plate holdouts and compare two saved CPATK runs."""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

LOG = logging.getLogger(__name__)
PINNED_MANIFEST = "10eaa68a90979234f180441c7a40e5e188f34532da6550c70d6f5d6c7688afce"
SCALED, PCA, ENCODER = "Scaled features", "PCA", "CPATK encoder"
ANY, STRICT = "other_plate", "other_plate_different_well"
PHYSICAL = ["plate", "well"]
META = ["cell_line", "plate", "well", "guide", "target"]
KEY = ["plate", "well", "method", "candidate_set"]
SOURCE = {
    "Image_Metadata_Plate": "plate",
    "Image_Metadata_Well": "well",
    "Metadata_cell_line": "cell_line",
    "Metadata_pert_name": "guide",
    "Metadata_gene_name": "target",
}


def originals(*, models: Path, profiles: Path) -> pd.DataFrame:
    """Load the nine pinned plates in the recorded feature order.

    Args:
        models: Model output directory containing the input manifests.
        profiles: Directory containing the nine original plate subdirectories.

    Returns:
        Raw measurements and well annotations indexed by physical well.
    """
    manifest = models / "inputs.tsv"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != PINNED_MANIFEST:
        raise ValueError("Unexpected public input manifest")
    features = pd.read_table(models / "input_features.tsv").feature.tolist()
    if len(set(features)) != 1705 or len(features) != 1705:
        raise ValueError("Unexpected input feature list")
    plates = []
    for row in pd.read_table(manifest).itertuples():
        path = profiles / row.plate / row.input
        if hashlib.sha256(path.read_bytes()).hexdigest() != row.sha256:
            raise ValueError(f"Input checksum mismatch for {row.plate}")
        table = pd.read_csv(path, usecols=[*SOURCE, *features]).rename(columns=SOURCE)
        if (
            len(table) != row.wells
            or not (table.plate.eq(row.plate) & table.cell_line.eq(row.cell_line)).all()
        ):
            raise ValueError(f"Input annotations disagree for {row.plate}")
        plates.append(table[META + features])
    return pd.concat(plates).set_index(PHYSICAL, drop=False, verify_integrity=True)


def verify_ranks(
    *,
    query: pd.DataFrame,
    reference: pd.DataFrame,
    distances: np.ndarray,
    records: pd.DataFrame,
    rule: str,
) -> None:
    """Check eligibility, chance, ties, credit and the identity of each neighbour.

    Args:
        query: All physical wells of one outer plate in the distance matrix order.
        reference: Guide-bearing wells from the other two plates in matrix order.
        distances: Complete squared Euclidean distances, including excluded queries.
        records: One prediction per query from a single method and candidate rule.
        rule: Other plates, with or without same-address exclusion.

    Returns:
        None.
    """
    if rule not in (ANY, STRICT) or not np.isfinite(distances).all():
        raise ValueError("Invalid candidate rule or distance matrix")
    ordered = records.set_index("well", verify_integrity=True).loc[query.well].reset_index()
    pd.testing.assert_frame_equal(
        ordered[META], query[META].reset_index(drop=True), check_dtype=False
    )
    scored = query.guide.ne("EMPTY").to_numpy()
    status = np.where(scored, "scored", "excluded")
    np.testing.assert_array_equal(ordered.status, status)
    omitted = ordered.loc[~scored]
    if (omitted[["n_candidates", "n_matching", "min_ties"]].to_numpy() != 0).any() or omitted[
        ["expected", "top1_credit", "nearest_plate", "nearest_well", "nearest_guide"]
    ].notna().any().any():
        raise ValueError("An excluded well has a candidate or a score")
    physical = query.loc[scored]
    avail = np.ones((len(physical), len(reference)), dtype=bool)
    if rule == STRICT:
        avail = physical.well.to_numpy()[:, None] != reference.well.to_numpy()[None, :]
    same = physical.guide.to_numpy()[:, None] == reference.guide.to_numpy()[None, :]
    permitted = np.where(avail, distances[scored], np.inf)
    closest = permitted == permitted.min(axis=1, keepdims=True)
    saved = ordered.loc[scored]
    numbers = {
        "n_candidates": avail.sum(axis=1),
        "n_matching": (avail & same).sum(axis=1),
        "min_ties": closest.sum(axis=1),
        "expected": (avail & same).sum(axis=1) / avail.sum(axis=1),
        "top1_credit": (closest & same).sum(axis=1) / closest.sum(axis=1),
    }
    for key, actual in numbers.items():
        np.testing.assert_allclose(actual, saved[key], rtol=1e-12, atol=1e-14)
    nearest = reference.iloc[permitted.argmin(axis=1)]
    for key in ("plate", "well", "guide"):
        np.testing.assert_array_equal(nearest[key], saved[f"nearest_{key}"])


def recount(*, gpu: Path, original: pd.DataFrame, records: pd.DataFrame) -> pd.DataFrame:
    """Check all outer folds against independent source measurements and coordinates.

    Args:
        gpu: Actual public run directory, with models and profiles.
        original: Checked original study measurements indexed by physical well.
        records: Saved Dundee per-query table including excluded wells.

    Returns:
        Numbers of verified status records per plate and representation.
    """
    models = gpu / "models"
    features = pd.read_table(models / "input_features.tsv").feature.tolist()
    rows = []
    for plate in pd.read_table(models / "inputs.tsv").plate:
        fold = models / "folds" / plate
        coords = pd.read_parquet(fold / "coordinates.parquet")
        query = coords.loc[coords.role.eq("outer_test")].reset_index(drop=True)
        ref = coords.loc[coords.role.eq("reference")].reset_index(drop=True)
        membership = pd.read_table(fold / "membership.tsv")
        pd.testing.assert_frame_equal(membership[META], ref[META], check_dtype=False)
        cell_line = original.loc[original.plate.eq(plate), "cell_line"].iat[0]
        eligible = original.loc[
            original.cell_line.eq(cell_line) & original.plate.ne(plate) & original.guide.ne("EMPTY")
        ]
        qkey, rkey = (pd.MultiIndex.from_frame(frame[PHYSICAL]) for frame in (query, ref))
        if (
            set(rkey) != set(eligible.index)
            or len(rkey) != 656
            or set(qkey) != set(original.loc[original.plate.eq(plate)].index)
            or len(qkey) != 384
        ):
            raise ValueError(f"Incomplete or leaking outer split for {plate}")
        if membership.contrastive_split.value_counts().to_dict() != {
            "train": 420,
            "validation": 236,
        }:
            raise ValueError(f"Unexpected optimisation and stopping memberships on {plate}")
        for frame, keys in ((query, qkey), (ref, rkey)):
            pd.testing.assert_frame_equal(
                frame[META], original.loc[keys, META].reset_index(drop=True), check_dtype=False
            )
        raw = original.loc[rkey, features].to_numpy(dtype=float)
        # All measured source entries in this cohort are finite.
        lower, median, upper = np.percentile(raw, [25, 50, 75], axis=0)
        iqr = upper - lower
        keep = iqr > 0
        scale = pd.read_table(fold / "scale.tsv.gz").set_index("feature").loc[features]
        np.testing.assert_array_equal(scale.retained, keep)
        np.testing.assert_allclose(scale["median"], median, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(scale.iqr, iqr, rtol=1e-9, atol=1e-10)
        query_raw = original.loc[qkey, features].to_numpy(dtype=float)
        x, y = ((array[:, keep] - median[keep]) / iqr[keep] for array in (raw, query_raw))
        for method, prefix in ((SCALED, None), (PCA, "PCA_"), (ENCODER, "native_")):
            if prefix is None:
                distances = cdist(y, x, metric="sqeuclidean")
            else:
                names = [f"{prefix}{number}" for number in range(1, 17)]
                distances = cdist(query[names], ref[names], metric="sqeuclidean")
            for rule in (ANY, STRICT):
                sub = records.loc[
                    records.plate.eq(plate)
                    & records.method.eq(method)
                    & records.candidate_set.eq(rule)
                ]
                verify_ranks(
                    query=query, reference=ref, distances=distances, records=sub, rule=rule
                )
                rows.append(
                    (plate, cell_line, method, rule, len(sub), int(sub.status.eq("scored").sum()))
                )
        LOG.info("Verified the nine-plate benchmark fold for %s", plate)
    return pd.DataFrame(
        rows, columns=["plate", "cell_line", "method", "candidate_set", "status_records", "scored"]
    )


def paired_interval(*, wells: pd.DataFrame, draws: int = 20000, seed: int = 42) -> dict:
    """Resample complete guide clusters within replication strata for fixed fits and plates.

    Args:
        wells: One row per query with guide, encoder and scaled-feature credit.
        draws: Number of paired bootstrap replicates.
        seed: NumPy random generator seed.

    Returns:
        Observed advantage and conditional percentile bounds in percentage points.
    """
    if wells.empty or draws < 2 or wells[["guide", ENCODER, SCALED]].isna().any().any():
        raise ValueError("The paired bootstrap needs complete observations and at least two draws")
    difference = wells[ENCODER] - wells[SCALED]
    groups = difference.groupby(wells.guide, sort=True).agg(["size", "sum"])
    rng = np.random.default_rng(seed)
    total = np.zeros(draws)
    for _, part in groups.groupby("size", sort=True):
        counts = part["sum"].to_numpy()
        total += rng.choice(counts, size=(draws, len(counts)), replace=True).sum(axis=1)
    low, high = np.quantile(100 * total / len(wells), [0.025, 0.975])
    return {
        "queries": len(wells),
        "guides": len(groups),
        "draws": draws,
        "seed": seed,
        "estimate_pp": 100 * difference.mean(),
        "lower_pp": low,
        "upper_pp": high,
    }


def compare(*, gpu: pd.DataFrame, cpu: pd.DataFrame, output: Path) -> None:
    """Write well-level concordance, paired method differences and per-line retrieval.

    Args:
        gpu: Validated Dundee outcome table.
        cpu: Outcome table from the CPU repeat on the same public plates.
        output: Destination directory for tab-separated audit results.

    Returns:
        None.
    """
    for frame in (gpu, cpu):
        if len(frame) != 20736 or frame.duplicated(KEY).any():
            raise ValueError("The public run must have one record per well, method and rule")
    aligned = [x.set_index(KEY).sort_index() for x in (gpu, cpu)]
    common = ["cell_line", "guide", "target", "status", "n_candidates", "n_matching", "expected"]
    pd.testing.assert_frame_equal(aligned[0][common], aligned[1][common], check_dtype=False)
    reports, intervals, plates, agreement = [], [], [], []
    address_checks, frequencies = [], []
    for label, frame in zip(("Dundee_A40", "CPU"), (gpu, cpu)):
        scored = frame.loc[frame.status.eq("scored")]
        all_lines = pd.concat([scored, scored.assign(cell_line="All")])
        table = all_lines.groupby(["candidate_set", "cell_line", "method"]).agg(
            queries=("well", "size"),
            matches=("top1_credit", "sum"),
            retrieval=("top1_credit", "mean"),
            chance=("expected", "mean"),
        )
        reports.append(table.reset_index().assign(environment=label))
        paired = (
            scored.loc[scored.candidate_set.eq(STRICT)]
            .pivot(index=META, columns="method", values="top1_credit")
            .reset_index()
        )
        intervals.append(dict(environment=label, **paired_interval(wells=paired)))
        frequency = paired.groupby(["cell_line", "guide"]).well.transform("size")
        strata = paired.assign(wells_per_guide_per_line=frequency).groupby(
            "wells_per_guide_per_line"
        )
        frequencies.append(
            strata.agg(
                queries=("well", "size"),
                guides=("guide", "nunique"),
                scaled=(SCALED, "sum"),
                pca=(PCA, "sum"),
                encoder=(ENCODER, "sum"),
            )
            .reset_index()
            .assign(environment=label)
        )
        for method, group in scored.groupby("method"):
            any_addr, strict = (
                group.loc[group.candidate_set.eq(rule)].set_index(PHYSICAL).sort_index()
                for rule in (ANY, STRICT)
            )
            same_address = any_addr.index.get_level_values("well") == any_addr.nearest_well
            address_checks.append(
                {
                    "environment": label,
                    "method": method,
                    "queries": len(any_addr),
                    "queries_with_two_excluded_matching_guides": int(
                        (any_addr.n_matching - strict.n_matching).eq(2).sum()
                    ),
                    "unrestricted_correct": any_addr.top1_credit.sum(),
                    "nearest_at_query_address": int(same_address.sum()),
                    "correct_at_query_address": any_addr.loc[same_address, "top1_credit"].sum(),
                    "still_correct_after_exclusion": strict.loc[same_address, "top1_credit"].sum(),
                }
            )
        delta = paired[ENCODER] - paired[SCALED]
        block = paired.assign(
            encoder_only=delta.eq(1), scaled_only=delta.eq(-1), net=delta
        ).groupby(["cell_line", "plate"])
        plates.append(
            block[[ENCODER, SCALED, PCA, "encoder_only", "scaled_only", "net"]]
            .sum()
            .reset_index()
            .assign(environment=label)
        )
    for (method, rule), part in (
        aligned[0].loc[aligned[0].status.eq("scored")].groupby(["method", "candidate_set"])
    ):
        other = aligned[1].loc[part.index]
        same = part.nearest_plate.eq(other.nearest_plate) & part.nearest_well.eq(other.nearest_well)
        agreement.append(
            {
                "method": method,
                "candidate_set": rule,
                "queries": len(part),
                "same_neighbour": int(same.sum()),
                "same_credit": int(part.top1_credit.eq(other.top1_credit).sum()),
            }
        )
    for name, table in (
        ("retrieval", pd.concat(reports)),
        ("paired_by_plate", pd.concat(plates)),
        ("paired_guide_bootstrap", pd.DataFrame(intervals)),
        ("environment_agreement", pd.DataFrame(agreement)),
        ("address_audit", pd.DataFrame(address_checks)),
        ("replication_groups", pd.concat(frequencies)),
    ):
        table.to_csv(output / f"{name}.tsv", sep="\t", index=False)


def main(*, argv: list[str] | None = None) -> None:
    """Run the public numerical audit using named directories.

    Args:
        argv: Command-line options, or None for the active process arguments.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("dundee-dir", "cpu-dir", "original-profiles", "output-dir"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    gpu, cpu = (
        pd.read_table(path / "models/heldout_queries.tsv.gz")
        for path in (args.dundee_dir, args.cpu_dir)
    )
    measurements = originals(models=args.dundee_dir / "models", profiles=args.original_profiles)
    verified = recount(gpu=args.dundee_dir, original=measurements, records=gpu)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    compare(gpu=gpu, cpu=cpu, output=args.output_dir)
    verified.to_csv(args.output_dir / "verified_records.tsv", sep="\t", index=False)
    LOG.info("Verified %d public query records", verified.status_records.sum())


if __name__ == "__main__":
    main()
