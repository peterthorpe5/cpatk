"""Independently recount held-out retrieval from saved coordinates and reference membership."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from profile_inputs import MANIFEST, input_manifest
from public_models import validate_baseline
from sklearn.metrics import pairwise_distances

LOG = logging.getLogger(__name__)


def verify_results(*, models: Path) -> pd.DataFrame:
    """Recalculate neighbours, candidate counts and chances without refitting an encoder.

    Args:
        models: Completed models directory containing the nine original fits.

    Returns:
        Validated totals for the feature, PCA and encoder comparisons.
    """
    queries = pd.read_table(models / "heldout_queries.tsv.gz")
    keys = ["plate", "well", "candidate_set", "method"]
    if len(queries) != 20736 or queries.duplicated(keys).any():
        raise ValueError("Invalid quantity or identity of physical query records.")
    validate_baseline(queries=queries, benchmark=MANIFEST.parent / "public_queries.tsv.gz")
    verified = {"Scaled features": 6912, "PCA": 0, "CPATK encoder": 0}
    for plate in input_manifest().plate:
        folder = models / "folds" / plate
        coords = pd.read_parquet(folder / "coordinates.parquet")
        test = coords.loc[coords.role.eq("outer_test")].reset_index(drop=True)
        ref = coords.loc[coords.role.eq("reference")].reset_index(drop=True)
        member = pd.read_table(folder / "membership.tsv")
        if (
            len(test) != 384
            or len(ref) != 656
            or ref.plate.nunique() != 2
            or ref.plate.eq(plate).any()
            or not test.plate.eq(plate).all()
            or ref.guide.eq("EMPTY").any()
            or not member[["plate", "well"]].equals(ref[["plate", "well"]])
            or set(member.contrastive_split) != {"train", "validation"}
        ):
            raise ValueError(f"Invalid training or test membership for {plate}.")
        for method, prefix in [("PCA", "PCA_"), ("CPATK encoder", "native_")]:
            columns = [c for c in coords if c.startswith(prefix)]
            dist = pairwise_distances(
                test[columns].to_numpy(dtype=float),
                ref[columns].to_numpy(dtype=float),
                metric="euclidean",
                n_jobs=1,
            )
            for rule in ["other_plate", "other_plate_different_well"]:
                subset = queries[
                    (queries.plate == plate)
                    & (queries.candidate_set == rule)
                    & (queries.method == method)
                ]
                subset = subset.set_index("well").loc[test.well]
                allow = np.ones(dist.shape, dtype=bool)
                if rule == "other_plate_different_well":
                    allow = test.well.to_numpy()[:, None] != ref.well.to_numpy()
                matches = (test.guide.to_numpy()[:, None] == ref.guide.to_numpy()) & allow
                closest = np.where(allow, dist, np.inf)
                ties = closest == closest.min(axis=1, keepdims=True)
                scored = test.guide.ne("EMPTY").to_numpy()
                if not np.array_equal(
                    subset.status.to_numpy(), np.where(scored, "scored", "excluded")
                ):
                    raise ValueError(f"Query eligibility mismatch: {plate}, {method}, {rule}")
                expected = matches.sum(axis=1) / allow.sum(axis=1)
                credit = (ties & matches).sum(axis=1) / ties.sum(axis=1)
                # Indices are looked up independently from the recorded nearest well.
                idx = closest.argmin(axis=1)
                for field, values in [
                    ("n_candidates", allow.sum(axis=1)),
                    ("n_matching", matches.sum(axis=1)),
                    ("min_ties", ties.sum(axis=1)),
                    ("expected", expected),
                    ("top1_credit", credit),
                ]:
                    np.testing.assert_allclose(
                        subset[field].to_numpy()[scored], values[scored], rtol=1e-12, atol=1e-14
                    )
                unique = scored & (ties.sum(axis=1) == 1)
                for field in ("plate", "well", "guide"):
                    np.testing.assert_array_equal(
                        subset[f"nearest_{field}"].to_numpy()[unique],
                        ref[field].to_numpy()[idx[unique]],
                    )
                verified[method] += len(subset)
    return pd.DataFrame(
        [
            {
                "representation": name,
                "verified_query_records": count,
                "status": "verified",
                "basis": (
                    "Dundee 693425 query benchmark"
                    if name == "Scaled features"
                    else "Saved outer-fold coordinates and memberships"
                ),
            }
            for name, count in verified.items()
        ]
    )


def main(*, argv: list[str] | None = None) -> None:
    """Write a per-method verification table using named command-line options.

    Args:
        argv: Optional argument list.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    out = verify_results(models=args.models_dir)
    out.to_csv(args.models_dir / "public_verification.tsv", sep="\t", index=False)
    LOG.info("Verified %d measured-profile query records", out.verified_query_records.sum())


if __name__ == "__main__":
    main()
