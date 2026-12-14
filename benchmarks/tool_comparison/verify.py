"""Independently verify standardisation and optionally compare a Dundee study archive."""

from __future__ import annotations

import argparse
import io
import logging
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from benchmarks.public_full.profile_inputs import input_manifest, load_plates

from .compare import KEYS, RULES

LOG = logging.getLogger(__name__)
REFERENCE = "CPATK_supplementary_data/figures/audit/queries_dundee.tsv.gz"


def verify_standard(*, wells: pd.DataFrame, features: list[str], queries: pd.DataFrame) -> int:
    """Recalculate the alternative scaling by direct reference-weighted distances.

    Args:
        wells: Original measurement rows including controls.
        features: All shared morphology measurements.
        queries: Scored records for both address rules.

    Returns:
        Number of independently matched nearest identities and scores.

    Raises:
        ValueError: The alternative nearest well or score differs from the raw-data replay.
    """
    treated = wells.loc[wells.guide.ne("EMPTY")].sort_values(["plate", "well"])
    lookup = queries.set_index(KEYS)
    if not lookup.index.is_unique or len(lookup) != 2 * len(treated):
        raise ValueError("Expected two unique decisions per treated well.")
    checked = 0
    for _, line in treated.groupby("cell_line"):
        for plate, test in line.groupby("plate"):
            ref = line.loc[line.plate != plate]
            x = ref[features].to_numpy(float)
            y = test[features].to_numpy(float)
            mask = np.ptp(np.quantile(x, [0.25, 0.75], axis=0), axis=0) > 0
            sd = x[:, mask].std(axis=0, ddof=0)
            # The fitted centre cancels from a distance between two standardised rows.
            d = cdist(y[:, mask] / sd, x[:, mask] / sd, metric="sqeuclidean")
            correct = test.guide.to_numpy()[:, None] == ref.guide.to_numpy()[None, :]
            for rule in RULES:
                if rule == RULES[1]:
                    d[test.well.to_numpy()[:, None] == ref.well.to_numpy()[None, :]] = np.inf
                idx = pd.MultiIndex.from_frame(test[KEYS[:-1]].assign(rule=rule))
                actual = lookup.reindex(idx)
                near = ref.iloc[d.argmin(axis=1)]
                match = (near.plate + "/" + near.well).to_numpy()
                best = d == d.min(axis=1)[:, None]
                scores = (best & correct).sum(axis=1) / best.sum(axis=1)
                if not np.array_equal(match, actual.standardize_nearest) or not np.allclose(
                    scores, actual.standardize_credit, rtol=0, atol=1e-14
                ):
                    raise ValueError(f"Direct SD replay disagrees for {plate} under {rule}.")
                checked += len(test)
    return checked


def verify_study(*, queries: pd.DataFrame, archive: Path) -> int:
    """Check matched results against the stored historical Dundee observations.

    Args:
        queries: Scored well-by-rule rows from this comparison.
        archive: CPATK supplementary data ZIP containing the original per-query table.

    Returns:
        Number of matched decisions from the two address rules.

    Raises:
        ValueError: Keys, eligibility, chance or first-match decisions differ.
    """
    with ZipFile(archive) as z:
        old = pd.read_table(io.BytesIO(z.read(REFERENCE)), compression="gzip")
    cached = (
        old.loc[old.status.eq("scored") & old.method.eq("Scaled features")]
        .rename(columns={"candidate_set": "rule"})
        .set_index(KEYS)
        .sort_index()
    )
    fresh = queries.set_index(KEYS).sort_index()
    if (
        not fresh.index.is_unique
        or not fresh.index.equals(cached.index)
        or not np.array_equal(fresh.cpatk_nearest, cached.nearest_plate + "/" + cached.nearest_well)
        or not np.array_equal(fresh.n_candidates, cached.n_candidates)
        or not np.array_equal(fresh.positives, cached.n_matching)
        or not np.allclose(fresh.expected, cached.expected, rtol=0, atol=1e-14)
        or not np.array_equal(fresh.top1_credit, cached.top1_credit)
    ):
        raise ValueError("Comparison differs from the original Dundee scaled-feature results.")
    return len(fresh)


def main(*, argv: list[str] | None = None) -> None:
    """Check a completed comparison against cached inputs and optional archived results.

    Args:
        argv: Named path arguments or None to use the command line.

    Returns:
        None. Exit status is non-zero if any calculation fails.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--study-archive", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    rows = pd.read_table(args.output_dir / "queries.tsv.gz")
    q = rows[rows.status.eq("scored")]
    if len(q) != 5904:
        raise ValueError("Incomplete comparison.")
    if args.study_archive is not None:
        checked = verify_study(queries=q, archive=args.study_archive)
        LOG.info("Verified %d matched decisions against Dundee job 694558.", checked)
    wells, features = load_plates(profiles=args.data_dir / "plates", manifest=input_manifest())
    count = verify_standard(wells=wells, features=features, queries=q)
    LOG.info("Independently verified all %d SD decisions from the raw profiles.", count)


if __name__ == "__main__":
    main()
