"""Compare the original archived Kalinin figure code and CPATK guide-by-guide."""

from __future__ import annotations

import argparse
import logging
import runpy
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from copairs import map as copairs_map

KEYS = ["normalisation", "cell_line", "rule", "Metadata_pert_name"]


def compare_guides(*, archive: pd.DataFrame, computed: pd.DataFrame) -> pd.DataFrame:
    """Align every guide/rule result and check its mean AP, combined probability and decision.

    Args:
        archive: Numerical output from the archived Figure 3A program.
        computed: Per-guide numerical output from the CPATK-based ranking.

    Returns:
        One row with both independent implementations' results per guide and design cell.
    """
    official = archive.rename(
        columns={
            "Preprocessing": "normalisation",
            "Cell type": "cell_line",
            "mode": "rule",
            "p_value": "archive_p",
            "mAP": "archive_map",
            "p < 0.05": "archive_retrieved",
        }
    ).copy()
    official["normalisation"] = official.normalisation.map(
        {"Standardize": "Standardisation", "MAD robustize": "Median/MAD"}
    )
    joined = computed.merge(
        official[[*KEYS, "archive_p", "archive_map", "archive_retrieved"]],
        on=KEYS,
        validate="one_to_one",
        how="outer",
        indicator=True,
    )
    if joined.empty or not joined.pop("_merge").eq("both").all():
        raise ValueError("Archived and CPATK guide identifiers differ.")
    joined["map_abs_difference"] = (joined.mean_ap - joined.archive_map).abs()
    joined["p_abs_difference"] = (joined.combined_p - joined.archive_p).abs()
    joined["same_decision"] = joined.retrieved.eq(joined.archive_retrieved)
    if (
        not joined.same_decision.all()
        or not np.allclose(joined.mean_ap, joined.archive_map, atol=1e-12, rtol=0)
        or not np.allclose(joined.combined_p, joined.archive_p, atol=1e-12, rtol=0)
    ):
        raise ValueError("At least one archived guide-level result differs.")
    return joined


def main(*, argv: list[str] | None = None) -> None:
    """Execute the verified archived script in the prepared temporary working directory.

    Args:
        argv: Optional named command-line arguments for the source tree, cache and output.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    study = args.source_dir / "experiments/2_cellhealth"
    original = copairs_map.mean_average_precision

    # Only scheduling and cache placement change. Numerical inputs pass through to copairs.
    def local_null(*pos, **kwargs):
        """Supply the per-run cache directory and the allocated worker count.

        Args:
            *pos: Arguments passed through to the original copairs function.
            **kwargs: Keyword options passed through to the wrapped function.

        Returns:
            Average precision results returned by copairs for the supplied inputs.
        """
        kwargs["cache_dir"] = Path.cwd() / "archive_null"
        kwargs["max_workers"] = args.workers
        return original(*pos, **kwargs)

    with (
        patch.object(sys, "path", [str(study), str(args.source_dir), *sys.path]),
        patch.object(copairs_map, "mean_average_precision", side_effect=local_null),
    ):
        runpy.run_path(str(study / "2_plate_well_position_effect.py"), run_name="__main__")
    archived = pd.read_csv(Path("outputs/plate_well_position_map.csv"))
    computed = pd.read_table(args.output_dir / "kalinin_guide_map.tsv.gz")
    result = compare_guides(archive=archived, computed=computed)
    if len(result) != 1800:
        raise ValueError(f"Expected 1800 matched guide comparisons, found {len(result)}")
    result.to_csv(args.output_dir / "kalinin_archive_guide_check.tsv.gz", sep="\t", index=False)
    shutil.copyfile(
        "outputs/figures/Fig3A_plate_well_position_effects.pdf",
        args.output_dir / "kalinin_figure3a_archive.pdf",
    )
    logging.basicConfig(level=logging.INFO)
    logging.info("Verified %d archived guide-level scores and probabilities", len(result))


if __name__ == "__main__":
    main()
