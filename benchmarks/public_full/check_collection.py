"""Validate the identity and completeness of evidence for a completed Dundee job."""

import argparse
import json
from pathlib import Path

import pandas as pd
from profile_inputs import input_manifest


def check_collection(*, root: Path, job: str) -> None:
    """Verify Slurm identity, device, folds, complete stages and holdout membership.

    Args:
        root: Output directory for this job.
        job: Requested numeric Slurm identifier.

    Returns:
        None.
    """
    meta = json.loads((root / "models/run.json").read_text())
    if (
        not job.isdecimal()
        or str(meta["slurm_job_id"]) != job
        or meta["device"] != "cuda"
        or not meta["gpu"]
    ):
        raise ValueError("The recorded CUDA run does not match this Slurm job.")
    for stage in ["models", "profiles"]:
        if not (root / stage / "COMPLETE").is_file():
            raise ValueError(f"Incomplete stage: {stage}")
    for plate in input_manifest().plate:
        folder = root / "models" / "folds" / plate
        members = pd.read_table(folder / "membership.tsv")
        if len(members) != 656 or members.plate.eq(plate).any() or members.plate.nunique() != 2:
            raise ValueError(f"Outer membership mismatch for {plate}")
    records = pd.read_table(root / "models/heldout_queries.tsv.gz")
    if (
        len(records) != 20736
        or records.duplicated(["method", "candidate_set", "plate", "well"]).any()
    ):
        raise ValueError("Query evidence is incomplete.")


def main(*, argv: list[str] | None = None) -> None:
    """Check a job from named command-line arguments.

    Args:
        argv: Optional named arguments.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--job-id", required=True)
    args = parser.parse_args(argv)
    check_collection(root=args.run_dir, job=args.job_id)


if __name__ == "__main__":
    main()
