"""Fetch, compare and package a fixed Cell Health software benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import cpatk
from benchmarks.fetch_data import fetch, file_sha256, source_records
from benchmarks.public_full.profile_inputs import PIN, input_manifest, load_plates

from .compare import RULES, compare
from .report import render, summarise

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
LOG = logging.getLogger(__name__)


def diagnostics(*, queries: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    """Validate both implementations without forcing agreement with a historical score.

    Args:
        queries: Physical-well records returned by compare.
        folds: Retained features, scale discrepancies and counts per held-out plate.

    Returns:
        Observations, targets, absolute tolerances and pass indicators.
    """
    q = queries[queries.status == "scored"]
    counts = [
        ("Physical wells", queries[["plate", "well"]].drop_duplicates().shape[0], 3456, 0),
        ("Held-out plates", folds.plate.nunique(), 9, 0),
        ("Excluded EMPTY records", queries.status.eq("excluded").sum(), 1008, 0),
        ("Eligible queries per plate", folds.queries.eq(328).sum(), 9, 0),
        ("Reference counts per fold", folds.reference_wells.eq(656).sum(), 9, 0),
        ("Scaled values, largest absolute difference", folds.max_abs_scale_delta.max(), 0, 1e-10),
    ]
    for rule, n in zip(RULES, (656, 654), strict=True):
        r = q[q.rule == rule]
        label = "All positions" if rule == RULES[0] else "Different positions"
        counts.extend(
            [
                (label + " · queries", len(r), 2952, 0),
                (label + " · valid candidate counts", r.n_candidates.eq(n).sum(), 2952, 0),
                (label + " · matching top scores", r.same_credit.sum(), 2952, 0),
                (label + " · identical first wells", r.same_nearest.sum(), 2952, 0),
                (label + " · largest AP difference", r.ap_delta_abs.max(), 0, 1e-10),
            ]
        )
    result = pd.DataFrame(counts, columns=["Check", "Observed", "Target", "Tolerance"])
    result["passed"] = np.isclose(result.Observed, result.Target, rtol=0, atol=result.Tolerance)
    return result


def software() -> dict[str, str]:
    """Check direct dependencies before the benchmark runs.

    Returns:
        CPATK, Python and numerical library versions for the report.

    Raises:
        RuntimeError: Python, the project root or a pinned dependency is incorrect.
    """
    if sys.version_info[:2] != (3, 11) or Path(cpatk.__file__).resolve().parent != ROOT / "cpatk":
        raise RuntimeError("Use Python 3.11 and launch from the CPATK source checkout.")
    packages = {"CPATK": cpatk.__version__, "Python": platform.python_version()}
    for line in (HERE / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            name, want = line.split("==")
            have = version(name)
            if have != want:
                raise RuntimeError(f"{name} {have} found. Install {line} in cpatk-comparison.")
            packages[name] = have
    return packages


def provenance(*, versions: dict[str, str], seconds: float) -> dict:
    """Record run conditions and identify the actual code and downloaded inputs.

    Args:
        versions: Direct library versions and runtime information.
        seconds: Wall time for reading and scoring, excluding fetching and packaging.

    Returns:
        A JSON-compatible record with code hashes even for an unpacked source tree.
    """
    code = [
        ROOT / p
        for p in (
            "benchmarks/public_full/profile_inputs.py",
            "benchmarks/fetch_data.py",
            "cpatk/plate_retrieval.py",
            "cpatk/distances.py",
            "cpatk/__init__.py",
            "validation/public_inputs.tsv",
        )
    ]
    code.extend(
        p
        for p in HERE.rglob("*")
        if p.is_file()
        and p.suffix in {".py", ".html", ".sh", ".txt", ".ini", ".yml", ".md"}
        and not any(x.startswith(".") for x in p.relative_to(HERE).parts)
    )
    git = "unversioned"
    if (ROOT / ".git").exists():
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return dict(
        versions=versions,
        git_revision=git,
        study_revision=PIN,
        sources=source_records(scope="public"),
        platform=platform.system(),
        machine=platform.machine(),
        job=os.environ.get("SLURM_JOB_ID", "local"),
        numerical_threads=1,
        wall_seconds=seconds,
        code_sha256={p.relative_to(ROOT).as_posix(): file_sha256(path=p) for p in sorted(code)},
    )


def bundle(*, folder: Path) -> Path:
    """Write a checksum inventory and validate the compressed archive before publishing.

    Args:
        folder: New directory of outputs produced by this run.

    Returns:
        Verified archive path beside the results directory.

    Raises:
        FileExistsError: An earlier archive would be replaced.
        ValueError: An archived file differs from its recorded digest.
    """
    archive = folder.with_name(folder.name + ".tar.gz")
    if archive.exists():
        raise FileExistsError(archive)
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.name != "sha256.tsv")
    digests = {p.name: file_sha256(path=p) for p in files}
    inventory = folder / "sha256.tsv"
    inventory.write_text(
        "file\tsha256\n" + "".join(f"{k}\t{v}\n" for k, v in digests.items()), encoding="utf-8"
    )
    digests[inventory.name] = file_sha256(path=inventory)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        staged = Path(tmp) / archive.name
        with tarfile.open(staged, "w:gz") as tar:
            for name in digests:
                tar.add(folder / name, arcname=f"{folder.name}/{name}", recursive=False)
        with tarfile.open(staged, "r:gz") as tar:
            for name, digest in digests.items():
                content = tar.extractfile(f"{folder.name}/{name}")
                if content is None or hashlib.sha256(content.read()).hexdigest() != digest:
                    raise ValueError(f"Archive integrity failure: {name}")
        staged.rename(archive)
    return archive


def run(*, data_dir: Path, output_dir: Path, offline: bool) -> Path:
    """Rebuild the matched comparison, preserving diagnostics when results differ.

    Args:
        data_dir: Persistent input cache containing the plates directory.
        output_dir: New output directory under a writable parent.
        offline: Only use already verified files.

    Returns:
        Verified archive containing the HTML, summaries, queries and provenance.

    Raises:
        ValueError: The verified study population or expected agreement is absent.
    """
    if (
        output_dir.exists()
        or output_dir.with_name(output_dir.name + ".tar.gz").exists()
        or output_dir.is_relative_to(HERE)
    ):
        raise FileExistsError("Choose a new output path outside the benchmark source folder.")
    versions = software()
    manifest = input_manifest()
    fetch(data_dir=data_dir, scope="public", offline=offline)
    start = time.perf_counter()
    duckdb.sql("SET threads=1")
    with threadpool_limits(limits=1):
        wells, features = load_plates(profiles=data_dir / "plates", manifest=manifest)
        if len(wells) != 3456 or len(features) != 1705:
            raise ValueError("Unexpected Cell Health well or feature count.")
        q, folds = compare(wells=wells, features=features)
    summary = summarise(queries=q)
    checks = diagnostics(queries=q, folds=folds)
    meta = provenance(versions=versions, seconds=time.perf_counter() - start)
    meta["passed"] = bool(checks.passed.all())
    meta["n_input_features"] = len(features)
    output_dir.mkdir(parents=True, exist_ok=False)
    reports = {
        "summary.tsv": summary,
        "queries.tsv.gz": q,
        "folds.tsv": folds,
        "checks.tsv": checks,
        "inputs.tsv": manifest,
        "scaling_changes.tsv.gz": q[q.standard_change.notna() & q.standard_change.ne(0)],
    }
    for filename, df in reports.items():
        df.to_csv(output_dir / filename, sep="\t", index=False, na_rep="NA")
    (output_dir / "provenance.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output_dir / "index.html").write_text(
        render(summary=summary, checks=checks, versions=versions), encoding="utf-8"
    )
    (output_dir / "README.md").write_bytes((HERE / "README.md").read_bytes())
    archive = bundle(folder=output_dir)
    LOG.info("Verified archive %s", archive)
    if not meta["passed"]:
        raise ValueError("Discrepancy detected. Inspect checks.tsv and queries.tsv.gz.")
    return archive


def main(*, argv: list[str] | None = None) -> None:
    """Parse named arguments and log the location of the completed comparison.

    Args:
        argv: Optional command-line arguments for testing.

    Returns:
        None. Raises an error for an incomplete or discrepant run.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Cache above plates/.")
    parser.add_argument("--output-dir", type=Path, required=True, help="A new results directory.")
    parser.add_argument("--offline", action="store_true", help="Require nine verified local files.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(
        data_dir=args.data_dir.resolve(), output_dir=args.output_dir.resolve(), offline=args.offline
    )


if __name__ == "__main__":
    main()
