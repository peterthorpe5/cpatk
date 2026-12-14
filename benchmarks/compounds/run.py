"""Run one independent compound benchmark or rebuild its report from saved tables."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import subprocess
import tempfile
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from benchmarks.compounds.evaluate import evaluate, summarise
from benchmarks.compounds.profiles import bbbc_wells, lincs_wells, prepare
from benchmarks.fetch_data import fetch, source_records
from cpatk.contrastive import resolve_torch_device

LOG = logging.getLogger(__name__)


def run(
    *,
    study: str,
    cache: Path,
    output: Path,
    seeds: tuple[int, ...],
    threads: int,
    device: str,
    offline: bool,
    epochs: int = 40,
) -> None:
    """Verify inputs, run all compound holdouts and atomically publish the evidence directory.

    Args:
        study: One of bbbc021 and lincs.
        cache: Internet-accessible cache or a previously filled offline cache.
        output: Fresh study output directory on the same filesystem as its parent.
        seeds: Ordered training seeds, first is the primary analysis.
        threads: Positive number of CPU threads.
        device: Explicit cpu or cuda.
        offline: Require all pinned input files to exist locally.
        epochs: Number of training epochs per fit.

    Returns:
        None.
    """
    from benchmarks.compounds.report import write_report

    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    device = str(resolve_torch_device(requested=device))
    fetch(data_dir=cache, scope=study, offline=offline)
    readers = {"bbbc021": bbbc_wells, "lincs": lincs_wells}
    wells, features = readers[study](cache=cache)
    units, matrix, audit, plates = prepare(wells=wells, features=features)
    del wells
    LOG.info(
        "%s: %d treatments, %d compounds, %d mechanisms, %d input features",
        study,
        len(units),
        units.compound.nunique(),
        units.moa.nunique(),
        len(features),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{study}-", dir=output.parent) as tmp:
        dest = Path(tmp) / "result"
        dest.mkdir()
        with threadpool_limits(limits=threads):
            queries, folds, scales, native = evaluate(
                units=units, x=matrix, seeds=seeds, device=device, threads=threads, epochs=epochs
            )
            clipped, clipped_folds, _, clipped_native = evaluate(
                units=units,
                x=matrix,
                seeds=(seeds[0],),
                device=device,
                threads=threads,
                epochs=epochs,
                clip_abs=10.0,
            )
        sensitivity, clipped_classes, clipped_paired = summarise(queries=clipped)
        summary, classes, paired = summarise(queries=queries)
        tables = {
            "inputs.tsv": pd.DataFrame(source_records(scope=study)),
            "well_inclusion.tsv.gz": audit,
            "plate_controls.tsv": plates,
            "treatments.tsv": units,
            "folds.tsv": folds,
            "feature_fits.tsv.gz": scales,
            "encoder_fits.tsv": native,
            "queries.tsv.gz": queries,
            "metrics.tsv": summary,
            "by_mechanism.tsv": classes,
            "sensitivity_metrics.tsv": sensitivity,
            "sensitivity_queries.tsv.gz": clipped,
            "sensitivity_folds.tsv": clipped_folds,
            "sensitivity_encoder_fits.tsv": clipped_native,
            "sensitivity_by_mechanism.tsv": clipped_classes,
            "sensitivity_paired.tsv": clipped_paired,
            "paired_differences.tsv": paired,
        }
        for name, frame in tables.items():
            frame.to_csv(dest / name, sep="\t", index=False)
        git = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        settings = dict(
            study=study,
            seeds=seeds,
            primary_seed=seeds[0],
            threads=threads,
            device=device,
            epochs=epochs,
            sensitivity_clip_iqr_units=10.0,
            python=platform.python_version(),
            packages={
                p: version(p)
                for p in ("cpatk", "torch", "pandas", "numpy", "scikit-learn", "scipy")
            },
            slurm_job=os.environ.get("SLURM_JOB_ID"),
            git_head=git.stdout.strip(),
        )
        kit = Path(__file__).resolve().parent
        root = kit.parents[1]
        paths = [
            *sorted(kit.glob("*.py")),
            kit / "inputs.tsv",
            kit.parent / "public_full" / "public_models.py",
            root / "cpatk" / "contrastive.py",
        ]
        settings["source_sha256"] = {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
        }
        (dest / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        write_report(directory=dest)
        dest.rename(output)


def main(*, argv: list[str] | None = None) -> None:
    """Dispatch a named study with an explicit computation device.

    Args:
        argv: Named CLI options, or None for process arguments.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=["bbbc021", "lincs"], required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(
        study=args.study,
        cache=args.data_dir,
        output=args.output_dir,
        seeds=tuple(args.seeds),
        device=args.device,
        threads=args.threads,
        offline=args.offline,
    )


if __name__ == "__main__":
    main()
