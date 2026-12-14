"""Run the common descriptive encoder and nine independent outer plate evaluations."""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from profile_inputs import MANIFEST, META, PIN, input_manifest, load_plates
from public_models import (
    METHODS,
    encode,
    fit_encoder,
    fit_scale,
    run_fold,
    transform,
    validate_baseline,
)

LOG = logging.getLogger(__name__)


def run_models(*, profiles: Path, output: Path, settings: dict) -> None:
    """Produce the full native fit, untouched plate tests and a baseline identity check.

    Args:
        profiles: Pinned upstream profiles directory.
        output: Fresh path for the model stage.
        settings: Seed, epochs, patience, threads, dimensions and required device.

    Returns:
        None.
    """
    if version("cpatk") != "0.3.0":
        raise ValueError("This analysis targets the installed CPATK 0.3.0 methods.")
    for k in ("threads", "epochs", "dimensions", "patience"):
        if settings[k] < 1:
            raise ValueError(f"{k} must be positive")
    manifest = input_manifest()
    wells, features = load_plates(profiles=profiles, manifest=manifest)
    output.mkdir(parents=True, exist_ok=False)
    manifest.to_csv(output / "inputs.tsv", sep="\t", index=False)
    pd.Series(features, name="feature").to_csv(output / "input_features.tsv", sep="\t", index=False)
    metadata = {
        "cpatk": version("cpatk"),
        "torch": torch.__version__,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": version("scipy"),
        "scikit_learn": version("scikit-learn"),
        "platform": platform.platform(),
        "upstream_revision": PIN,
        "slurm_job_id": os.getenv("SLURM_JOB_ID"),
        "gpu": torch.cuda.get_device_name(0) if settings["device"] == "cuda" else None,
        **settings,
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    records, folds = [], []
    for plate in manifest.plate:
        LOG.info("Outer test plate %s", plate)
        queries, fit = run_fold(
            wells=wells,
            features=features,
            plate=plate,
            settings=settings,
            directory=output / "folds" / plate,
        )
        records.append(queries)
        folds.append(fit)
    queries = pd.concat(records, ignore_index=True)
    if (
        len(queries) != len(wells) * 2 * len(METHODS)
        or queries.duplicated(["method", "candidate_set", "plate", "well"]).any()
    ):
        raise ValueError(
            "Expected exactly one outcome per physical well, method and candidate rule."
        )
    validate_baseline(queries=queries, benchmark=MANIFEST.parent / "public_queries.tsv.gz")
    queries.to_csv(output / "heldout_queries.tsv.gz", sep="\t", index=False)
    pd.concat(folds, ignore_index=True).to_csv(output / "outer_fits.tsv", sep="\t", index=False)
    for filename, keys in [("by_plate", ["cell_line", "plate"]), ("by_line", ["cell_line"])]:
        summary = queries.groupby([*keys, "method", "candidate_set"], as_index=False).agg(
            wells=("status", "size"),
            scored=("top1_credit", "count"),
            match_credit=("top1_credit", "sum"),
            retrieval=("top1_credit", "mean"),
            expected=("expected", "mean"),
        )
        summary.to_csv(output / f"{filename}.tsv", sep="\t", index=False)
    LOG.info("Fitting the common descriptive encoder across the nine plates")
    labelled = wells.loc[wells.guide.ne("EMPTY")]
    pooled = fit_scale(reference=labelled[features])
    train = transform(matrix=labelled[features], scale=pooled)
    common = output / "joint"
    fit, _ = fit_encoder(x=train, meta=labelled, settings=settings, directory=common)
    coord = encode(
        fit=fit, matrix=transform(matrix=wells[features], scale=pooled), device=settings["device"]
    )
    pooled.to_csv(common / "scale.tsv.gz", sep="\t")
    embedded = pd.DataFrame(coord, columns=[f"latent_{j + 1}" for j in range(coord.shape[1])])
    pd.concat([wells[META].reset_index(drop=True), embedded], axis=1).to_parquet(
        common / "coordinates.parquet", index=False
    )
    (output / "COMPLETE").write_text(
        "Validated against the 6,912 Dundee raw-profile query outcomes.\n"
    )


def main(*, argv: list[str] | None = None) -> None:
    """Run model fitting with named options on the selected device.

    Args:
        argv: Optional argument list for programmatic calls.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--dimensions", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = vars(parser.parse_args(argv))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    profiles = args.pop("profiles")
    output = args.pop("output_dir")
    run_models(profiles=profiles, output=output, settings=args)


if __name__ == "__main__":
    main()
