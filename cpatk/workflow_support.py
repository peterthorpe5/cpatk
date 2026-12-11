"""File transformations shared by the Dundee Slurm workflows."""

from __future__ import annotations

import argparse
import gzip
import logging
import re
from itertools import islice
from pathlib import Path

import pandas as pd

from cpatk.io import read_table, write_table
from cpatk.latent_adapter import backend_run_succeeded

LOG = logging.getLogger(__name__)


def preview_gzip(*, source: Path, target: Path, lines: int) -> None:
    """Copy a bounded text preview from a compressed audit table.

    Args:
        source: Gzip input table.
        target: Destination text file.
        lines: Number of lines including the header.

    Returns:
        None.
    """
    if lines < 1:
        raise ValueError("lines must be positive")
    target.parent.mkdir(parents=True, exist_ok=True)
    with (
        gzip.open(source, "rt", encoding="utf-8") as handle,
        target.open("w", encoding="utf-8") as out,
    ):
        out.writelines(islice(handle, lines))


def split_sources(*, source: Path, target: Path) -> None:
    """Write a latent input table per source and its manifest.

    Args:
        source: Combined matrix with Metadata_Profile_Source.
        target: Output directory for gzip TSVs and the two manifests.

    Returns:
        None.
    """
    df = read_table(path=source)
    column = "Metadata_Profile_Source"
    if column not in df or df.empty or df[column].isna().any():
        raise ValueError("All latent rows require a source label.")
    groups = df.groupby(column, sort=False)
    labels = {key: re.sub(r"[^A-Za-z0-9_.-]+", "_", str(key)).strip("_.") for key in groups.groups}
    if not all(labels.values()) or len(set(labels.values())) != len(labels):
        raise ValueError("Source labels must have distinct, non-empty filenames.")
    records = []
    for key, group in groups:
        label = labels[key]
        path = write_table(data_frame=group, path=target / f"{label}.tsv.gz")
        records.append({"dataset": label, "path": str(path.resolve()), "n_rows": len(group)})
    manifest = pd.DataFrame(records)
    write_table(
        data_frame=manifest[["dataset", "path"]], path=target / "contrastive_learning_datasets.tsv"
    )
    write_table(data_frame=manifest, path=target / "contrastive_learning_dataset_split_summary.tsv")


def phenotype_labels(*, source: Path, target: Path, column: str) -> None:
    """Create one label per compound using the chosen annotation and existing fallbacks.

    Args:
        source: Study plate map.
        target: Output TSV of compound identifiers and labels.
        column: Preferred phenotype annotation column.

    Returns:
        None.
    """
    df = read_table(path=source)
    id_col = "cpd_id" if "cpd_id" in df else "Metadata_Compound"
    columns = list(
        dict.fromkeys(c for c in [column, "Library", "cpd_type", "Metadata_Compound"] if c in df)
    )
    if id_col not in df or not columns:
        raise ValueError("Cannot form compound and phenotype columns from the map.")
    clean = (
        df[columns]
        .astype("string")
        .apply(lambda s: s.str.strip())
        .replace(["", "nan", "None"], pd.NA)
    )
    out = pd.DataFrame(
        {"cpd_id": df[id_col].astype("string").str.strip(), "label": clean.bfill(axis=1).iloc[:, 0]}
    )
    out = out.dropna().drop_duplicates()
    out = out.loc[out["cpd_id"].ne("")]
    if out.empty or out["cpd_id"].duplicated().any():
        raise ValueError("Expected one unambiguous phenotype label per annotated compound.")
    write_table(data_frame=out, path=target)


def collect_tables(*, source: Path, target: Path) -> None:
    """Collect small scenario diagnostics into one TSV per measurement type.

    Args:
        source: Benchmark run directory with scenario subdirectories.
        target: Review bundle destination.

    Returns:
        None.
    """
    names = {
        "scenario_metric_summary": "scenario_metric_summary",
        "scenario_pass_fail": "scenario_pass_fail",
        "contrastive_learning_training_summary": "contrastive_learning_training_summary",
        "contrastive_learning_latent_diagnostics": "contrastive_learning_latent_diagnostics",
        "contrastive_learning_positive_label_report": "contrastive_learning_positive_label_reports",
        "contrastive_learning_split_report": "contrastive_learning_split_reports",
    }
    groups = sorted(p.parent for p in source.glob("*/scenario_metric_summary.tsv"))
    out = target / "combined_tables"
    for name, output in names.items():
        blocks = []
        for group in groups:
            path = group / f"{name}.tsv"
            if path.is_file() and path.stat().st_size:
                blocks.append(read_table(path=path).assign(scenario_dir=group.name))
        if blocks:
            write_table(
                data_frame=pd.concat(blocks, ignore_index=True), path=out / f"all_{output}.tsv"
            )
    decision = source / "synthetic_validation_decision_summary.tsv"
    if decision.is_file():
        df = read_table(path=decision)
        pattern = (
            r"scenario|decision|status|warning|failed|overfit|leak|compound|"
            r"dataset|batch|native|raw|pca|chance|fold"
        )
        write_table(data_frame=df.filter(regex=pattern), path=out / "decision_summary_compact.tsv")


def main() -> None:
    """Execute the file operation requested by a batch workflow.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--action", choices=["preview", "split", "status", "labels", "collect"], required=True
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--lines", type=int, default=101)
    parser.add_argument("--column", default="cpd_type")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    LOG.info("%s: %s", args.action, args.source)
    if args.action == "status":
        raise SystemExit(0 if backend_run_succeeded(run_status=read_table(path=args.source)) else 1)
    if args.target is None:
        parser.error("--target is required for this action")
    if args.action == "preview":
        preview_gzip(source=args.source, target=args.target, lines=args.lines)
    elif args.action == "split":
        split_sources(source=args.source, target=args.target)
    elif args.action == "labels":
        phenotype_labels(source=args.source, target=args.target, column=args.column)
    else:
        collect_tables(source=args.source, target=args.target)


if __name__ == "__main__":
    main()
