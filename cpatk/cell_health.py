"""Evaluate replicate-guide retrieval on nine published Cell Health well-profile plates."""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import pandas as pd

from cpatk.io import read_table, write_table
from cpatk.plate_retrieval import blocked_retrieval
from cpatk.reporting import make_html_report

PLATES = tuple(f"SQ000146{i}" for i in range(10, 19))
PREFIXES = ("Cells_", "Cytoplasm_", "Nuclei_")
LOG = logging.getLogger(__name__)


def evaluate_cell_health(*, data_dir: Path, output_dir: Path) -> Path:
    """Compare leave-one-plate-out guide retrieval with and without matched positions.

    Args:
        data_dir: Upstream directory with PLATE/PLATE_augmented.csv.gz for all nine plates.
        output_dir: Fresh directory for query results, denominators, input hashes and HTML.

    Returns:
        Path to the result table grouped by cell line and candidate-set definition.
    """
    tables, manifest = [], []
    for plate in PLATES:
        path = data_dir / plate / f"{plate}_augmented.csv.gz"
        table = read_table(path=path).rename(
            columns={
                "Image_Metadata_Plate": "Metadata_Plate",
                "Image_Metadata_Well": "Metadata_Well",
            }
        )
        if (
            not table["Metadata_Plate"].eq(plate).all()
            or table["Metadata_cell_line"].nunique() != 1
        ):
            raise ValueError(f"Inconsistent plate or cell-line annotation in {path}")
        manifest.append(
            {
                "plate": plate,
                "input": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "wells": len(table),
                "cell_line": table["Metadata_cell_line"].iloc[0],
            }
        )
        tables.append(table)
    feature_sets = [
        set(
            col
            for col in df.select_dtypes("number")
            if col.startswith(PREFIXES)
            and "Center_" not in col
            and "_Location_" not in col
            and "_Parent_" not in col
            and "_Children_" not in col
        )
        for df in tables
    ]
    features = sorted(set.intersection(*feature_sets))
    wells = pd.concat(tables, ignore_index=True)
    results = []
    for line, subset in wells.groupby("Metadata_cell_line", sort=True):
        for exclude in (False, True):
            LOG.info("Scoring %s with position exclusion %s", line, exclude)
            queries = blocked_retrieval(
                wells=subset,
                features=features,
                label="Metadata_pert_name",
                block="Metadata_Plate",
                exclude_labels=("EMPTY",),
                exclude_same_position=exclude,
            )
            results.append(
                queries.assign(
                    cell_line=line,
                    candidate_set=("other_plate_different_well" if exclude else "other_plate"),
                )
            )
    queries = pd.concat(results, ignore_index=True)
    counts = queries.groupby(["cell_line", "candidate_set"], as_index=False).agg(
        wells=("status", "size"), scored=("top1_credit", "count"), top1=("top1_credit", "mean")
    )
    means = (
        queries.loc[queries["status"].eq("scored")]
        .groupby(["cell_line", "candidate_set"], as_index=False)["expected"]
        .mean()
    )
    counts = counts.merge(means, on=["cell_line", "candidate_set"], how="left")
    # Give the HTML graphic a distinct label for every candidate-set comparison.
    counts.insert(0, "comparison", counts["cell_line"] + " / " + counts["candidate_set"])
    output_dir.mkdir(parents=True, exist_ok=False)
    summary = write_table(data_frame=counts, path=output_dir / "public_retrieval.tsv")
    rows = write_table(data_frame=queries, path=output_dir / "public_queries.tsv.gz")
    inputs = pd.DataFrame(manifest)
    provenance = write_table(data_frame=inputs, path=output_dir / "public_inputs.tsv")
    write_table(
        data_frame=pd.DataFrame({"feature": features}), path=output_dir / "public_features.tsv"
    )
    make_html_report(
        title="Cell Health replicate-guide retrieval",
        output_path=output_dir / "index.html",
        narrative=(
            f"{len(wells):,} measured wells on nine plates were assessed within cell line using "
            f"{len(features):,} shared morphology features. Each comparison excludes EMPTY wells."
        ),
        summary_tables={
            "Guide retrieval": counts,
            "Input plates": inputs,
            "Query status": queries.head(100),
        },
        table_paths={"Guide retrieval": summary, "Input plates": provenance, "Query status": rows},
        methods_text=(
            "Each test plate was scored against the other plates of the same cell line. The"
            " position sensitivity analysis excluded candidates with the same well address."
            " Expected retrieval uses the remaining guide-label frequencies per query. The"
            " query-status display previews the first 100 records. The linked table contains every"
            " query."
        ),
    )
    return summary


def main() -> None:
    """Run the public Cell Health reproducibility example from a local checkout.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    evaluate_cell_health(data_dir=args.data_dir, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
