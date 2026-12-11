"""Assemble the independent validation experiments into a portable CPATK HTML report."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cpatk.io import read_table
from cpatk.reporting import make_html_report


def build_validation_report(*, evidence_dir: Path, output: Path) -> Path:
    """Summarise raw, latent and public-profile experiments from their numerical results.

    Args:
        evidence_dir: Directory holding the current raw, latent and public validation TSVs.
        output: Standalone HTML file to write with compressed evidence tables.

    Returns:
        Path to the generated report.
    """
    raw = read_table(path=evidence_dir / "assay_runs.tsv")
    decisions = read_table(path=evidence_dir / "synthetic_validation_decision_summary.tsv")
    public = read_table(path=evidence_dir / "public_retrieval.tsv")
    public["comparison"] = public["cell_line"] + public["candidate_set"].map(
        {
            "other_plate": " · other plates",
            "other_plate_different_well": " · other plates, different address",
        }
    )
    stats = pd.DataFrame(
        {
            "item": [
                "Raw-assay designs",
                "Raw-assay runs",
                "Image sites checked",
                "Model runs",
                "Measured wells",
                "Public plates",
            ],
            "value": [
                raw["design"].nunique(),
                len(raw),
                f"{raw['sites'].sum():,}",
                decisions["n_seeds"].sum(),
                f"{public.loc[public['candidate_set'].eq('other_plate'), 'wells'].sum():,}",
                len(read_table(path=evidence_dir / "public_inputs.tsv")),
            ],
        }
    )
    raw_summary = read_table(path=evidence_dir / "assay_designs.tsv")
    raw_summary["design"] = raw_summary["design"].str.replace("_", " ")
    strict = public.loc[public["candidate_set"].eq("other_plate_different_well"), "top1"]
    observed = raw_summary.set_index("design")["top1"].get("dose series")
    overview = (
        f"{raw['design'].nunique()} raw-assay designs, {len(decisions)} model scenarios "
        f"and {public['cell_line'].nunique()} measured cell lines were evaluated. "
    )
    if pd.notna(observed):
        overview += (
            f"In the dose series, {observed:.1%} of treated wells retrieved their "
            "compound on another plate. "
        )
    if not strict.dropna().empty:
        overview += (
            f"In measured profiles, same-guide retrieval ranged from {strict.min():.1%} "
            f"to {strict.max():.1%} when candidates had a different well address."
        )
    tables = {
        "Run summary": stats,
        "Raw assays by design": raw_summary,
        "Measured Cell Health profiles": public,
        "Latent benchmark decisions": decisions,
        "Raw assay measurements by seed": raw,
        "Latent benchmark checks by seed": read_table(
            path=evidence_dir / "synthetic_pass_fail_summary.tsv"
        ),
        "Latent metric measurements": read_table(
            path=evidence_dir / "synthetic_metric_summary.tsv.gz"
        ),
        "Public plate provenance": read_table(path=evidence_dir / "public_inputs.tsv"),
        "Public query measurements": read_table(path=evidence_dir / "public_queries.tsv.gz"),
    }
    return make_html_report(
        title="Cell Painting validation",
        output_path=output,
        summary_tables=tables,
        embed_tables=True,
        max_table_rows=14,
        narrative=overview,
        warnings=[
            "Plate-confounded treatments have no eligible same-label candidate on another "
            "plate. Their retrieval is undefined. The design table gives the denominator."
        ],
        methods_text="Raw assays use independent plate layouts across seeds. "
        "Identity and aggregation "
        "checks compare built sites with truth recorded as objects are generated. "
        "Top-one retrieval compares physical wells with eligible wells on other plates. "
        "The orange marker is the mean same-label frequency in those candidate pools.\n\n"
        "For the published Cell Health profiles, queries and candidates come from the "
        "same cell line. EMPTY wells are excluded. The second comparison removes wells "
        "at the same address. This changes the set of eligible labels as well as the "
        "opportunity to match a repeated position.\n\n"
        "For the simulation benchmark, each representation uses the same training "
        "membership. Training data determine imputation, scale and PCA axes. The native "
        "encoder uses training identity labels and the validation loss for model "
        "selection. The table reports mean validation-to-training retrieval over five "
        "seeds. These scores concern previously seen compounds.",
    )


def main() -> None:
    """Generate the validation report from named input and output paths.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build_validation_report(evidence_dir=args.evidence_dir, output=args.output)


if __name__ == "__main__":
    main()
