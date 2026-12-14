"""Build a self-contained HTML report from a completed CPATK public-profile run."""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import logging
from pathlib import Path
from string import Template

import matplotlib.pyplot as plt
import pandas as pd
from public_plots import (
    LINES,
    METHODS,
    RULES,
    plot_embedding,
    plot_public,
    project_common,
)

from cpatk.explorer import profile_explorer

LOG = logging.getLogger(__name__)


def embedded_plot(*, figure, description: str) -> str:
    """Encode a Matplotlib figure for offline use and release it.

    Args:
        figure: Completed Matplotlib figure.
        description: Text alternative for the image.

    Returns:
        An accessible HTML image element.
    """
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=145, facecolor="white")
    plt.close(figure)
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f'<img alt="{html.escape(description, quote=True)}" src="data:image/png;base64,{data}">'


def download_link(*, path: Path, label: str) -> str:
    """Embed one original result file as a downloadable link.

    Args:
        path: Existing result table or provenance file.
        label: Visible link text.

    Returns:
        An HTML link independent of adjacent files.
    """
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        f'<a download="{html.escape(path.name)}" '
        f'href="data:application/octet-stream;base64,{payload}">{html.escape(label)}</a>'
    )


def build_report(*, root: Path, output: Path) -> None:
    """Validate the finished stages and publish the complete offline evidence report.

    Args:
        root: Run directory containing models and profiles.
        output: Destination for the standalone HTML file.

    Returns:
        None.
    """
    models, profiles = root / "models", root / "profiles"
    for stage in [models, profiles]:
        if not (stage / "COMPLETE").is_file():
            raise ValueError(f"Incomplete analysis stage: {stage.name}")
    meta = json.loads((models / "run.json").read_text())
    lines = pd.read_table(models / "by_line.tsv")
    plates = pd.read_table(models / "by_plate.tsv")
    fits = pd.read_table(models / "outer_fits.tsv")
    cov = pd.read_table(profiles / "coverage.tsv")
    coordinates = pd.read_parquet(models / "joint" / "coordinates.parquet")
    training = pd.read_table(models / "joint" / "training.tsv").iloc[0]
    if (
        set(lines.cell_line) != set(LINES)
        or len(lines) != 18
        or len(plates) != 54
        or set(lines.method) != set(METHODS)
        or set(lines.candidate_set) != set(RULES)
        or not lines.scored.eq(984).all()
        or fits.test_plate.nunique() != 9
        or set(fits.test_plate) != set(cov.plate)
        or len(cov) != 9
        or len(coordinates) != 3456
        or sum(c.startswith("latent_") for c in coordinates) != meta["dimensions"]
    ):
        raise ValueError("Incomplete cohort, method, fold or coordinate evidence.")
    query_evidence = pd.read_table(models / "heldout_queries.tsv.gz")
    scored = query_evidence.loc[query_evidence.status.eq("scored")]
    guide_scores = scored.groupby(
        ["cell_line", "method", "candidate_set", "guide"], as_index=False
    ).agg(
        scored=("top1_credit", "size"),
        match_credit=("top1_credit", "sum"),
        retrieval=("top1_credit", "mean"),
        expected=("expected", "mean"),
    )
    guide_scores.to_csv(models / "by_guide.tsv.gz", sep="\t", index=False)
    macro = guide_scores.groupby(["cell_line", "method", "candidate_set"], as_index=False).agg(
        guides=("guide", "size"),
        guide_mean_retrieval=("retrieval", "mean"),
        guide_mean_chance=("expected", "mean"),
    )
    macro.to_csv(models / "equal_guide_weights.tsv", sep="\t", index=False)
    macro_view = (
        macro.loc[macro.candidate_set.eq(RULES[1])]
        .pivot(index="cell_line", columns="method", values="guide_mean_retrieval")
        .loc[LINES, METHODS]
    )
    macro_html = (
        macro_view.rename_axis(index="Cell line", columns=None)
        .reset_index()
        .to_html(index=False, border=0, float_format=lambda v: f"{v:.2%}")
    )
    projection, variance = project_common(coordinates=coordinates)
    projection.to_csv(models / "joint" / "display_coordinates.tsv.gz", sep="\t", index=False)
    pd.DataFrame({"component": ["PC1", "PC2"], "variance_fraction": variance}).to_csv(
        models / "joint" / "display_variance.tsv", sep="\t", index=False
    )
    plot1 = embedded_plot(
        figure=plot_public(summary=lines),
        description=(
            "Guide retrieval rates in each cell line for three methods "
            "under two address rules. Exact values follow."
        ),
    )
    plot2 = embedded_plot(
        figure=plot_embedding(projected=projection, variance=variance),
        description=(
            "The same two components of the common embedding for every well, "
            "divided by cell line. Guide-bearing and EMPTY wells use different colours."
        ),
    )
    table = lines.copy()
    table["Matches / scored"] = [f"{m:g} / {n}" for m, n in zip(table.match_credit, table.scored)]
    table["Observed"] = table.retrieval.map("{:.2%}".format)
    table["Chance"] = table.expected.map("{:.2%}".format)
    table["Address"] = table.candidate_set.map(dict(zip(RULES, ["Any", "Different"])))
    table = table.rename(columns={"cell_line": "Cell line", "method": "Representation"})[
        ["Cell line", "Address", "Representation", "Matches / scored", "Observed", "Chance"]
    ].sort_values(["Address", "Cell line", "Representation"])
    pred = pd.read_table(profiles / "plate_prediction.tsv").set_index("cell_line").balanced_accuracy
    pairs = pd.read_table(profiles / "replicate_summary.tsv").query("cross_plate")
    repl = pairs.pivot(index="cell_line_1", columns="different_address", values="median")
    qc = pd.DataFrame(
        {
            "Balanced plate accuracy": pred,
            "Same address": repl[False],
            "Different address": repl[True],
        }
    )
    qc["Balanced plate accuracy"] = qc["Balanced plate accuracy"].map("{:.1%}".format)
    qc = (
        qc.rename_axis("Cell line")
        .reset_index()
        .to_html(index=False, float_format=lambda v: f"{v:.3f}", border=0)
    )
    diag = pd.read_table(profiles / "final_matrix_validation.tsv.gz")
    pc = pd.read_table(profiles / "pca_variance.tsv").explained_variance_ratio
    stability = pd.read_table(profiles / "cluster_stability.tsv").iloc[0].mean_adjusted_rand_index
    neighbourhood = pd.read_table(
        profiles / "neighbour_stability.tsv"
    ).mean_neighbour_jaccard.median()
    sep = plates.query(
        "candidate_set == 'other_plate_different_well' and method == 'CPATK encoder'"
    ).copy()
    sep["Matches"] = sep.match_credit.map("{:g}".format)
    sep["Retrieval"] = sep.retrieval.map("{:.2%}".format)
    sep = sep.rename(
        columns={"cell_line": "Cell line", "plate": "Held-out plate", "scored": "Scored"}
    )[["Cell line", "Held-out plate", "Matches", "Scored", "Retrieval"]]
    audit = pd.read_table(models / "public_verification.tsv")
    if (
        set(audit.representation) != set(METHODS)
        or len(audit) != 3
        or not audit.verified_query_records.eq(6912).all()
        or not audit.status.eq("verified").all()
    ):
        raise ValueError("The independent query recount is incomplete.")
    files = [
        (models / "public_verification.tsv", "Independent recount of all three methods"),
        (models / "by_guide.tsv.gz", "Retrieval for every guide"),
        (models / "equal_guide_weights.tsv", "Equal-weight guide means"),
        (
            profiles / "transformation_value_diagnostics.tsv.gz",
            "Numerical ranges before and after scaling",
        ),
        (models / "heldout_queries.tsv.gz", "All 20,736 query records (TSV.GZ)"),
        (models / "by_line.tsv", "Guide retrieval by cell line"),
        (models / "by_plate.tsv", "Guide retrieval by plate"),
        (models / "outer_fits.tsv", "Nine fit records"),
        (models / "joint" / "display_coordinates.tsv.gz", "Common projection, all wells"),
        (models / "joint" / "display_variance.tsv", "Projection variance"),
        (models / "joint" / "training.tsv", "Pooled fit"),
        (profiles / "replicate_summary.tsv", "Replicate correlations"),
        (profiles / "plate_prediction.tsv", "Plate classification"),
        (profiles / "coverage.tsv", "Profile coverage"),
        (profiles / "plate_layout.tsv", "Plate layout"),
        (profiles / "pc_associations.tsv", "Metadata and PCs"),
        (profiles / "cluster_stability.tsv", "Cluster stability"),
        (profiles / "neighbour_stability.tsv", "Neighbour stability"),
        (profiles / "preprocessing_decision_log.tsv.gz", "Preprocessing decisions"),
        (profiles / "final_matrix_validation.tsv.gz", "Matrix diagnostics"),
        (models / "inputs.tsv", "Nine input checksums"),
        (models / "run.json", "Run provenance"),
    ]
    links = "".join(download_link(path=p, label=line_name) for p, line_name in files)
    place = (
        f"Dundee Slurm job {meta['slurm_job_id']}"
        if meta["slurm_job_id"]
        else "Local Linux execution"
    )
    info = html.escape(
        f"CPATK {meta['cpatk']} · {place} · {meta['device'].upper()} · "
        f"PyTorch {meta['torch']} · seed {meta['seed']}"
    )
    extremes = pd.read_table(profiles / "transformation_value_diagnostics.tsv.gz")
    notes = extremes.to_html(
        index=False, border=0, float_format=lambda v: f"{v:.3g}"
    ) + diag.to_html(index=False, border=0, float_format=lambda v: f"{v:.3g}")
    report_template = Path(__file__).with_name("report_template.html")
    doc = Template(report_template.read_text(encoding="utf-8")).substitute(
        provenance=info,
        dimension=meta["dimensions"],
        retrieval_plot=plot1,
        retrieval_table=table.to_html(index=False, border=0),
        plate_table=sep.to_html(index=False, border=0),
        guide_table=macro_html,
        wells=format(cov.retained_wells.sum(), ","),
        retained_features=format(cov.retained_features.iloc[0], ","),
        input_features=format(cov.input_features.iloc[0], ","),
        pc1=format(pc.iloc[0], ".1%"),
        pc2=format(pc.iloc[1], ".1%"),
        diagnostic_table=qc,
        ari=format(stability, ".3f"),
        jaccard=format(neighbourhood, ".3f"),
        diagnostics=notes,
        embedding_plot=plot2,
        explorer=profile_explorer(table=coordinates),
        projection_variance=format(sum(variance), ".1%"),
        optimisation_wells=int(fits.optimisation_wells.min()),
        internal_wells=int(fits.stopping_wells.min()),
        epochs=meta["epochs"],
        patience=meta["patience"],
        min_epochs=int(fits.epochs_completed.min()),
        max_epochs=int(fits.epochs_completed.max()),
        common_epochs=int(training.epochs_completed),
        common_checkpoint=int(training.best_epoch),
        revision=html.escape(meta["upstream_revision"]),
        links=links,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(doc, encoding="utf-8")
    temporary.replace(output)
    LOG.info("Saved %s", output)


def main(*, argv: list[str] | None = None) -> None:
    """Build the report using named command-line options.

    Args:
        argv: Optional argument list for programmatic calls.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    build_report(root=args.run_dir, output=args.output)


if __name__ == "__main__":
    main()
