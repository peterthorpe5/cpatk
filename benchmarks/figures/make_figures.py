"""Regenerate the four editable CPATK manuscript figures directly from tab-separated evidence."""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import posixpath
import shutil
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import xlsxwriter
from lxml import etree
from xlsxwriter.utility import xl_range_abs

LOG = logging.getLogger(__name__)
C = "http://schemas.openxmlformats.org/drawingml/2006/chart"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
METHODS = ["Scaled features", "PCA", "CPATK encoder"]
COLOURS = ["#657C90", "#CC863E", "#00786D"]
LINES = ["A549", "ES2", "HCC44"]
SEEDS = {42, 101, 202, 303, 404}
DESIGNS = {
    "dose_series": "Dose series",
    "donor_response": "Donor response",
    "sparse_cells": "Sparse cells",
    "acquisition_null": "Acquisition null",
    "time_course": "Time course",
    "rare_phenotype": "Rare phenotype",
    "plate_confounded": "Plate-confounded",
    "missing_sites": "Missing sites",
    "control_plate": "Control plate",
    "paired_exports": "Paired exports",
}
SCENARIOS = {
    "clean_biology": "Clean biology",
    "medium_biology": "Medium biology",
    "weak_biology": "Weak biology",
    "batch_confounded_biology": "Batch-confounded biology",
    "strong_batch_confounding": "Strong batch",
    "compound_plate_confounding": "Compound–plate confounding",
    "label_noise_10pct": "10% label noise",
    "label_noise_25pct": "25% label noise",
    "high_missingness": "High missingness",
    "missing_compartment": "Missing compartment",
    "segmentation_outliers": "Segmentation outliers",
    "no_biology_negative_control": "No biology",
    "no_biology_high_batch_negative_control": "No biology / high batch",
}
TITLES = ["raw_assays", "synthetic_latent", "public_retrieval", "public_embedding"]


def figure_data(*, data: Path, figure: int) -> list[tuple[str, pd.DataFrame]]:
    """Read audited tables and build the ordered data for each chart panel.

    Args:
        data: Source TSV directory.
        figure: Manuscript figure number from 1 to 4.

    Returns:
        Named data frames, one per native chart.
    """
    if figure == 1:
        seeds = pd.read_table(data / "raw_seed_audit.tsv")
        if (
            set(seeds.design) != set(DESIGNS)
            or set(seeds.seed) != SEEDS
            or len(seeds) != 50
            or seeds.duplicated(["design", "seed"]).any()
        ):
            raise ValueError("Expected five distinct runs per raw design.")
        counts = seeds.groupby("design").scored.sum()
        if counts.loc["plate_confounded"] != 0:
            raise ValueError("Recheck the confounded design.")
        stats = seeds.groupby("design").top1.agg(["mean", "min", "max"])
        frame = stats.loc[[k for k in DESIGNS if k != "plate_confounded"]].copy()
        return [
            (
                "Compound retrieval",
                pd.DataFrame(
                    {
                        "Design": frame.index.map(DESIGNS),
                        "Mean": frame["mean"].to_numpy(),
                        "Lower distance": (frame["mean"] - frame["min"]).to_numpy(),
                        "Upper distance": (frame["max"] - frame["mean"]).to_numpy(),
                    }
                ),
            )
        ]
    if figure == 2:
        records = pd.read_table(data / "model_seed_audit.tsv")
        decisions = pd.read_table(data / "synthetic_validation_decision_summary.tsv").set_index(
            "scenario"
        )
        if (
            set(records.scenario) != set(SCENARIOS)
            or set(records.seed) != SEEDS
            or len(records) != 195
            or records.duplicated(["scenario", "seed", "method"]).any()
            or not records.validation.eq(96).all()
        ):
            raise ValueError("Incomplete synthetic model evidence.")
        mapping = {
            "raw_scaled_features": METHODS[0],
            "pca": METHODS[1],
            "cpatk_contrastive": METHODS[2],
        }
        joined = (
            records.assign(method=records.method.map(mapping))
            .groupby(["scenario", "method"])[["same_compound", "validation"]]
            .sum()
        )
        ratios = joined.same_compound.div(joined.validation).unstack().loc[list(SCENARIOS), METHODS]
        ratios.insert(
            0,
            "Scenario",
            [
                SCENARIOS[k] + (" *" if decisions.loc[k, "decision"] == "warn" else "")
                for k in ratios.index
            ],
        )
        return [("Held-out compound retrieval", ratios.reset_index(drop=True))]
    if figure == 3:
        table = pd.read_table(data / "by_line.tsv")
        if (
            len(table) != 18
            or not table.scored.eq(984).all()
            or table.duplicated(["cell_line", "method", "candidate_set"]).any()
        ):
            raise ValueError("Expected two complete three-method comparisons in three cell lines.")
        panels = []
        for rule, title in [
            ("other_plate", "A   All other-plate addresses"),
            ("other_plate_different_well", "B   Different well address"),
        ]:
            sub = table.loc[table.candidate_set.eq(rule)]
            frame = sub.pivot(index="cell_line", columns="method", values="retrieval").loc[
                LINES, METHODS
            ]
            frame["Chance"] = sub.groupby("cell_line").expected.mean()
            panels.append((title, frame.rename_axis("Cell line").reset_index()))
        return panels
    if figure == 4:
        records = pd.read_table(data / "display_coordinates.tsv.gz")
        if (
            len(records) != 3456
            or records.duplicated(["plate", "well"]).any()
            or not np.isfinite(records[["PC1", "PC2"]]).all().all()
        ):
            raise ValueError("Expected 3,456 identified finite projection points.")
        return [
            (line, records.loc[records.cell_line.eq(line)].reset_index(drop=True)) for line in LINES
        ]
    raise ValueError("Figure must be 1, 2, 3 or 4.")


def source_range(*, column: int, count: int) -> str:
    """Return an absolute Excel range for one series, below its column heading.

    Args:
        column: Zero-based worksheet column.
        count: Number of observations.

    Returns:
        Formula-style reference to the Data worksheet.
    """
    return "=Data!" + xl_range_abs(1, column, count, column)


def native_chart(
    *,
    figure: int,
    title: str,
    data: pd.DataFrame,
    variance: tuple[float, float],
    limits: tuple[float, float, float, float],
) -> tuple[bytes, bytes]:
    """Create an Office chart and its original, editable Excel workbook.

    Args:
        figure: Manuscript figure number.
        title: Panel heading.
        data: Raw values for one panel.
        variance: Fractions explained by the two display components.
        limits: Common PC1 and PC2 axis bounds for every embedding panel.

    Returns:
        The PowerPoint chart XML and embedded XLSX bytes.
    """
    buffer = io.BytesIO()
    workbook = xlsxwriter.Workbook(buffer, {"in_memory": True})
    workbook.formats[0].set_font_name("DejaVu Sans")
    sheet = workbook.add_worksheet("Data")
    kind = "scatter" if figure == 4 else "column" if figure == 3 else "bar"
    spec = {"type": kind}
    chart = workbook.add_chart(spec)
    font = {"name": "DejaVu Sans", "color": "#21363D", "size": 13}
    grid = {"visible": True, "line": {"color": "#DEE5E4", "width": 0.6}}
    chart.set_chartarea({"border": {"none": True}, "fill": {"color": "white"}})
    chart.set_plotarea({"border": {"none": True}})
    if figure == 4:
        for i, (label, mask, colour) in enumerate(
            [
                ("Guide-bearing", data.guide.ne("EMPTY"), "#418887"),
                ("EMPTY", data.guide.eq("EMPTY"), "#B96924"),
            ]
        ):
            x, y = 2 * i, 2 * i + 1
            block = data.loc[mask, ["PC1", "PC2"]]
            sheet.write_row(0, x, [label + " PC1", label + " PC2"])
            sheet.write_column(1, x, block.PC1.tolist())
            sheet.write_column(1, y, block.PC2.tolist())
            chart.add_series(
                {
                    "name": label,
                    "categories": source_range(column=x, count=len(block)),
                    "values": source_range(column=y, count=len(block)),
                    "line": {"none": True},
                    "marker": {
                        "type": "circle",
                        "size": 3,
                        "border": {"none": True},
                        "fill": {"color": colour, "transparency": 35},
                    },
                }
            )
        # Retain the identifiers alongside native X/Y series for individual-well inspection.
        for i, col in enumerate(["plate", "well", "guide", "PC1", "PC2"], start=5):
            sheet.write(0, i, col)
            sheet.write_column(1, i, data[col].tolist())
        chart.set_x_axis(
            {
                "name": f"PC1 ({variance[0]:.1%})",
                "min": limits[0],
                "max": limits[1],
                "num_format": "0.0",
                "num_font": font,
                "name_font": font,
                "major_gridlines": grid,
                "label_position": "low",
            }
        )
        chart.set_y_axis(
            {
                "name": f"PC2 ({variance[1]:.1%})",
                "min": limits[2],
                "max": limits[3],
                "num_format": "0.0",
                "num_font": font,
                "name_font": font,
                "major_gridlines": grid,
                "label_position": "low",
            }
        )
    else:
        for i, column in enumerate(data):
            sheet.write(0, i, column)
            sheet.write_column(1, i, data[column].tolist())
        for i, label in enumerate(["Mean"] if figure == 1 else METHODS, start=1):
            series = {
                "name": ["Data", 0, i],
                "categories": source_range(column=0, count=len(data)),
                "values": source_range(column=i, count=len(data)),
                "fill": {"color": COLOURS[2] if figure == 1 else COLOURS[i - 1]},
                "border": {"none": True},
                "gap": 75 if figure != 2 else 40,
            }
            if figure == 1:
                series["x_error_bars"] = {
                    "type": "custom",
                    "plus_values": source_range(column=3, count=len(data)),
                    "minus_values": source_range(column=2, count=len(data)),
                    "plus_data": data.iloc[:, 3].tolist(),
                    "minus_data": data.iloc[:, 2].tolist(),
                    "line": {"color": "#203D43", "width": 1.8},
                }
            chart.add_series(series)
        axis_numeric = {
            "min": 0,
            "max": 0.25 if figure == 3 else 1,
            "major_unit": 0.05 if figure == 3 else 0.2,
            "num_format": "0%",
            "num_font": font,
            "name_font": font,
            "major_gridlines": grid,
            "name": "Same-guide retrieval" if figure == 3 else "Same-compound retrieval",
        }
        axis_categories = {
            "num_font": font,
            "name_font": font,
            "major_gridlines": {"visible": False},
        }
        if figure == 3:
            line_chart = workbook.add_chart({"type": "line"})
            line_chart.add_series(
                {
                    "name": ["Data", 0, 4],
                    "categories": source_range(column=0, count=3),
                    "values": source_range(column=4, count=3),
                    "line": {"color": "#40474D", "dash_type": "dash", "width": 2},
                }
            )
            chart.combine(line_chart)
            chart.set_x_axis(axis_categories)
            chart.set_y_axis(axis_numeric)
        else:
            chart.set_x_axis(axis_numeric)
            chart.set_y_axis({**axis_categories, "reverse": True})
    if figure >= 3:
        chart.set_title({"name": title, "name_font": {**font, "bold": True, "size": 17}})
    else:
        chart.set_title({"none": True})
    chart.set_legend(
        {"none": True} if figure == 1 else {"position": "bottom", "font": {**font, "size": 11}}
    )
    sheet.set_column(0, 12, 20)
    sheet.insert_chart("P2", chart)
    workbook.close()
    contents = buffer.getvalue()
    with ZipFile(io.BytesIO(contents)) as archive:
        xml = etree.fromstring(archive.read("xl/charts/chart1.xml"))
    ext = etree.Element(f"{{{C}}}externalData", {f"{{{R}}}id": "rId1"})
    etree.SubElement(ext, f"{{{C}}}autoUpdate", val="0")
    entry = xml.find(f"{{{C}}}printSettings")
    if entry is None:
        xml.append(ext)
    else:
        entry.addprevious(ext)
    return etree.tostring(xml, xml_declaration=True, encoding="UTF-8", standalone=True), contents


def make_deck(*, data: Path, templates: Path, output: Path, figure: int) -> Path:
    """Populate an editable PowerPoint layout with the corresponding measured data.

    Args:
        data: Directory of audited source tables.
        templates: Supplied editable one-slide layout files.
        output: Destination directory.
        figure: Figure number.

    Returns:
        Path to the completed single-figure PowerPoint.
    """
    panels = figure_data(data=data, figure=figure)
    variance = (0.0, 0.0)
    limits = (-1.0, 1.0, -1.0, 1.0)
    if figure == 4:
        variance = tuple(pd.read_table(data / "display_variance.tsv").variance_fraction)
        joined = pd.concat([frame for _, frame in panels])
        limits = tuple(
            v
            for col in ["PC1", "PC2"]
            for v in (np.floor(joined[col].min() * 5) / 5, np.ceil(joined[col].max() * 5) / 5)
        )
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"Figure_{figure}_{TITLES[figure - 1]}.pptx"
    with (
        ZipFile(templates / f"Figure_{figure}.pptx") as source,
        tempfile.NamedTemporaryFile(dir=output, suffix=".pptx", delete=False) as handle,
    ):
        temp = Path(handle.name)
        try:
            changes = {}
            updates = {}
            provenance_file = data / "benchmark_sources.json"
            if provenance_file.is_file():
                sources = json.loads(provenance_file.read_text(encoding="utf-8"))
                for stage, example_job in [("raw", 692514), ("latent", 692515), ("public", 693425)]:
                    record = sources[stage]
                    job = record.get("slurm_job_id")
                    origin = f"Slurm job {job}" if job else f"Local {stage} benchmark"
                    updates[f"Dundee job {example_job}"] = origin
            if figure >= 3:
                provenance = json.loads((data / "run.json").read_text(encoding="utf-8"))
                job = provenance.get("slurm_job_id")
                device = provenance["device"].upper()
                updates["local CPU"] = f"Slurm job {job} ({device})" if job else f"local {device}"
            if updates:
                notes_part = "ppt/notesSlides/notesSlide1.xml"
                note = etree.fromstring(source.read(notes_part))
                for span in note.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}t"):
                    for old, new in updates.items():
                        if span.text:
                            span.text = span.text.replace(old, new)
                changes[notes_part] = etree.tostring(note, encoding="UTF-8", xml_declaration=True)

            for i, (title, frame) in enumerate(panels, start=1):
                base = "ppt/slides/charts"
                chartpart = f"{base}/chart{i}.xml"
                rel = etree.fromstring(source.read(f"{base}/_rels/chart{i}.xml.rels"))
                item = next(r for r in rel if r.get("Type", "").endswith("/package"))
                xml, book = native_chart(
                    figure=figure, title=title, data=frame, variance=variance, limits=limits
                )
                if item.get("Id") != "rId1":
                    obj = etree.fromstring(xml)
                    obj.find(f"{{{C}}}externalData").set(f"{{{R}}}id", item.get("Id"))
                    xml = etree.tostring(
                        obj, encoding="UTF-8", xml_declaration=True, standalone=True
                    )
                changes[chartpart] = xml
                address = item.get("Target")
                workbook = (
                    address.lstrip("/")
                    if address.startswith("/")
                    else posixpath.normpath(posixpath.join(base, address))
                )
                if workbook not in source.namelist():
                    raise ValueError("Missing chart workbook in layout.")
                changes[workbook] = book
            with ZipFile(handle, "w", ZIP_DEFLATED) as final:
                for name in source.namelist():
                    final.writestr(name, changes.get(name) or source.read(name))
            handle.flush()
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)
    LOG.info("Wrote %s", target)
    return target


def render_print(*, deck: Path, office: str) -> None:
    """Render the actual editable slide to vector PDF/SVG and 300 dpi PNG.

    Args:
        deck: Generated editable figure.
        office: LibreOffice or soffice executable.

    Returns:
        None.
    """
    import pymupdf

    with tempfile.TemporaryDirectory() as name:
        scratch = Path(name)
        subprocess.run(
            [
                office,
                "-env:UserInstallation=" + (scratch / "profile").as_uri(),
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(scratch),
                str(deck.resolve()),
            ],
            check=True,
            capture_output=True,
            timeout=180,
        )
        pdf = scratch / deck.with_suffix(".pdf").name
        with pymupdf.open(pdf) as doc:
            if len(doc) != 1:
                raise ValueError("Expected exactly one printable figure.")
            page = doc[0]
            page.get_pixmap(dpi=300).save(deck.with_suffix(".png"))
            deck.with_suffix(".svg").write_text(
                page.get_svg_image(text_as_path=False), encoding="utf-8"
            )
        shutil.copyfile(pdf, deck.with_suffix(".pdf"))


def main(*, argv: list[str] | None = None) -> None:
    """Regenerate the selected figures with named arguments.

    Args:
        argv: Optional argument list for scripts and tests.

    Returns:
        None.
    """
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=here / "data")
    parser.add_argument("--templates-dir", type=Path, default=here / "templates")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--figure", type=int, choices=range(1, 5), action="append")
    parser.add_argument("--office", help="LibreOffice executable; also emit PDF, SVG and PNG.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    for number in args.figure or [1, 2, 3, 4]:
        deck = make_deck(
            data=args.data_dir, templates=args.templates_dir, output=args.output_dir, figure=number
        )
        if args.office:
            render_print(deck=deck, office=args.office)


if __name__ == "__main__":
    main()
