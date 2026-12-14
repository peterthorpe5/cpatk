"""Regenerate the two CPATK workflow schematics and the compound-level results figure."""

from __future__ import annotations

import argparse
import io
import logging
import shutil
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import xlsxwriter
from lxml import etree as et
from make_figures import C, R, render_print, source_range

ROOT = Path(__file__).resolve().parent
INK = "163440"
TEAL = "007669"
MUTED = "405F6C"
PALE = "DBE8E9"
AMBER = "AB541D"
BLUE = "365B9B"
WHITE = "FFFFFF"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
KEYS = ["improved", "tied", "worsened"]
NAMES = ["Scheme_1_workflow", "Scheme_2_holdouts", "Figure_5_compounds"]
SHEET = "S08_paired_compound_differences.tsv"
LOG = logging.getLogger(__name__)


class Canvas:
    """Place editable elements from the supplied Office layout at pixel coordinates."""

    def __init__(self, *, layout: bytes):
        """Load a one-slide layout and extract the named editable source objects.

        Args:
            layout: XML bytes of the supplied PowerPoint slide.

        Returns:
            None.
        """
        self.root = et.fromstring(layout)
        self.tree = self.root.find(".//" + P + "spTree")
        self.objects = {}
        for shape in self.tree.findall(P + "sp"):
            name = shape.find(".//" + P + "cNvPr").get("name").removeprefix("Source_")
            self.objects[name] = shape
            self.tree.remove(shape)
        self.counter = 100

    def place(
        self,
        *,
        name: str,
        x: float,
        y: float,
        w: float,
        h: float,
        kind: str = "textbox",
        text: str = "",
        colour: str = INK,
        fill: str = "",
        size: float = 16,
        bold: bool = False,
        align: str = "l",
    ):
        """Set a native Office object's geometry, fill, text and accessible selection name.

        Args:
            name: Human-readable label for the selection pane.
            x: Left coordinate in pixels.
            y: Top coordinate in pixels.
            w: Object width in pixels.
            h: Object height in pixels.
            kind: Name of the native source object.
            text: Optional single-line text, editable in PowerPoint.
            colour: Six-digit RGB text colour.
            fill: Six-digit solid background, or empty for transparency.
            size: Font size in points.
            bold: Whether to use a heavy font weight.
            align: Office horizontal alignment code.

        Returns:
            None.

        Raises:
            ValueError: The requested object crosses the artboard edge.
        """
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > 1280 or y + h > 720:
            raise ValueError(f"Object beyond figure boundary: {name}")
        self.counter += 1
        obj = deepcopy(self.objects[kind])
        ident = obj.find(".//" + P + "cNvPr")
        ident.clear()
        ident.set("id", str(self.counter))
        ident.set("name", name)
        obj.find(".//" + P + "cNvSpPr").clear()
        props = obj.find(P + "spPr")
        offset = props.find(A + "xfrm/" + A + "off")
        extent = props.find(A + "xfrm/" + A + "ext")
        for part, field, val in [
            (offset, "x", x),
            (offset, "y", y),
            (extent, "cx", w),
            (extent, "cy", h),
        ]:
            part.set(field, str(round(9525 * val)))
        for node in [*props.findall(A + "noFill"), *props.findall(A + "solidFill")]:
            props.remove(node)
        layer = et.Element(A + ("solidFill" if fill else "noFill"))
        if fill:
            et.SubElement(layer, A + "srgbClr", val=fill)
        props.insert(2, layer)
        body = obj.find(P + "txBody")
        if body is not None:
            obj.remove(body)
        if text:
            body = et.SubElement(obj, P + "txBody")
            attr = et.SubElement(
                body,
                A + "bodyPr",
                wrap="none",
                anchor="ctr",
                lIns="0",
                rIns="0",
                tIns="0",
                bIns="0",
            )
            et.SubElement(attr, A + "noAutofit")
            et.SubElement(body, A + "lstStyle")
            para = et.SubElement(body, A + "p")
            et.SubElement(para, A + "pPr", algn=align)
            run = et.SubElement(para, A + "r")
            style = et.SubElement(
                run, A + "rPr", lang="en-GB", sz=str(round(100 * size)), b=str(int(bold))
            )
            et.SubElement(et.SubElement(style, A + "solidFill"), A + "srgbClr", val=colour)
            et.SubElement(style, A + "latin", typeface="Arial")
            et.SubElement(run, A + "t").text = text
        self.tree.append(obj)

    def label(
        self,
        *,
        x: float,
        y: float,
        text: str,
        w: float = 365,
        size: float = 16,
        colour: str = INK,
        bold: bool = False,
        centre: bool = False,
    ):
        """Write a single line of editable figure text.

        Args:
            x: Left coordinate in pixels.
            y: Top coordinate in pixels.
            text: Text shown to the reader.
            w: Available horizontal space in pixels.
            size: Font size in points.
            colour: Six-digit RGB text colour.
            bold: Whether to use bold type.
            centre: Whether to centre the line within its width.

        Returns:
            None.
        """
        self.place(
            name=text[:54],
            x=x,
            y=y,
            w=w,
            h=size * 1.7,
            text=text,
            size=size,
            colour=colour,
            bold=bold,
            align="ctr" if centre else "l",
        )

    def rule(self, *, y: float):
        """Separate figure panels with a horizontal rule.

        Args:
            y: Vertical position of the rule in pixels.

        Returns:
            None.
        """
        self.place(name="Panel boundary", kind="rect", x=38, y=y, w=1204, h=2, fill="BFD4D5")


def workflow(*, slide: Canvas) -> str:
    """Draw the raw-measurement and existing-profile routes through a CPATK project.

    Args:
        slide: Empty editable artboard.

    Returns:
        Provenance note identifying the illustrative values and implementation.
    """
    slide.label(
        x=38,
        y=18,
        w=1200,
        text="From CellProfiler measurements to a retrieval report",
        size=27,
        bold=True,
    )
    slide.rule(y=81)
    for x, title in [
        (38, "1   Link objects to fields"),
        (455, "2   Combine fields by well"),
        (874, "3   Build the profile matrix"),
    ]:
        slide.label(x=x, y=99, text=title, size=18, bold=True, colour=TEAL)
    for j, (values, med) in enumerate([([2, 4, 6], 4), ([5, 6, 8, 9, 10], 8)]):
        y = 163 + 77 * j
        slide.label(x=38, y=y + 1, text=f"Site {j + 1}", w=72, size=15, bold=True)
        for i, v in enumerate(values):
            slide.place(
                name=f"Site {j + 1} object {i + 1}",
                kind="ellipse",
                x=115 + i * 37,
                y=y,
                w=33,
                h=33,
                text=str(v),
                align="ctr",
                size=14,
                bold=True,
                colour=WHITE,
                fill=TEAL if v == med else MUTED,
            )
        slide.label(x=310, y=y + 1, w=90, text=f"→  {med}", bold=True, colour=TEAL, size=16)
    for r in range(4):
        slide.label(x=454, y=141 + 36 * r, w=24, text="ABCD"[r], size=13, colour=MUTED)
        for c in range(6):
            active = (r, c) == (1, 2)
            slide.place(
                name=f"Plate P1, well {'ABCD'[r]}{c + 1:02d}",
                x=480 + c * 36,
                y=139 + r * 36,
                kind="ellipse",
                w=29,
                h=29,
                fill=TEAL if active else PALE,
                text="6" if active else "",
                align="ctr",
                size=13,
                colour=WHITE,
                bold=True,
            )
    slide.label(x=711, y=163, text="P1 · B03", size=16, bold=True, w=130)
    slide.label(x=711, y=207, text="(4 + 8) / 2", size=15, w=132)
    slide.label(x=711, y=242, text="= 6", size=17, colour=TEAL, bold=True, w=100)
    for i, name in enumerate(["P1 · B02", "P1 · B03", "P1 · B04", "P1 · B05"]):
        slide.label(
            x=873,
            y=145 + i * 34,
            w=107,
            text=name,
            bold=i == 1,
            size=14,
            colour=TEAL if i == 1 else MUTED,
        )
        for j, shade in enumerate(["143202", "324131", "203120", "031212"][i]):
            value = (i, j) == (1, 0)
            slide.place(
                name=f"{name} measurement {j + 1}",
                kind="rect",
                x=982 + 42 * j,
                y=144 + 34 * i,
                w=39,
                h=30,
                fill=["E7F1F0", "C8E1DF", "84BDB6", TEAL, "365B70"][int(shade)],
                text="6" if value else "",
                align="ctr",
                size=14,
                colour=WHITE,
                bold=True,
            )
    for x in (385, 816):
        slide.place(
            name="Next processing step", kind="rightArrow", x=x, y=201, w=42, h=22, fill=AMBER
        )
    for x, lines in [
        (38, ["Each number is one measurement.", "Take its median within each site."]),
        (455, ["Use the median of site medians.", "Each observed site counts once."]),
        (874, ["Keep features shared across sources.", "Existing well profiles enter here."]),
    ]:
        for i, line in enumerate(lines):
            slide.label(
                x=x, y=308 + i * 30, w=388, text=line, size=15, colour=INK if not i else MUTED
            )
    slide.rule(y=392)
    for x, title, lines in [
        (
            38,
            "4   Check the design",
            [
                "Audit keys, counts and controls.",
                "Separate the test plate or drug",
                "before learning transformations.",
            ],
        ),
        (
            455,
            "5   Compare representations",
            [
                "Fit scaling on reference profiles.",
                "Compare scaled features, PCA",
                "and the encoder on the same split.",
            ],
        ),
        (
            874,
            "6   Report eligible matches",
            [
                "Show the observed rate and chance.",
                "Keep the status of each query with",
                "the HTML report and linked tables.",
            ],
        ),
    ]:
        slide.label(x=x, y=419, text=title, size=18, bold=True, colour=TEAL)
        for i, line in enumerate(lines):
            slide.label(x=x, y=480 + 33 * i, w=386, text=line, size=15.5)
    for x in (388, 807):
        slide.place(
            name="Next analysis step", kind="rightArrow", x=x, y=509, w=37, h=19, fill=AMBER
        )
    slide.rule(y=606)
    slide.label(
        x=38,
        y=634,
        w=1200,
        size=16.5,
        colour=MUTED,
        text="The project command scores scaled features. "
        "PCA and encoder comparisons use separate benchmark fits.",
    )
    return (
        "Illustrative field measurements and matrix. Source: cpatk/project.py, merging.py, "
        "plate_retrieval.py and benchmarks/. Plate and matrix are schematic subsets."
    )


def holdouts(*, slide: Canvas) -> str:
    """Show the two scientifically distinct tests using annotated subsets of the candidate banks.

    Args:
        slide: Empty editable artboard.

    Returns:
        Notes on the eligibility definitions used in the public comparisons.
    """
    slide.label(x=38, y=18, w=1200, size=27, bold=True, text="What counts as an independent match?")
    slide.rule(y=79)
    slide.label(
        x=38,
        y=94,
        w=1170,
        size=20,
        colour=TEAL,
        bold=True,
        text="A    Cell Health     /     Hold out one plate within each cell line",
    )
    for idx, name in enumerate(["Test plate", "Reference plate 1", "Reference plate 2"]):
        x = 40 + 253 * idx
        slide.label(x=x, y=145, w=214, size=15, text=name, bold=True, centre=True)
        for r in range(3):
            for c in range(5):
                match = (r, c) == (1, 1)
                kept = (r, c) == (0, 4)
                label, colour = ("", PALE)
                if match:
                    label, colour = ("Q", BLUE) if idx == 0 else ("×", AMBER)
                if kept:
                    label, colour = ("G", TEAL) if idx else ("", PALE)
                slide.place(
                    name=f"{name} example position {r + 1}-{c + 1}",
                    kind="ellipse",
                    x=x + 11 + c * 40,
                    y=188 + r * 40,
                    w=33,
                    h=33,
                    fill=colour,
                    text=label,
                    bold=True,
                    align="ctr",
                    size=15,
                    colour=WHITE,
                )
    for i, (legend, col) in enumerate(
        [
            ("Q    Query well", BLUE),
            ("×    Same address removed", AMBER),
            ("G    Same guide, different address", TEAL),
        ]
    ):
        slide.label(x=820, y=159 + 36 * i, w=420, text=legend, size=16, bold=True, colour=col)
    slide.label(x=820, y=278, text="654 of 656 references remain.", w=420, size=16)
    slide.label(
        x=38,
        y=320,
        w=1190,
        size=15.5,
        colour=MUTED,
        text="A correct neighbour carries the same guide. "
        "Other guides against the same gene count as different.",
    )
    slide.rule(y=371)
    slide.label(
        x=38,
        y=387,
        w=1190,
        size=20,
        bold=True,
        colour=TEAL,
        text="B    Broad LINCS     /     Hold out every dose of one compound",
    )
    for j, (label, col, desc) in enumerate(
        [
            ("Drug A", BLUE, "All doses held out"),
            ("Drug B", TEAL, "Same mechanism"),
            ("Drug C", MUTED, "Other mechanism"),
        ]
    ):
        x = 41 + j * 253
        slide.label(x=x, y=441, w=210, text=label, size=16, bold=True, centre=True)
        for n in range(3):
            slide.place(
                name=f"{label}, dose {n + 1}",
                kind="rect",
                x=x + 10 + n * 65,
                y=489,
                w=59,
                h=48,
                fill=col,
                text=f"D{n + 1}",
                size=15,
                align="ctr",
                colour=WHITE,
                bold=True,
            )
        slide.label(x=x, y=553, w=210, text=desc, size=15, colour=col, centre=True)
    slide.label(
        x=820, y=444, w=408, text="72 reference treatments", size=17, colour=TEAL, bold=True
    )
    for n, text in enumerate(
        [
            "Fit the model on 24 other drugs.",
            "Rank their three doses per drug.",
            "Score each dose of A separately.",
        ]
    ):
        slide.label(x=820, y=487 + 34 * n, w=422, text=text, size=15.5)
    slide.rule(y=618)
    slide.label(
        x=38,
        y=643,
        w=1190,
        size=15.5,
        colour=MUTED,
        text="The nearest other drug must share the annotated mechanism. "
        "The examples show only part of each screen.",
    )
    return (
        "Schematic examples. Sources: Cell Health outer fits (Table S3), LINCS qualifying "
        "parent compounds and three recorded dose levels (Tables S6–S9)."
    )


def compound_data(*, source: Path) -> pd.DataFrame:
    """Select the primary paired contrasts, rejecting invalid totals and intervals.

    Args:
        source: Table S8, including both baseline comparators and all three seeds.

    Returns:
        Six rows in study and seed order, with one equal-weight contrast per row.
    """
    frame = pd.read_table(source)
    sel = frame.query(
        "scaling=='primary' and rule=='other_compound' and baseline=='Scaled features'"
    )
    pairs = pd.MultiIndex.from_product(
        [["bbbc021", "lincs"], [42, 101, 202]], names=["study", "seed"]
    )
    indexed = sel.set_index(["study", "seed"])
    if not indexed.index.is_unique or set(indexed.index) != set(pairs):
        raise ValueError("Expected two studies at three distinct primary seeds.")
    data = indexed.loc[pairs].reset_index()
    values = data[KEYS].to_numpy(dtype=float)
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or (values % 1).any()
        or data.compounds.tolist() != [38] * 3 + [25] * 3
        or not data[KEYS].sum(axis=1).eq(data.compounds).all()
    ):
        raise ValueError("Inconsistent paired compound counts.")
    interval = data[["lower95", "difference", "upper95"]].to_numpy(dtype=float)
    if (
        not np.isfinite(interval).all()
        or (np.abs(interval) > 1).any()
        or (interval[:, 0] > interval[:, 2]).any()
    ):
        raise ValueError("Invalid difference or confidence interval.")
    return data


def counts_chart(*, data: pd.DataFrame, rel: str) -> tuple[bytes, bytes]:
    """Create a native stacked bar chart and its associated editable worksheet.

    Args:
        data: Six paired comparisons in publication order.
        rel: Office relationship linking the chart to the workbook.

    Returns:
        Chart XML and embedded Excel file as byte strings.
    """
    buf = io.BytesIO()
    book = xlsxwriter.Workbook(
        buf, {"in_memory": True, "default_format_properties": {"font_name": "Arial"}}
    )
    sheet = book.add_worksheet("Data")
    sheet.set_column(0, 8, 22)
    sheet.write_row(
        0, 0, ["Screen and seed", *KEYS, "Mean change (pp)", "Lower (pp)", "Upper (pp)"]
    )
    for idx, row in enumerate(data.itertuples(), start=1):
        label = "BBBC021" if row.study == "bbbc021" else "LINCS"
        sheet.write_row(
            idx,
            0,
            [
                f"{label}    {row.seed}",
                row.improved,
                row.tied,
                row.worsened,
                100 * row.difference,
                100 * row.lower95,
                100 * row.upper95,
            ],
        )
    chart = book.add_chart({"type": "bar", "subtype": "stacked"})
    font = {"name": "Arial", "color": "#" + INK, "size": 14}
    for n, (name, colour) in enumerate(
        zip(["Improved", "Tied", "Worsened"], [TEAL, "D1DFE4", AMBER]), 1
    ):
        chart.add_series(
            {
                "name": name,
                "categories": source_range(column=0, count=6),
                "values": source_range(column=n, count=6),
                "fill": {"color": "#" + colour},
                "border": {"none": True},
                "gap": 55,
                "data_labels": {
                    "value": True,
                    "position": "center",
                    "font": {
                        **font,
                        "bold": True,
                        "size": 12,
                        "color": "#" + (INK if n == 2 else WHITE),
                    },
                },
            }
        )
    chart.set_y_axis(
        {
            "reverse": True,
            "num_font": font,
            "line": {"none": True},
            "major_tick_mark": "none",
            "label_position": "low",
        }
    )
    chart.set_x_axis(
        {
            "min": 0,
            "max": 40,
            "major_unit": 10,
            "num_font": font,
            "line": {"none": True},
            "major_tick_mark": "none",
            "label_position": "high",
            "major_gridlines": {"visible": True, "line": {"color": "#DFE7E8"}},
        }
    )
    chart.set_legend({"none": True})
    chart.set_title({"none": True})
    chart.set_chartarea({"border": {"none": True}})
    sheet.insert_chart("I1", chart)
    book.close()
    blob = buf.getvalue()
    with ZipFile(io.BytesIO(blob)) as source:
        xml = et.fromstring(source.read("xl/charts/chart1.xml"))
    # Set every label flag explicitly for consistent PowerPoint and Impress imports.
    for labels in xml.iter(f"{{{C}}}dLbls"):
        for tag in (
            "showLegendKey",
            "showVal",
            "showCatName",
            "showSerName",
            "showPercent",
            "showBubbleSize",
        ):
            present = labels.find(f"{{{C}}}" + tag)
            if present is not None:
                labels.remove(present)
            et.SubElement(labels, f"{{{C}}}" + tag, val="1" if tag == "showVal" else "0")
    ext = et.Element(f"{{{C}}}externalData", {f"{{{R}}}id": rel})
    et.SubElement(ext, f"{{{C}}}autoUpdate", val="0")
    xml.find(f"{{{C}}}printSettings").addprevious(ext)
    return et.tostring(xml, encoding="UTF-8", xml_declaration=True), blob


def comparison(*, slide: Canvas, data: pd.DataFrame) -> str:
    """Add the paired estimates and their uncertainty beside the compound counts.

    Args:
        slide: Native chart layout.
        data: Validated Table S8 subset.

    Returns:
        Provenance and interpretation for the presenter notes.
    """
    slide.label(
        x=38,
        y=18,
        w=1200,
        size=26,
        bold=True,
        text="How often did the encoder improve on scaled features?",
    )
    slide.label(
        x=38,
        y=84,
        w=1190,
        size=16,
        colour=MUTED,
        text="Each compound counts once. The bars compare mean retrieval credit across its doses.",
    )
    for i, (name, colour) in enumerate(
        [("Improved", TEAL), ("Tied", "D1DFE4"), ("Worsened", AMBER)]
    ):
        x = [48, 232, 367][i]
        slide.place(name=name + " colour", x=x, y=150, w=23, h=23, kind="rect", fill=colour)
        slide.label(x=x + 34, y=147, w=130, text=name, size=15, bold=True)
    slide.label(
        x=773, y=143, w=467, text="Mean change in credit (percentage points)", size=15, bold=True
    )
    slide.rule(y=193)
    chart = slide.tree.find(P + "graphicFrame")
    chart.find(".//" + P + "cNvPr").set("name", "Paired compound counts by training seed")
    chart.find(P + "xfrm/" + A + "off").attrib.update({"x": str(24 * 9525), "y": str(207 * 9525)})
    chart.find(P + "xfrm/" + A + "ext").attrib.update(
        {"cx": str(718 * 9525), "cy": str(412 * 9525)}
    )
    for i, row in enumerate(data.itertuples()):
        y = 218 + i * 63
        slide.label(
            x=766,
            y=y,
            w=111,
            text=f"{100 * row.difference:+.2f}".replace("-", "−"),
            size=18,
            bold=True,
            colour=INK,
            centre=True,
        )
        ci = f"{100 * row.lower95:+.2f}  to  {100 * row.upper95:+.2f}".replace("-", "−")
        slide.label(x=921, y=y + 2, w=311, text=ci, size=16, colour=MUTED, centre=True)
    slide.rule(y=624)
    slide.label(
        x=38,
        y=646,
        w=1204,
        size=15,
        colour=MUTED,
        text="Rows show training seeds 42, 101 and 202. "
        "The 95% intervals resample compounds within mechanisms.",
    )
    return (
        "Paired differences in treatment credit. "
        "CPATK Table S8, primary scaling, all other compounds."
    )


def generate(*, templates: Path, source: Path, output: Path) -> list[Path]:
    """Rebuild the three editable figures atomically using the supplied slide layouts.

    Args:
        templates: Directory containing the two PowerPoint stencil files.
        source: Tab-separated paired compound results.
        output: Destination directory for one presentation per figure.

    Returns:
        Paths of the two diagrams and the measured compound comparison.
    """
    data = compound_data(source=source)
    output.mkdir(parents=True, exist_ok=True)
    decks = []
    for i, name in enumerate(NAMES):
        dest = output / (name + ".pptx")
        with ZipFile(templates / ("Compound.pptx" if i == 2 else "Workflow.pptx")) as src:
            parts = {key: src.read(key) for key in src.namelist()}
        slide_part = "ppt/slides/slide1.xml"
        slide = Canvas(layout=parts[slide_part])
        if i == 2:
            notes = comparison(slide=slide, data=data)
            base = "ppt/slides/charts/"
            rel = et.fromstring(parts[base + "_rels/chart1.xml.rels"])[0].get("Id")
            parts[base + "chart1.xml"], parts[base + "embeddings/package.xlsx"] = counts_chart(
                data=data, rel=rel
            )
        else:
            notes = workflow(slide=slide) if i == 0 else holdouts(slide=slide)
        parts[slide_part] = et.tostring(slide.root, encoding="UTF-8", xml_declaration=True)
        key = "ppt/notesSlides/notesSlide1.xml"
        parts[key] = parts[key].replace(b"CPATK illustration source", notes.encode())
        with NamedTemporaryFile(dir=output, suffix=".pptx", delete=False) as handle:
            tmp = Path(handle.name)
        try:
            with ZipFile(tmp, "w", ZIP_DEFLATED) as archive:
                for member, contents in parts.items():
                    archive.writestr(member, contents)
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
        decks.append(dest)
        LOG.info("Wrote %s", dest)
    return decks


def main(*, argv: list[str] | None = None) -> None:
    """Generate PowerPoint figures and optionally render their print files.

    Args:
        argv: Named options, or None to parse the invoking process arguments.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=ROOT / "data" / SHEET)
    parser.add_argument("--templates-dir", type=Path, default=ROOT / "templates")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--office", default="soffice")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    if args.render and not shutil.which(args.office):
        parser.error("Provide a working LibreOffice executable with --office.")
    for deck in generate(templates=args.templates_dir, source=args.source, output=args.output_dir):
        if args.render:
            render_print(deck=deck, office=args.office)


if __name__ == "__main__":
    main()
