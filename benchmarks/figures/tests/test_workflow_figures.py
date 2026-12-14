"""Validate both workflow schemes and all six paired compound contrasts."""

import io
from zipfile import ZipFile

import openpyxl
import pandas as pd
import pytest
import workflow_figures as wf
from lxml import etree as et


def test_editable_objects_and_chart(tmp_path):
    """Reconcile the native Office chart and workbook with the deposited table.

    Args:
        tmp_path: Empty destination provided by pytest.

    Returns:
        None. Check all saved slides, axes, category data and study identifiers.
    """
    wf.main(argv=["--output-dir", str(tmp_path)])
    for name in wf.NAMES:
        with ZipFile(tmp_path / (name + ".pptx")) as package:
            assert package.testzip() is None
            root = et.fromstring(package.read("ppt/slides/slide1.xml"))
            assert len(root.findall(".//" + wf.P + "sp")) >= 15
            assert not root.findall(".//" + wf.P + "pic")
            words = " ".join(root.itertext())
            if name.startswith("Scheme_1"):
                assert "P1 · B03" in words and "(4 + 8) / 2" in words
            elif name.startswith("Scheme_2"):
                assert "654 of 656" in words and "72 reference treatments" in words
            else:
                assert "+6.02" in words and "−0.56" in words
                base = "ppt/slides/charts/"
                chart = et.fromstring(package.read(base + "chart1.xml"))
                ns = {"c": wf.C}
                columns = chart.xpath("//c:ser/c:val/c:numRef/c:numCache", namespaces=ns)
                values = [
                    list(map(int, col.xpath("c:pt/c:v/text()", namespaces=ns))) for col in columns
                ]
                assert values == [[9, 9, 5, 5, 3, 7], [25, 24, 29, 19, 21, 16], [4, 5, 4, 1, 1, 2]]
                assert chart.xpath("//c:showCatName/@val", namespaces=ns) == ["0"] * 3
                book = openpyxl.load_workbook(
                    io.BytesIO(package.read(base + "embeddings/package.xlsx"))
                )
                rows = list(book["Data"].values)[1:]
                assert [r[1:4] for r in rows] == list(zip(*values))
                assert rows[-1][4] == pytest.approx(100 * 5 / 75)
                book.close()


@pytest.mark.parametrize("error", ["duplicate", "count", "interval"])
def test_reject_ambiguous_results(tmp_path, error):
    """Prevent invalid evidence from being labelled as a measured figure.

    Args:
        tmp_path: Temporary directory for the changed table.
        error: Deliberate duplicate, inconsistent count or invalid interval.

    Returns:
        None. Invalid evidence raises a value error.
    """
    table = pd.read_table(wf.ROOT / "data" / wf.SHEET)
    if error == "duplicate":
        table = pd.concat([table, table])
    elif error == "count":
        table["worsened"] = -1
    else:
        table["upper95"] = -3.0
    path = tmp_path / "bad.tsv"
    table.to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError):
        wf.compound_data(source=path)


def test_invalid_geometry_and_renderer(tmp_path):
    """Reject clipped shapes and unavailable optional rendering software.

    Args:
        tmp_path: Scratch output location.

    Returns:
        None. No invalid presentation should be created.
    """
    with ZipFile(wf.ROOT / "templates" / "Workflow.pptx") as layout:
        drawing = wf.Canvas(layout=layout.read("ppt/slides/slide1.xml"))
    with pytest.raises(ValueError, match="boundary"):
        drawing.place(name="off page", x=1278, y=10, w=5, h=10)
    with pytest.raises(SystemExit):
        wf.main(argv=["--output-dir", str(tmp_path), "--render", "--office", "absent-cpatk-test"])
    assert not list(tmp_path.glob("*.pptx"))
