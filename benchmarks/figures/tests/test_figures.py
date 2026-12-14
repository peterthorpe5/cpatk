"""Check the numerical inputs, chart workbooks, printed figures and command interface."""

import io
import os
from pathlib import Path
from zipfile import ZipFile

import make_figures as m
import openpyxl
import pandas as pd
import pytest
from lxml import etree

HERE = Path(m.__file__).parent
NS = {"c": m.C}


def test_all_table_transformations_and_error_handling(tmp_path):
    """Recalculate the values used in each figure and reject incomplete evidence.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    for number, count in [(1, 1), (2, 1), (3, 2), (4, 3)]:
        panels = m.figure_data(data=HERE / "data", figure=number)
        assert len(panels) == count
    raw = m.figure_data(data=HERE / "data", figure=1)[0][1].set_index("Design")
    assert raw.loc["Dose series", "Mean"] == pytest.approx(0.9775)
    assert raw.loc["Dose series", "Lower distance"] == pytest.approx(0.0275)
    assert "Plate-confounded" not in raw.index
    latent = m.figure_data(data=HERE / "data", figure=2)[0][1].set_index("Scenario")
    assert latent.loc["Clean biology", "CPATK encoder"] == pytest.approx(442 / 480)
    public = m.figure_data(data=HERE / "data", figure=3)[1][1].set_index("Cell line")
    assert public.loc["ES2", "CPATK encoder"] == pytest.approx(143 / 984)
    assert m.source_range(column=2, count=5) == "=Data!$C$2:$C$6"
    with pytest.raises(ValueError):
        m.figure_data(data=HERE / "data", figure=9)
    table = pd.read_table(HERE / "data/by_line.tsv").iloc[:-1]
    table.to_csv(tmp_path / "by_line.tsv", sep="\t", index=False)
    with pytest.raises(ValueError):
        m.figure_data(data=tmp_path, figure=3)


@pytest.mark.parametrize("number,expected", [(1, 1), (2, 1), (3, 2), (4, 3)])
def test_generated_native_charts_and_workbooks(tmp_path, number, expected):
    """Verify genuine chart parts, series, data caches and editable workbooks.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        number: Figure number selected for this test.
        expected: Expected result for this parameterised case.

    Returns:
        None. Assertions check the expected behaviour.
    """
    deck = m.make_deck(
        data=HERE / "data", templates=HERE / "templates", output=tmp_path, figure=number
    )
    with ZipFile(deck) as package:
        assert package.testzip() is None
        charts = [
            name for name in package.namelist() if "/charts/chart" in name and name.endswith(".xml")
        ]
        books = sorted(name for name in package.namelist() if name.endswith(".xlsx"))
        assert len(charts) == len(books) == expected
        for chart, book in zip(sorted(charts), books):
            doc = etree.fromstring(package.read(chart))
            assert doc.find("c:externalData", NS) is not None and doc.findall(".//c:ser", NS)
            assert doc.findall(".//c:numCache/c:pt", NS)
            with io.BytesIO(package.read(book)) as file:
                wb = openpyxl.load_workbook(file, read_only=True)
                assert wb["Data"]["A2"].value is not None
                if number == 4:
                    assert wb["Data"].max_row == 1153
                    assert len(doc.findall(".//c:scatterChart/c:ser", NS)) == 2
                if number == 1:
                    assert doc.find(".//c:errBars", NS) is not None
                wb.close()


def test_cli_and_print(tmp_path):
    """Check the named CLI and optionally render a printable copy of the real slide.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    args = ["--figure", "3", "--output-dir", str(tmp_path)]
    office = os.environ.get("FIGURE_TEST_OFFICE")
    if office:
        args += ["--office", office]
    m.main(argv=args)
    stem = tmp_path / "Figure_3_public_retrieval"
    assert stem.with_suffix(".pptx").is_file()
    if office:
        for suffix in [".pdf", ".svg", ".png"]:
            assert stem.with_suffix(suffix).stat().st_size > 2000
