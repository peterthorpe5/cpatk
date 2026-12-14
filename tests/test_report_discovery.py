"""Behavioural tests for report discovery and assay identifier persistence."""

from pathlib import Path

from cpatk.cli.report import discover_summary_tables
from cpatk.io import read_table


def test_discover_summary_tables(tmp_path: Path) -> None:
    """Find only recognised, bounded summary tables and keep nested stage labels distinct.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    for name in ("a/run_status.tsv", "b/run_status.tsv", "ignore.tsv", "public_retrieval.tsv"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("item\tvalue\nrows\t2\n", encoding="utf-8")
    assert list(discover_summary_tables(root=tmp_path)) == [
        "public retrieval",
        "a/run status",
        "b/run status",
    ]
    assert len(discover_summary_tables(root=tmp_path, limit=1)) == 1


def test_padded_identifiers_survive_loading(tmp_path: Path) -> None:
    """Keep prefixes of numeric plate, well and treatment identifiers in a raw input.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    path = tmp_path / "plate_map.tsv"
    path.write_text("Metadata_Plate\tMetadata_Well\tcpd_id\tdose\n0003\t01\t00047\t1.5\n")
    frame = read_table(path=path)
    assert frame.iloc[0].tolist() == ["0003", "01", "00047", 1.5]
