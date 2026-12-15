"""Check the independent replay and the interface to the Dundee supplement."""

from __future__ import annotations

import gzip
from unittest.mock import Mock
from zipfile import ZipFile

import pandas as pd
import pytest

from benchmarks.tool_comparison import compare, verify

from .test_comparison import plates


def test_sd_and_study_replay(tmp_path):
    """Confirm both checks detect a changed nearest well.

    Args:
        tmp_path: Scratch space for a minimal mock supplementary archive.

    Returns:
        None. Assertions check both decision counts and the errors for altered records.
    """
    raw = plates()
    q, _ = compare.compare(wells=raw, features=["value", "second"])
    q = q[q.status.eq("scored")].reset_index(drop=True)
    assert verify.verify_standard(wells=raw, features=["value", "second"], queries=q) == len(q)
    historical = q.assign(
        method="Scaled features", n_matching=q.positives, candidate_set=q.rule
    ).drop(columns="rule")
    historical[["nearest_plate", "nearest_well"]] = q.cpatk_nearest.str.split("/", expand=True)
    archive = tmp_path / "supplement.zip"
    with ZipFile(archive, "w") as z:
        z.writestr(
            verify.REFERENCE, gzip.compress(historical.to_csv(sep="\t", index=False).encode())
        )
    assert verify.verify_study(queries=q, archive=archive) == len(q)
    q.loc[0, ["standardize_nearest", "cpatk_nearest"]] = "wrong"
    with pytest.raises(ValueError, match="SD replay"):
        verify.verify_standard(wells=raw, features=["value", "second"], queries=q)
    with pytest.raises(ValueError, match="original Dundee"):
        verify.verify_study(queries=q, archive=archive)
    with pytest.raises(ValueError, match="two unique"):
        verify.verify_standard(wells=raw, features=["value", "second"], queries=q.iloc[1:])


def test_verify_command(tmp_path, monkeypatch):
    """Check the optional study archive and reject incomplete query tables.

    Args:
        tmp_path: Temporary directory for the input fixture.
        monkeypatch: Temporary replacement of large-data operations.

    Returns:
        None. Assertions verify which checks run when an archive is supplied.
    """
    args = [
        "--data-dir",
        str(tmp_path),
        "--output-dir",
        str(tmp_path),
        "--study-archive",
        str(tmp_path / "study.zip"),
    ]
    path = tmp_path / "queries.tsv.gz"
    pd.DataFrame({"status": ["scored"]}).to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="Incomplete"):
        verify.main(argv=args)
    pd.DataFrame({"status": ["scored"] * 5904}).to_csv(path, sep="\t", index=False)
    monkeypatch.setattr(verify, "load_plates", Mock(return_value=([], [])))
    for name in ["verify_standard", "verify_study"]:
        monkeypatch.setattr(verify, name, Mock(return_value=5904))
    verify.main(argv=args)
    verify.verify_standard.assert_called_once()
    verify.verify_study.assert_called_once()
