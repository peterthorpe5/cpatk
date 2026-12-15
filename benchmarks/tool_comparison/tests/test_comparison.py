"""Exercise the genuine external APIs and CPATK on small, auditable plate layouts."""

from __future__ import annotations

import hashlib
import json
import tarfile
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from benchmarks.tool_comparison import compare as methods
from benchmarks.tool_comparison import report, run


def plates() -> pd.DataFrame:
    """Create three plates with two replicates per guide and one excluded control.

    Returns:
        Complete labelled wells, a technical measurement and a constant feature.
    """
    rows = []
    for i in range(3):
        for j, label in enumerate(["g1", "g1", "g2", "g2", "EMPTY"]):
            rows.append(
                dict(
                    cell_line="A",
                    plate=f"P{i}",
                    well=f"A{j}",
                    guide=label,
                    value=10 * j + i**2 / 5 + i * j / 113,
                    second=2 * i + j**2 / 7 + i * i / 9,
                    constant=1.0,
                )
            )
    return pd.DataFrame(rows)


def test_reference_only_scaling():
    """Check that changing a held-out value leaves the reference scales unchanged.

    Returns:
        None. Assertions compare all three transformations with hand calculations.
    """
    data = pd.DataFrame({"Cells_A": [999.0, 1.0, 3.0, 5.0, 11.0]})
    for arm in methods.ARMS:
        result = methods.scale_profiles(data=data, n_query=1, arm=arm)
        expected = (data.to_numpy() - 4) / 4
        if arm == "standardize":
            expected = (data.to_numpy() - 5) / np.sqrt(14)
        np.testing.assert_allclose(result, expected)
        changed = data.copy()
        changed.loc[0, "Cells_A"] = -200
        repeated = methods.scale_profiles(data=changed, n_query=1, arm=arm)
        np.testing.assert_array_equal(result[1:], repeated[1:])
    with pytest.raises(ValueError, match="IQR"):
        methods.scale_profiles(data=data * 0, n_query=1, arm="cpatk")
    with pytest.raises(ValueError, match="Check the arm"):
        methods.scale_profiles(data=data, n_query=1, arm="wrong")


def test_masks_and_disjoint_plates():
    """Check both well position rules and reject overlap between test and reference plates.

    Returns:
        None. Assertions check the eligible pairs and rejection of a leaking split.
    """
    m = plates().query("guide!='EMPTY'")
    masks = methods.pair_masks(meta=m, n_query=4)
    assert masks[methods.RULES[0]].sum() == 32
    assert masks[methods.RULES[1]][0].tolist() == [False, True, True, True] * 2
    with pytest.raises(ValueError, match="disjoint"):
        methods.pair_masks(meta=m, n_query=3)


def test_wrong_pair_mask(monkeypatch):
    """Reject a missing external pair even when the number of pairs is correct.

    Args:
        monkeypatch: Temporary replacement for the external pair generator.

    Returns:
        None. The test expects an error for duplicate or missing pairs.
    """
    m = plates().iloc[[0, 5, 6]]
    monkeypatch.setattr(
        methods.matching, "find_pairs", Mock(return_value=np.array([[0, 1], [0, 1]]))
    )
    with pytest.raises(ValueError, match="disagree"):
        methods.pair_masks(meta=m, n_query=1)
    monkeypatch.setattr(methods.matching, "find_pairs", Mock(return_value=np.array([[0, 1]])))
    with pytest.raises(ValueError, match="unexpected"):
        methods.pair_masks(meta=m, n_query=1)


def test_tie_ap_and_direction():
    """Check how ties and the rank of a second correct match affect retrieval scores.

    Returns:
        None. Assertions check credit, average precision and chance under both methods.
    """
    features = np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 2.0]])
    meta = plates().iloc[[0, 5, 7, 6]].reset_index(drop=True)
    for external in (False, True):
        scores = methods.measure(values=features, n_query=1, external=external)
        allowed = np.ones_like(scores, dtype=bool)
        row = methods.rank(meta=meta, scores=scores, allowed=allowed, external=external).iloc[0]
        assert row.min_ties == 2 and row.credit == 0.5 and row.nearest == "P1/A0"
        assert row.ap == pytest.approx((1 + 2 / 3) / 2)
        assert row.chance == pytest.approx(2 / 3)
        with pytest.raises(ValueError, match="positive"):
            methods.rank(
                meta=meta,
                scores=scores,
                allowed=np.array([[False, True, False]]),
                external=external,
            )
        with pytest.raises(ValueError, match="finite"):
            methods.rank(meta=meta, scores=scores, allowed=~allowed, external=external)


def test_native_and_fold():
    """Check control exclusion, variable features and matches across plates.

    Returns:
        None. Assertions verify the reference plates, retained features and nearest wells.
    """
    wells = plates()
    features = ["value", "second", "constant"]
    scores = methods.native_scores(wells=wells, features=features)
    assert scores.status.value_counts().to_dict() == {"scored": 24, "excluded": 6}
    result, fold = methods.score_fold(
        wells=wells.query("guide!='EMPTY'"), features=features, plate="P0"
    )
    assert fold["reference_plates"] == "P1|P2" and fold["features"] == 2
    assert fold["max_abs_scale_delta"] < 1e-10
    assert result.candidates.tolist() == [8] * 4 + [6] * 4
    assert result.positives.tolist() == [4] * 4 + [2] * 4
    assert result.cpatk_nearest.equals(result.robustize_nearest)


def test_comparison_and_report():
    """Check both software implementations, the summary table and the HTML report.

    Returns:
        None. Assertions verify agreement, excluded wells and the displayed diagnostics.
    """
    q, f = methods.compare(wells=plates(), features=["value", "second", "constant"])
    scored = q[q.status == "scored"]
    assert scored.same_credit.all() and scored.same_nearest.all()
    assert scored.ap_delta_abs.max() < 1e-12
    assert q.loc[q.status == "excluded", "top1_credit"].isna().all()
    totals = report.summarise(queries=q)
    assert len(totals) == 10 and totals.query("level=='overall'").n.tolist() == [12, 12]
    checks = run.diagnostics(queries=q, folds=f)
    assert not checks.passed.all()
    page = report.render(summary=totals, checks=checks, versions={"Demo": "<tag>"})
    assert "Discrepancy found" in page and "&lt;tag&gt;" in page
    assert 'id="different"' in page and "Inspect all nine plates" in page
    assert "CPATK" in report.panel(summary=totals, rule=methods.RULES[1])
    with pytest.raises(ValueError, match="Missing scored"):
        report.summarise(queries=q[q.rule == methods.RULES[0]])


def test_screen_integrity():
    """Reject duplicate identities and non-finite measurements.

    Returns:
        None. Each malformed input must raise a validation error.
    """
    with pytest.raises(ValueError, match="complete"):
        methods.compare(wells=pd.concat([plates(), plates()]), features=["value"])
    with pytest.raises(ValueError, match="complete"):
        methods.compare(wells=plates().assign(value=np.nan), features=["value"])


def test_software_and_provenance(monkeypatch):
    """Confirm version checks, code digests and the pinned input manifest.

    Args:
        monkeypatch: Test-specific dependency version override.

    Returns:
        None. Assertions check recorded sources and rejection of a version mismatch.
    """
    versions = run.software()
    assert versions["pycytominer"] == "1.2.2" and versions["copairs"] == "0.5.1"
    meta = run.provenance(versions=versions, seconds=1.2)
    assert len(meta["sources"]) == 9 and meta["wall_seconds"] == 1.2
    assert "cpatk/plate_retrieval.py" in meta["code_sha256"]
    monkeypatch.setattr(run, "version", Mock(return_value="0.0"))
    with pytest.raises(RuntimeError, match="Install"):
        run.software()


def test_archive(tmp_path):
    """Verify byte identity and prevention of accidental overwrites.

    Args:
        tmp_path: Isolated output parent.

    Returns:
        None. Assertions check archived bytes, file hashes and overwrite protection.
    """
    out = tmp_path / "archive"
    out.mkdir()
    (out / "example.tsv").write_bytes(b"a\tb\n1\t2\n")
    path = run.bundle(folder=out)
    with tarfile.open(path) as tar:
        data = tar.extractfile("archive/example.tsv").read()
        assert (
            hashlib.sha256(data).hexdigest()
            in tar.extractfile("archive/sha256.tsv").read().decode()
        )
    with pytest.raises(FileExistsError):
        run.bundle(folder=out)
    with pytest.raises(FileExistsError):
        run.run(data_dir=tmp_path, output_dir=out, offline=True)


def test_cli_diagnostics(tmp_path, monkeypatch):
    """Test the command, staged output and failure receipt using a small comparison.

    Args:
        tmp_path: An empty workspace for command outputs.
        monkeypatch: Stub only external input and full-panel calculations.

    Returns:
        None. Assertions inspect success and failure archives in the temporary directory.
    """
    q, f = methods.compare(wells=plates(), features=["value", "second"])
    fetch = Mock()
    monkeypatch.setattr(run, "fetch", fetch)
    monkeypatch.setattr(run, "load_plates", Mock(return_value=(range(3456), range(1705))))
    monkeypatch.setattr(run, "compare", Mock(return_value=(q, f)))
    out = tmp_path / "review"
    with pytest.raises(ValueError, match="Discrepancy"):
        run.main(argv=["--offline", "--data-dir", str(tmp_path), "--output-dir", str(out)])
    assert fetch.call_args.kwargs["offline"]
    assert not json.loads((out / "provenance.json").read_text())["passed"]
    assert (tmp_path / "review.tar.gz").exists()
    assert len(pd.read_table(out / "queries.tsv.gz")) == 30
    monkeypatch.setattr(run, "diagnostics", Mock(return_value=pd.DataFrame({"passed": [True]})))
    archive = run.run(data_dir=tmp_path, output_dir=tmp_path / "second", offline=True)
    assert (
        archive.is_file()
        and "Agreement verified" in (tmp_path / "second" / "index.html").read_text()
    )
    monkeypatch.setattr(run, "load_plates", Mock(return_value=(range(1), range(1))))
    with pytest.raises(ValueError, match="well or feature"):
        run.run(data_dir=tmp_path, output_dir=tmp_path / "invalid", offline=True)


def test_rounding_can_create_a_tie():
    """Distinguish a unique nearest well from a tie introduced by rounding.

    Returns:
        None. Assertions compare tie counts and the resulting first-place credit.
    """
    meta = plates().iloc[[0, 5, 7]].reset_index(drop=True)
    allowed = np.array([[True, True]])
    direct = methods.rank(
        meta=meta, scores=np.array([[1.0, np.nextafter(1.0, 2.0)]]), allowed=allowed, external=False
    ).iloc[0]
    rounded = methods.rank(
        meta=meta, scores=np.array([[-0.5, -0.5]]), allowed=allowed, external=True
    ).iloc[0]
    assert direct.min_ties == 1 and direct.credit == 1.0
    assert rounded.min_ties == 2 and rounded.credit == 0.5


def test_mismatch_does_not_pass():
    """Detect a CPATK score that disagrees with the independent calculation.

    Returns:
        None. The altered score must trigger a comparison error.
    """
    import unittest.mock as mock

    frame = plates()
    n = methods.native_scores(wells=frame, features=["value", "second"])
    idx = n.status.eq("scored").idxmax()
    n.loc[idx, "top1_credit"] = 0.137
    with mock.patch.object(methods, "native_scores", return_value=n):
        with pytest.raises(ValueError, match="disagreed"):
            methods.compare(wells=frame, features=["value", "second"])
