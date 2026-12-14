"""Test public rank verification and guide-cluster resampling on fixed data."""

import os
from pathlib import Path

import audit_public as audit
import numpy as np
import pandas as pd
import pytest

HERE = Path(audit.__file__).parent


def test_interval_preserves_guide_pairs():
    """A fixed difference has a degenerate interval, regardless of replicate imbalance.

    Returns:
        None. Assertions check the expected behaviour.
    """
    tab = pd.DataFrame(
        {"guide": ["G1", "G1", "G2"], audit.ENCODER: [1, 1, 1], audit.SCALED: [0, 0, 0]}
    )
    result = audit.paired_interval(wells=tab, draws=250)
    assert (result["estimate_pp"], result["lower_pp"], result["upper_pp"]) == (100, 100, 100)
    with pytest.raises(ValueError):
        audit.paired_interval(wells=tab.iloc[:0])


def test_distances_use_eligible_addresses_and_check_neighbour_identity():
    """The closest reference sits at a repeated address and must be excluded.

    Returns:
        None. Assertions check the expected behaviour.
    """
    query = pd.DataFrame([["L", "Q", "A01", "X", "T"]], columns=audit.META)
    reference = pd.DataFrame(
        [["L", "R", "A01", "Y", "U"], ["L", "R", "B01", "X", "T"]], columns=audit.META
    )
    records = query.assign(
        status="scored",
        n_candidates=1,
        n_matching=1,
        min_ties=1,
        expected=1.0,
        top1_credit=1.0,
        nearest_plate="R",
        nearest_well="B01",
        nearest_guide="X",
    )
    distances = np.array([[0.1, 1.0]])
    kwargs = {"query": query, "reference": reference, "distances": distances, "rule": audit.STRICT}
    audit.verify_ranks(**kwargs, records=records)
    with pytest.raises(AssertionError):
        audit.verify_ranks(**kwargs, records=records.assign(nearest_well="A01"))


def test_compare_checked_query_tables(tmp_path):
    """Reproduce strict totals, bootstrap bounds and CPU/GPU concordance.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    gpu, cpu = (
        pd.read_table(HERE / "audit" / f"queries_{name}.tsv.gz") for name in ("dundee", "cpu")
    )
    audit.compare(gpu=gpu, cpu=cpu, output=tmp_path)
    expected = pd.read_table(tmp_path / "retrieval.tsv")
    cell = expected.query(
        "environment=='Dundee_A40' and cell_line=='All' and candidate_set==@audit.STRICT"
    )
    assert cell.set_index("method").matches.to_dict() == {
        audit.SCALED: 264,
        audit.PCA: 230,
        audit.ENCODER: 285,
    }
    interval = pd.read_table(tmp_path / "paired_guide_bootstrap.tsv").iloc[0]
    assert interval.lower_pp == pytest.approx(-19 / 2952 * 100)
    assert interval.upper_pp == pytest.approx(61 / 2952 * 100)
    concord = pd.read_table(tmp_path / "environment_agreement.tsv")
    row = concord.loc[
        concord.method.eq(audit.ENCODER) & concord.candidate_set.eq(audit.STRICT)
    ].iloc[0]
    assert (row.same_neighbour, row.same_credit) == (975, 2734)
    layout = pd.read_table(tmp_path / "address_audit.tsv")
    row = layout.loc[layout.environment.eq("Dundee_A40") & layout.method.eq(audit.SCALED)].iloc[0]
    assert (
        row.queries_with_two_excluded_matching_guides,
        row.correct_at_query_address,
        row.still_correct_after_exclusion,
    ) == (2952, 297, 59)
    strata = pd.read_table(tmp_path / "replication_groups.tsv")
    row = strata.loc[
        strata.environment.eq("Dundee_A40") & strata.wells_per_guide_per_line.eq(6)
    ].iloc[0]
    assert (row.guides, row.queries, row.encoder, row.scaled) == (100, 1800, 121, 105)
    with pytest.raises(ValueError):
        audit.compare(gpu=gpu.iloc[1:], cpu=cpu, output=tmp_path)


def test_originals_rejects_another_manifest(tmp_path):
    """A changed list of files is detected before interpreting any result.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    (tmp_path / "inputs.tsv").write_text("altered\n")
    with pytest.raises(ValueError, match="manifest"):
        audit.originals(models=tmp_path, profiles=tmp_path)


def test_end_to_end_nine_original_plates(tmp_path):
    """Recompute the entire audit from the archived runs and pinned inputs.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    names = ("CPATK_AUDIT_DUNDEE", "CPATK_AUDIT_CPU", "CPATK_AUDIT_PROFILES")
    if not all(os.environ.get(name) for name in names):
        pytest.skip("Set the three CPATK_AUDIT paths to run the data-backed audit")
    gpu, cpu, plates = (os.environ[name] for name in names)
    audit.main(
        argv=[
            "--dundee-dir",
            gpu,
            "--cpu-dir",
            cpu,
            "--original-profiles",
            plates,
            "--output-dir",
            str(tmp_path),
        ]
    )
    by_fold = pd.read_table(tmp_path / "verified_records.tsv")
    assert len(by_fold) == 54
    assert by_fold.status_records.sum() == 20736
    assert (by_fold.scored == 328).all()
