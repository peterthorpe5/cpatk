"""Regression tests for the external Cell Health comparisons."""

import hashlib
import itertools
import json
from pathlib import Path
from unittest.mock import patch

import compare_kalinin as kalinin
import compare_way as way
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def profiles():
    """Give each of three plates two distinct addresses for each of two guides and one control.

    Returns:
        Example well profiles and perturbation annotations.
    """
    records = []
    for i, plate in enumerate(("P1", "P2", "P3")):
        for j, (guide, target, well) in enumerate(
            [
                ("G1", "A", "A01"),
                ("G1", "A", "A02"),
                ("G2", "A", "A03"),
                ("G2", "A", "A04"),
                ("CUT", "Luc", "B01"),
                ("X", "X", f"B{i + 2:02d}"),
            ]
        ):
            records.append(
                {
                    way.LINE: "A549",
                    way.TARGET: target,
                    way.GUIDE: guide,
                    kalinin.PLATE: plate,
                    kalinin.WELL: well,
                    "Cells_A": 1.4 + j,
                    "Cells_B": j % 2 + 0.1 * i,
                    "Nuclei_C": 3.3 - j,
                }
            )
    return pd.DataFrame(records)


def test_way_matrix_triangle_and_pearson(profiles):
    """Recover closed-form positive counts and retain cross-line negatives.

    Args:
        profiles: Cell Health profiles with known plate and guide identities.

    Returns:
        None. Assertions check the expected behaviour.
    """
    frame = profiles.iloc[[0, 1, 2, 6]].copy()
    frame.index = [10, 7, 40, 1]
    frame.iloc[-1, frame.columns.get_loc(way.LINE)] = "ES2"
    by_target, counts = way.correlation_audit(profiles=frame)
    assert int((counts.same_guide + counts.other_guide).sum()) == 6
    first = counts.loc[counts.cell_line.eq("A549")].iloc[0]
    assert (first.same_guide, first.same_target_other_guide) == (1, 2)
    later = counts.loc[counts.cell_line.eq("ES2")].iloc[0]
    assert (later.same_guide, later.other_guide, later.other_target) == (0, 3, 3)
    values = frame[["Cells_A", "Cells_B", "Nuclei_C"]].to_numpy()
    corr = np.corrcoef(values)
    actual = by_target.set_index(["cell_line", "endpoint"])
    assert actual.loc[("A549", way.ENDPOINTS[0]), "positive_median"] == pytest.approx(corr[1, 0])
    expected = np.median(corr[2, :2])
    assert actual.loc[("A549", way.ENDPOINTS[1]), "positive_median"] == pytest.approx(expected)


def test_way_rejects_duplicate_and_constant_profiles(profiles):
    """Reject repeated wells and rows for which Pearson correlation is undefined.

    Args:
        profiles: Cell Health profiles with known plate and guide identities.

    Returns:
        None. Assertions check the expected behaviour.
    """
    with pytest.raises(ValueError, match="duplicate"):
        way.correlation_audit(profiles=pd.concat([profiles, profiles]))
    profiles.loc[0, ["Cells_A", "Cells_B", "Nuclei_C"]] = 1
    with pytest.raises(ValueError, match="varying"):
        way.correlation_audit(profiles=profiles)


def test_way_reference_and_empty_notebook(tmp_path):
    """Read the saved display and require exactly two endpoints per published line.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    cells = [{} for _ in range(15)]
    for cell in [12, 13, 14]:
        cells[cell] = {
            "outputs": [
                {
                    "data": {
                        "text/plain": [
                            f"{i} {line} 0.2 0.4\n" for i, line in enumerate(kalinin.CELLS)
                        ]
                    }
                }
            ]
        }
    path = tmp_path / "notebook.ipynb"
    path.write_text(json.dumps({"cells": cells}), encoding="utf-8")
    out = way.read_notebook_reference(path=path)
    assert len(out) == 6 and set(out.published_null) == {0.2}
    assert out.loc[out.endpoint.eq(way.ENDPOINTS[0]), "published_fraction"].eq(0.4).all()
    cells[14]["outputs"][0]["data"]["text/plain"] = []
    path.write_text(json.dumps({"cells": cells}), encoding="utf-8")
    with pytest.raises(ValueError, match="six"):
        way.read_notebook_reference(path=path)


def test_way_quantile_and_strict_threshold():
    """Count positive medians strictly above the cut-off and exclude unavailable positives.

    Returns:
        None. Assertions check the expected behaviour.
    """
    frame = pd.DataFrame(
        {
            "cell_line": ["A"] * 3,
            "endpoint": ["E"] * 3,
            "positive_median": [1.0, 0.5, np.nan],
            "negative_median": [0.5] * 3,
        }
    )
    ref = pd.DataFrame(
        [dict(cell_line="A", endpoint="E", published_null=0.5, published_fraction=0.5)]
    )
    out = way.summarise(per_target=frame, reference=ref).iloc[0]
    assert (out.strong_groups, out.tested_groups, out.matches_reference_precision) == (1, 2, True)
    with pytest.raises(ValueError, match="differ"):
        way.summarise(per_target=frame, reference=ref.assign(endpoint="Q"))
    with pytest.raises(ValueError, match="assessable"):
        way.summarise(per_target=frame.assign(positive_median=np.nan), reference=ref)


def test_way_cli_and_pinned_checks(profiles, tmp_path):
    """Exercise CLI output and detect modification of a pinned source.

    Args:
        profiles: Cell Health profiles with known plate and guide identities.
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    paths = {key: tmp_path / key for key in ("profiles", "published_notebook")}
    # Every target in this toy matrix belongs to the same cell line.
    profiles.to_csv(paths["profiles"], sep="\t", index=False)
    paths["published_notebook"].write_text("test fixture", encoding="utf-8")
    by_target, _ = way.correlation_audit(profiles=profiles)
    ref = pd.DataFrame(
        [
            {
                "cell_line": line,
                "endpoint": endpoint,
                "published_null": rows.negative_median.quantile(0.95),
                "published_fraction": (
                    rows.positive_median.dropna() > rows.negative_median.quantile(0.95)
                ).mean(),
            }
            for (line, endpoint), rows in by_target.groupby(["cell_line", "endpoint"])
        ]
    )
    manifest = pd.DataFrame(
        [
            {"role": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for name, path in paths.items()
        ]
    )
    real_read = pd.read_table
    with (
        patch.object(way, "read_notebook_reference", return_value=ref),
        patch.object(
            way.pd,
            "read_table",
            side_effect=lambda path: (
                manifest if Path(path).name == "way_inputs.tsv" else real_read(path)
            ),
        ),
    ):
        args = [
            "--profiles",
            str(paths["profiles"]),
            "--published-notebook",
            str(paths["published_notebook"]),
            "--output-dir",
            str(tmp_path),
        ]
        way.main(argv=args)
        assert len(real_read(tmp_path / "way_reproduction.tsv")) == 2
        paths["profiles"].write_text("modified", encoding="utf-8")
        with pytest.raises(ValueError, match="identity mismatch"):
            way.main(argv=args)


def test_guide_and_control_eligibility(profiles):
    """Keep exactly six-well guides and cutting controls while excluding ineligible labels.

    Args:
        profiles: Cell Health profiles with known plate and guide identities.

    Returns:
        None. Assertions check the expected behaviour.
    """
    selected = kalinin.eligible_profiles(profiles=profiles, cell_line="A549")
    assert selected[kalinin.GUIDE].value_counts().to_dict() == {"G1": 6, "G2": 6, "CUT": 3}
    assert selected.loc[selected[kalinin.GUIDE].eq("CUT"), kalinin.CONTROL].nunique() == 3
    assert selected.loc[selected[kalinin.GUIDE].eq("G1"), kalinin.CONTROL].eq(-1).all()
    with pytest.raises(ValueError, match="usable"):
        kalinin.eligible_profiles(profiles=profiles, cell_line="Absent")
    with pytest.raises(ValueError, match="Duplicate"):
        kalinin.eligible_profiles(profiles=pd.concat([profiles, profiles]), cell_line="A549")


def test_positive_rank_and_exact_ties(profiles):
    """Credit the single eligible same-address or different-address positive for each rule.

    Args:
        profiles: Cell Health profiles with known plate and guide identities.

    Returns:
        None. Assertions check the expected behaviour.
    """
    selected = kalinin.eligible_profiles(profiles=profiles, cell_line="A549")
    pair = selected.loc[selected[kalinin.PLATE].isin(["P1", "P2"])].reset_index(drop=True)
    distances = np.full((len(pair), len(pair)), 0.8)
    # Row zero's second-plate replicate has distance 0.4 (different address) or 0.7 (same).
    distances[0, 6], distances[0, 5] = 0.4, 0.7
    distances[0, 4], distances[0, 9] = 0.2, 0.4
    first = kalinin.score_ranks(metadata=pair, distances=distances, rule=list(kalinin.RULES)[0])
    assert tuple(first.loc[0, ["n_total_pairs", "rank", "average_precision", "tied_controls"]]) == (
        3,
        2,
        0.5,
        1,
    )
    second = kalinin.score_ranks(metadata=pair, distances=distances, rule=list(kalinin.RULES)[1])
    assert second.loc[0, "rank"] == 3
    with pytest.raises(ValueError, match="positive replicate"):
        kalinin.score_ranks(
            metadata=pair.drop(index=6).reset_index(drop=True),
            distances=np.delete(np.delete(distances, 6, axis=0), 6, axis=1),
            rule=list(kalinin.RULES)[0],
        )


def test_pair_against_real_copairs(profiles, tmp_path):
    """Cross-check ranks and candidate counts using the real package with a small seeded null.

    Args:
        profiles: Cell Health profiles with known plate and guide identities.
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    selected = kalinin.eligible_profiles(profiles=profiles, cell_line="A549")
    data = selected.loc[selected[kalinin.PLATE].isin(["P1", "P2"])]
    wells, guides = kalinin.score_pair(data=data, cache_dir=tmp_path, workers=1, null_size=100)
    assert len(wells) == 24 and len(guides) == 6
    np.testing.assert_allclose(wells.average_precision, wells.copairs_ap, atol=1e-12, rtol=0)
    assert guides.p_value.between(0, 1).all()


def test_three_plate_significance():
    """Combine raw pair probabilities, count a guide once and detect a duplicated plate pair.

    Returns:
        None. Assertions check the expected behaviour.
    """
    rows = [
        dict(
            normalisation="S",
            cell_line="A",
            rule="R",
            Metadata_pert_name=guide,
            plate_pair=pair,
            mean_average_precision=0.25,
            p_value=p,
        )
        for guide, p in [("X", 0.01), ("Y", 0.8)]
        for pair in ("ab", "ac", "bc")
    ]
    ref = pd.DataFrame([dict(normalisation="S", cell_line="A", rule="R", published_percent=50)])
    guides, results = kalinin.summarise(pairs=pd.DataFrame(rows), published=ref)
    assert len(guides) == 2 and results.difference_pp.iloc[0] == 0.0
    assert guides.set_index(kalinin.GUIDE).loc["X", "retrieved"]
    with pytest.raises(ValueError, match="three"):
        kalinin.summarise(pairs=pd.DataFrame(rows[:-1] + rows[-2:-1]), published=ref)


def test_kalinin_cli_writes_all_four_outputs(tmp_path):
    """Exercise all CLI branches with two schemes, three lines and a controlled reference.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    raw = pd.DataFrame()
    records = [{kalinin.PLATE: p} for p in ("P1", "P2", "P3")]
    pair_scores = pd.DataFrame(
        [
            {kalinin.GUIDE: f"g{i}", "rule": r, "p_value": 0.01, "mean_average_precision": 1}
            for i, r in itertools.product(range(100), kalinin.RULES)
        ]
    )
    refs = pd.DataFrame(
        [
            dict(normalisation=s, cell_line=line, rule=r, published_percent=100)
            for s, line, r in itertools.product(kalinin.SCHEMES, kalinin.CELLS, kalinin.RULES)
        ]
    )
    with (
        patch.object(kalinin.pd, "read_table", side_effect=[refs, raw, raw]),
        patch.object(kalinin, "eligible_profiles", return_value=pd.DataFrame(records)),
        patch.object(kalinin, "score_pair", return_value=(pd.DataFrame(), pair_scores)),
    ):
        kalinin.main(
            argv=[
                "--profiles-dir",
                str(tmp_path),
                "--output-dir",
                str(tmp_path),
                "--cache-dir",
                str(tmp_path),
            ]
        )
    assert len(list(tmp_path.glob("kalinin_*.tsv*"))) == 4
    assert pd.read_table(tmp_path / "kalinin_reproduction.tsv").difference_pp.eq(0).all()
    with pytest.raises(SystemExit):
        kalinin.main(
            argv=["--profiles-dir", ".", "--output-dir", ".", "--cache-dir", ".", "--workers", "0"]
        )


def test_archived_numeric_equality_and_differences(tmp_path, monkeypatch):
    """Check group alignment, the archived entry point and the tolerance on raw probabilities.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    import compare_archive as arc

    rows = [
        {
            "Metadata_pert_name": f"g{i}",
            "Preprocessing": "Standardize",
            "Cell type": "A",
            "mode": "r",
            "mAP": 0.4,
            "p_value": 0.03,
            "p < 0.05": True,
        }
        for i in range(1800)
    ]
    original = pd.DataFrame(rows)
    computed = original.rename(
        columns={
            "Preprocessing": "normalisation",
            "Cell type": "cell_line",
            "mode": "rule",
            "mAP": "mean_ap",
            "p_value": "combined_p",
            "p < 0.05": "retrieved",
        }
    ).assign(normalisation="Standardisation")
    assert arc.compare_guides(archive=original, computed=computed).same_decision.all()
    with pytest.raises(ValueError, match="differs"):
        arc.compare_guides(archive=original, computed=computed.assign(combined_p=0.5))
    with pytest.raises(ValueError, match="identifiers"):
        arc.compare_guides(archive=original.iloc[1:], computed=computed)
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "results"
    out.mkdir()
    computed.to_csv(out / "kalinin_guide_map.tsv.gz", sep="\t", index=False)
    (tmp_path / "outputs/figures").mkdir(parents=True)
    original.to_csv(tmp_path / "outputs/plate_well_position_map.csv", index=False)
    (tmp_path / "outputs/figures/Fig3A_plate_well_position_effects.pdf").write_bytes(b"test pdf")
    old = arc.copairs_map.mean_average_precision
    with patch.object(
        arc.copairs_map, "mean_average_precision", return_value="called"
    ) as calculation:

        def run_script(path, *, run_name):
            """Exercise the cache/worker override from the published caller's perspective.

            Args:
                path: File used for this test.
                run_name: Run identifier used in the output directory.

            Returns:
                None.
            """
            assert run_name == "__main__"
            assert (
                arc.copairs_map.mean_average_precision("AP table", ["guide"], max_workers=32)
                == "called"
            )

        with patch.object(arc.runpy, "run_path", side_effect=run_script):
            arc.main(
                argv=["--source-dir", str(tmp_path), "--output-dir", str(out), "--workers", "2"]
            )
        assert calculation.call_args.kwargs["max_workers"] == 2
    assert arc.copairs_map.mean_average_precision is old
    assert (out / "kalinin_archive_guide_check.tsv.gz").is_file()
