"""Verify assay identity, held-compound evaluation, numerical evidence and shell entry points."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmarks.compounds import collect, evaluate, profiles, report, run
from benchmarks.fetch_data import source_records
from benchmarks.public_full.public_models import fit_scale, transform

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def wells():
    """Build independent compounds, annotated repeat wells, vehicles and numerical features.

    Returns:
        Well table with known compound, dose and mechanism assignments.
    """
    rng = np.random.default_rng(27)
    records = []
    for plate_no in range(2):
        for i in range(6):
            for j in range(2):
                v = rng.normal(size=5) + np.array([3 * (i % 2), i // 2, 0, j, 0])
                records.append(
                    dict(
                        plate=f"P{plate_no}",
                        well=f"B{i}{j}",
                        dose=j + 1,
                        compound=f"C{i}",
                        name=f"C{i}",
                        moa=f"M{i % 2}",
                        control=False,
                        **dict(zip([f"Cells_F{k}" for k in range(5)], v)),
                    )
                )
        for j in range(2):
            records.append(
                dict(
                    plate=f"P{plate_no}",
                    well=f"A0{j}",
                    dose=0,
                    compound="DMSO",
                    name="DMSO",
                    moa="DMSO",
                    control=True,
                    **{f"Cells_F{k}": 0.5 for k in range(5)},
                )
            )
    return pd.DataFrame(records)


def test_well_eligibility_and_vehicle_transform(wells):
    """Keep multi-compound classes, count physical vehicles and centre before aggregation.

    Args:
        wells: Small chemical screen with replicates and annotated mechanisms.

    Returns:
        None. Assertions check the expected behaviour.
    """
    features = profiles.morphology(
        columns=[*wells, "Cells_Location_Center_X", "Cells_Neighbors_FirstClosestObjectNumber_1"]
    )
    assert len(features) == 5
    units, x, audit, plates = profiles.prepare(wells=wells, features=features)
    assert len(units) == 12 and units.n_wells.eq(2).all() and plates.vehicles.eq(2).all()
    assert audit.status.value_counts().to_dict() == {"eligible": 24, "vehicle": 4}
    expected = wells.loc[(wells.compound == "C0") & (wells.dose == 1), features].mean() - 0.5
    np.testing.assert_allclose(x.iloc[0], expected)
    with pytest.raises(ValueError, match="exactly once"):
        profiles.prepare(wells=pd.concat([wells, wells.iloc[:1]]), features=features)
    with pytest.raises(ValueError, match="vehicle wells"):
        profiles.prepare(wells=wells.loc[~wells.control], features=features)
    more = wells.iloc[:4].copy()
    more["well"] = ["M01", "M02", "M03", "M04"]
    more["compound"] = ["many", "new", None, "unseen"]
    more["moa"] = ["a|b", "single", "available", None]
    audit = profiles.prepare(wells=pd.concat([wells, more]), features=features)[2]
    assert set(audit.iloc[-4:].status) == {
        "multiple_mechanisms",
        "singleton_mechanism",
        "missing_identity_or_dose",
        "unannotated",
    }
    changed = wells.copy()
    changed.loc[0, "moa"] = "different"
    assert "conflicting_parent_labels" in set(
        profiles.prepare(wells=changed, features=features)[2].status
    )
    with pytest.raises(ValueError, match="distinct"):
        profiles.morphology(columns=["plate", "Cells_F0", "Cells_F0"])


def test_bbbc_join_requires_matching_dose(tmp_path):
    """Join labelled doses only, remove repeated image metadata and fail on a missing gold dose.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    pd.DataFrame(
        {
            "Image_Metadata_Plate": ["P", "P"],
            "Image_Metadata_Well": ["A01", "A02"],
            "Cells_F": [1, 2],
        }
    ).to_csv(tmp_path / "ljosa_2013.csv", index=False)
    d = {
        "Image_Metadata_Plate_DAPI": ["P"] * 3,
        "Image_Metadata_Well_DAPI": ["A01", "A01", "A02"],
        "Image_Metadata_Compound": ["c"] * 3,
        "Image_Metadata_Concentration": [1, 1, 2],
    }
    pd.DataFrame(d).to_csv(tmp_path / "BBBC021_v1_image.csv", index=False)
    truth = pd.DataFrame({"compound": ["c"], "concentration": [1], "moa": ["m"]})
    truth.to_csv(tmp_path / "BBBC021_v1_moa.csv", index=False)
    frame, features = profiles.bbbc_wells(cache=tmp_path)
    assert features == ["Cells_F"] and frame.moa.isna().sum() == 1
    truth.assign(concentration=3).to_csv(tmp_path / "BBBC021_v1_moa.csv", index=False)
    with pytest.raises(ValueError, match="annotated treatments"):
        profiles.bbbc_wells(cache=tmp_path)


def test_lincs_selects_all_fifteen_plates_and_verifies_metadata(tmp_path):
    """Use all U2OS 24-hour plates, group by chemical connectivity and reject acquisition drift.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    plates = [f"P{i:02d}" for i in range(15)]
    pd.DataFrame({"Assay_Plate_Barcode": plates, "Plate_Map_Name": "map_U2OS_24H"}).to_csv(
        tmp_path / "barcode_platemap.csv", index=False
    )
    frame = pd.DataFrame(
        {
            "Metadata_cell_line": ["U2OS"],
            "Metadata_time_point": ["24H"],
            "Metadata_plate_map_name": ["map_U2OS_24H"],
            "Metadata_Well": ["A01"],
            "Metadata_InChIKey14": ["PARENT"],
            "Metadata_pert_iname": ["c"],
            "Metadata_dose_recode": [2],
            "Metadata_moa": ["m"],
            "Metadata_broad_sample": ["id"],
            "Cells_Area": [1],
        }
    )
    for plate in plates:
        frame.assign(Metadata_Plate=plate).to_csv(
            tmp_path / f"{plate}_augmented.csv.gz", index=False
        )
    data, feats = profiles.lincs_wells(cache=tmp_path)
    assert len(data) == 15 and data.compound.eq("PARENT").all() and feats == ["Cells_Area"]
    frame.assign(Metadata_Plate=plates[0], Metadata_time_point="6H").to_csv(
        tmp_path / f"{plates[0]}_augmented.csv.gz", index=False
    )
    with pytest.raises(ValueError, match="acquisition metadata"):
        profiles.lincs_wells(cache=tmp_path)


def test_query_ties_chance_no_positive_and_leakage():
    """Split closest ties, enforce disjoint addresses and reject a compound shared across folds.

    Returns:
        None. Assertions check the expected behaviour.
    """
    ref = pd.DataFrame(
        {"compound": ["C1", "C2"], "moa": ["a", "b"], "dose": [1, 1], "addresses": ["A01", "B01"]}
    )
    q = pd.DataFrame(
        {"name": ["three"], "compound": ["C3"], "moa": ["a"], "dose": [1], "addresses": ["A01"]}
    )
    values = np.array([[0.4, 0.4]])
    score = evaluate.score(queries=q, reference=ref, distances=values, method="PCA", seed=42)
    assert score.iloc[0].credit == score.iloc[0].candidate_chance == 0.5
    assert score.iloc[0].tied == 2 and score.iloc[1].status == "no_eligible_positive"
    with pytest.raises(ValueError, match="occur"):
        evaluate.score(
            queries=q.assign(compound="C1"), reference=ref, distances=values, method="PCA", seed=42
        )
    undefined = evaluate.score(
        queries=q, reference=ref, distances=values * np.nan, method="PCA", seed=42
    )
    assert undefined.iloc[0].status == "undefined_cosine"


def test_outer_holdout_excludes_query_from_scaling_and_encoder(wells):
    """A held-out compound's extremes cannot change its training transforms or model diagnostics.

    Args:
        wells: Small chemical screen with replicates and annotated mechanisms.

    Returns:
        None. Assertions check the expected behaviour.
    """
    units, x, _, _ = profiles.prepare(wells=wells, features=profiles.morphology(columns=wells))
    result = evaluate.evaluate(units=units, x=x, seeds=(42,), device="cpu", threads=1, epochs=1)
    scores, folds, scales, fits = result
    assert folds.train_compounds.eq(5).all() and len(fits) == 6 and len(scores) == 12 * 3 * 2
    assert (scores.first_reference != scores.compound).all()
    held = units.compound.eq("C0")
    changed = x.copy()
    changed.loc[held] = 1e8
    expected = fit_scale(reference=changed.loc[~held]).reset_index()
    pd.testing.assert_frame_equal(
        scales.loc[scales.held_compound.eq("C0"), expected.columns].reset_index(drop=True), expected
    )
    assert (
        transform(matrix=changed.loc[held], scale=expected.set_index("feature")).max().max() > 1000
    )
    assert fits.n_profiles.eq(10).all()
    clipped = evaluate.evaluate(
        units=units, x=x, seeds=(42,), device="cpu", threads=1, epochs=1, clip_abs=0.5
    )[1]
    assert clipped.max_abs_after_transform.max() <= 0.5
    assert (clipped.max_abs_before_clip > 0.5).all()
    with pytest.raises(ValueError, match="clip_abs"):
        evaluate.evaluate(units=units, x=x, seeds=(42,), device="cpu", threads=1, clip_abs=0)
    with pytest.raises(ValueError, match="distinct seeds"):
        evaluate.evaluate(units=units, x=x, seeds=(42, 42), device="cpu", threads=1)
    summary, by_class, diff = evaluate.summarise(queries=scores)
    assert len(summary) == 6 and len(by_class) == 12 and len(diff) == 4
    assert (diff.improved + diff.tied + diff.worsened).eq(diff.compounds).all()


def test_compound_weighting_and_common_denominator():
    """Weight compounds equally and pair out treatments with a missing method score.

    Returns:
        None. Assertions check the expected behaviour.
    """
    q = []
    for method in evaluate.METHODS:
        for i, (c, d) in enumerate([("a", 1), ("a", 2), ("b", 1), ("b", 2), ("b", 3)]):
            hit = (c == "a" and method == "CPATK encoder") or (c == "b" and method == "PCA")
            q.append(
                dict(
                    method=method,
                    compound=c,
                    dose=d,
                    moa="m",
                    rule="other_compound",
                    seed=42,
                    credit=np.nan if i == 1 and method == "PCA" else float(hit),
                    candidate_chance=0.25,
                )
            )
    summary, _, paired = evaluate.summarise(queries=pd.DataFrame(q))
    enc = summary[summary.method.eq("CPATK encoder")].iloc[0]
    assert (
        enc.scored == 4
        and enc.attempted == 5
        and enc.treatment_accuracy == 0.25
        and enc.compound_accuracy == 0.5
    )
    assert paired.loc[paired.baseline.eq("PCA"), "difference"].item() == 0


def test_cli_stage_reports_and_collection(wells, tmp_path, monkeypatch):
    """Run the real native model, render both reports and enforce final evidence checks.

    Args:
        wells: Small chemical screen with replicates and annotated mechanisms.
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    out = tmp_path / "results"
    x = profiles.morphology(columns=wells)
    monkeypatch.setattr(run, "fetch", lambda **_: None)
    monkeypatch.setattr(run, "bbbc_wells", lambda **_: (wells, x))
    monkeypatch.setattr(run, "lincs_wells", lambda **_: (wells, x))
    for study in ("bbbc021", "lincs"):
        dest = out / study
        run.run(
            study=study,
            cache=tmp_path,
            output=dest,
            seeds=(42,),
            device="cpu",
            threads=1,
            offline=True,
            epochs=1,
        )
        assert "data:application/octet-stream" in report.write_report(directory=dest).read_text()
        (dest / "benchmark_complete.json").write_text(json.dumps({"settings": {"stage": study}}))
    collect.main(argv=["--run-dir", str(out)])
    assert "lincs/index.html" in (out / "index.html").read_text()
    prior = tmp_path / "cell_health" / "models"
    prior.mkdir(parents=True)
    methods = list(evaluate.METHODS)
    v = pd.DataFrame({"representation": methods, "status": "verified"})
    v.to_csv(prior / "public_verification.tsv", sep="\t", index=False)
    pd.DataFrame(
        {
            "candidate_set": "other_plate",
            "method": methods,
            "match_credit": [3, 2, 4],
            "scored": 7,
            "expected": 0.12,
        }
    ).to_csv(prior / "by_line.tsv", sep="\t", index=False)
    (prior / "run.json").write_text(json.dumps({"slurm_job_id": 123, "device": "cuda"}))
    page = collect.collect(root=out, cell_health_dir=prior.parent).read_text()
    assert "Slurm job 123" in page and "CPATK_bbbc021_report.html" in page
    v.assign(status="failed").to_csv(prior / "public_verification.tsv", sep="\t", index=False)
    with pytest.raises(ValueError, match="verification"):
        collect.collect(root=out, cell_health_dir=prior.parent)
    with pytest.raises(FileExistsError):
        run.main(
            argv=[
                "--study",
                "bbbc021",
                "--data-dir",
                str(tmp_path),
                "--output-dir",
                str(out / "bbbc021"),
            ]
        )
    (out / "lincs/queries.tsv.gz").unlink()
    with pytest.raises(ValueError, match="Missing evidence"):
        collect.collect(root=out)
    records = source_records(scope="compounds")
    assert len(records) == 19 and len({r["sha256"] for r in records}) == 19


def test_slurm_two_job_submission(tmp_path):
    """Check the two real script invocations, job receipt, CPU resource flags and offline option.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    sbatch = tmp_path / "sbatch"
    sbatch.write_text('#!/bin/sh\necho "$*" >> "$CALLS"\nwc -l < "$CALLS"\n')
    sbatch.chmod(0o755)
    env = {
        **os.environ,
        "PATH": str(tmp_path) + ":" + os.environ["PATH"],
        "CALLS": str(tmp_path / "calls"),
        "CPATK_PYTHON": "/bin/true",
        "CPATK_BENCH_OUT": str(tmp_path / "out"),
        "CPATK_BENCH_CACHE": str(tmp_path / "cache"),
        "CPATK_DEVICE": "cpu",
    }
    out = subprocess.run(
        ["bash", str(ROOT / "benchmarks/submit_compounds_dundee.sh")],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "bbbc021\t1" in out.stdout and "lincs\t2" in out.stdout
    lines = (tmp_path / "calls").read_text().splitlines()
    assert all("--cpus-per-task=1" in line and "--threads 1" in line for line in lines)
    assert len(lines) == 2 and all("--offline" in line and "--gpus" not in line for line in lines)
