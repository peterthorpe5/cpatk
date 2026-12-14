"""Tests for input identity, fold independence, transforms, retrieval and reporting."""

import hashlib
import io
import json
import os
from pathlib import Path
from unittest.mock import Mock

import check_collection
import matplotlib.pyplot as plt
import model_stage
import numpy as np
import pandas as pd
import profile_inputs
import profile_stage
import public_models
import public_plots
import pytest
import report_public
import verify_public_results


def test_explicit_download_and_cached_inputs(tmp_path, monkeypatch, capsys):
    """Check verified staging, upstream identity, cache reuse and corruption detection.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.
        capsys: Captured standard output and error streams.

    Returns:
        None. Assertions check the expected behaviour.
    """
    manifest = profile_inputs.input_manifest()
    assert len(manifest) == 9 and manifest.plate.is_unique
    data = pd.DataFrame(
        {
            "Image_Metadata_Plate": ["P", "P"],
            "Image_Metadata_Well": ["A01", "A02"],
            "Metadata_pert_name": ["Target", "EMPTY"],
            "Metadata_gene_name": ["Gene", "EMPTY"],
            "Metadata_cell_line": ["L", "L"],
            "Cells_Mean": [1, 2],
            "Nuclei_Location_X": [1, 3],
            "Cytoplasm_Finite": [3, 4],
            "Image_Number": [0, 1],
        }
    )
    buf = io.BytesIO()
    data.to_csv(buf, index=False, compression="gzip")
    content = buf.getvalue()
    minimal = pd.DataFrame(
        [
            {
                "plate": "P",
                "input": "well.csv.gz",
                "cell_line": "L",
                "wells": 2,
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        ]
    )
    monkeypatch.setattr(
        profile_inputs.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(content)
    )
    profiles = profile_inputs.stage_inputs(root=tmp_path, source=None, manifest=minimal)
    assert profile_inputs.stage_inputs(root=tmp_path, source=profiles, manifest=minimal) == profiles
    assert profile_inputs.stage_inputs(root=tmp_path, source=None, manifest=minimal) == profiles
    frame, features = profile_inputs.load_plates(profiles=profiles, manifest=minimal)
    assert features == ["Cells_Mean", "Cytoplasm_Finite"] and list(frame.guide) == [
        "Target",
        "EMPTY",
    ]
    monkeypatch.setattr(profile_inputs, "input_manifest", lambda: minimal)
    profile_inputs.main(argv=["--run-root", str(tmp_path), "--source", str(profiles)])
    assert capsys.readouterr().out.strip() == str(profiles)
    with pytest.raises(ValueError, match="identity"):
        profile_inputs.load_plates(profiles=profiles, manifest=minimal.assign(wells=3))
    (profiles / "P" / "well.csv.gz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="mismatched"):
        profile_inputs.verify_inputs(profiles=profiles, manifest=minimal)
    with pytest.raises(ValueError, match="verification"):
        profile_inputs.stage_inputs(root=tmp_path, source=None, manifest=minimal.assign(sha256="x"))


def test_scale_uses_only_reference_and_imputes():
    """Check that filtering, imputation and scaling depend only on reference measurements.

    Returns:
        None. Assertions check the expected behaviour.
    """
    ref = pd.DataFrame({"A": [1, 2, 3, 4], "zero": [1] * 4, "rare": [1, np.nan, np.inf, np.nan]})
    stats = public_models.fit_scale(reference=ref)
    assert stats.index[stats.retained].tolist() == ["A"]
    assert public_models.transform(matrix=pd.DataFrame({"A": [17.5]}), scale=stats).iloc[0, 0] == 10
    with pytest.raises(ValueError):
        public_models.fit_scale(reference=ref[["zero"]])
    with pytest.raises(ValueError):
        public_models.transform(matrix=pd.DataFrame({"A": [np.nan]}), scale=stats)
    another = public_models.fit_scale(reference=pd.DataFrame({"A": [1, 2, 3], "B": [2, 4, 8]}))
    assert (
        public_models.transform(matrix=pd.DataFrame({"A": [np.nan], "B": [4]}), scale=another).iloc[
            0, 0
        ]
        == 0
    )


def test_ties_address_control_and_unseen():
    """Exercise tied neighbours, position exclusion, controls and unrepresented labels.

    Returns:
        None. Assertions check the expected behaviour.
    """
    ref = pd.DataFrame(
        {
            "well": ["A01", "B02", "C03"],
            "guide": ["g", "g", "h"],
            "plate": ["p2"] * 3,
            "target": ["x"] * 3,
            "cell_line": ["x"] * 3,
        }
    )
    q = ref.assign(plate="p1", guide=["g", "EMPTY", "new"])
    d = np.array([[0, 1, 1], [1, 2, 3], [2, 3, 4]])
    result = public_models.score_neighbours(query=q, reference=ref, distances=d, method="demo")
    strict = result[result.candidate_set.eq(public_models.RULES[1])].set_index("well")
    assert strict.loc["A01", "top1_credit"] == 0.5 and strict.loc["A01", "expected"] == 0.5
    assert strict.loc["A01", "min_ties"] == 2 and strict.loc["A01", "n_candidates"] == 2
    assert (
        strict.loc["B02", "status"] == "excluded" and strict.loc["C03", "status"] == "unseen_label"
    )
    assert pd.isna(strict.loc["C03", "top1_credit"])
    with pytest.raises(ValueError):
        public_models.score_neighbours(query=q, reference=q, distances=d, method="x")


def test_actual_outer_fit_uses_other_plates_only(tmp_path):
    """Train a small native model and verify that all fitted rows come from other plates.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    rng = np.random.default_rng(13)
    rows = []
    for p in ["one", "two", "three"]:
        for i in range(26):
            rows.append(
                dict(
                    plate=p,
                    well=f"A{i:02d}",
                    guide="EMPTY" if i == 25 else f"g{i % 5}",
                    target="t",
                    cell_line="L",
                    **{f"Cells_f{k}": v for k, v in enumerate(rng.normal(size=7))},
                )
            )
    wells = pd.DataFrame(rows)
    features = list(wells.filter(regex="^Cells"))
    settings = {
        "threads": 1,
        "epochs": 2,
        "dimensions": 3,
        "patience": 1,
        "seed": 42,
        "device": "cpu",
    }
    rec, info = public_models.run_fold(
        wells=wells, features=features, plate="three", settings=settings, directory=tmp_path / "fit"
    )
    assert info.reference_wells.item() == 50 and len(rec) == 26 * 6
    member = pd.read_table(tmp_path / "fit/membership.tsv")
    assert set(member.plate) == {"one", "two"} and "EMPTY" not in set(member.guide)
    co = pd.read_parquet(tmp_path / "fit/coordinates.parquet")
    assert set(co.loc[co.role.eq("outer_test"), "plate"]) == {"three"}
    assert np.allclose(np.linalg.norm(co.filter(regex="^native_"), axis=1), 1, atol=1e-5)
    raw = rec.loc[rec.method.eq("Scaled features")].rename(
        columns={"plate": "Metadata_Plate", "well": "Metadata_Well", "guide": "Metadata_pert_name"}
    )
    path = tmp_path / "benchmark.tsv"
    raw.to_csv(path, sep="\t", index=False)
    public_models.validate_baseline(queries=rec, benchmark=path)
    with pytest.raises(AssertionError):
        public_models.validate_baseline(queries=rec.assign(n_candidates=17), benchmark=path)
    with pytest.raises(ValueError):
        public_models.fit_encoder(
            x=wells[features], meta=wells, settings=settings, directory=tmp_path
        )
    with pytest.raises(ValueError):
        public_models.run_fold(
            wells=wells, features=features, plate="absent", settings=settings, directory=tmp_path
        )


def test_report_plot_helpers_and_failures(tmp_path):
    """Exercise public report graphics, embedded downloads and incomplete-stage failures.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    frame = pd.DataFrame(
        {
            "plate": ["a", "a", "b", "b", "c", "c"],
            "well": ["01", "02"] * 3,
            "guide": ["G", "EMPTY"] * 3,
            "cell_line": np.repeat(public_plots.LINES, 2),
            "latent_1": [1, 2, 3, 2, 5, 4],
            "latent_2": [2, 3, 1, 6, 3, 5],
        }
    )
    coords, var = public_plots.project_common(coordinates=frame)
    assert len(coords) == 6 and sum(var) == pytest.approx(1)
    with pytest.raises(ValueError):
        public_plots.project_common(coordinates=pd.concat([frame, frame]))
    f = public_plots.plot_embedding(projected=coords, variance=var)
    assert "data:image/png;base64" in report_public.embedded_plot(figure=f, description="wells")
    pub = pd.DataFrame(
        [
            {
                "cell_line": line_name,
                "method": m,
                "candidate_set": c,
                "retrieval": 0.13,
                "expected": 0.01,
            }
            for line_name in public_plots.LINES
            for m in public_plots.METHODS
            for c in public_plots.RULES
        ]
    )
    f = public_plots.plot_public(summary=pub)
    assert len(f.axes) == 2
    plt.close(f)
    text = tmp_path / "source.tsv"
    text.write_bytes(b"A\tB\n")
    assert "QQlCCg==" in report_public.download_link(path=text, label="data")
    with pytest.raises(ValueError, match="Incomplete analysis"):
        report_public.build_report(root=tmp_path, output=tmp_path / "index.html")
    with pytest.raises(ValueError):
        model_stage.run_models(profiles=tmp_path, output=tmp_path, settings={"threads": 0})
    (tmp_path / "models").mkdir()
    (tmp_path / "models/run.json").write_text(
        json.dumps({"slurm_job_id": "1", "device": "cpu", "gpu": None})
    )
    with pytest.raises(ValueError, match="CUDA"):
        check_collection.check_collection(root=tmp_path, job="1")


def test_command_entrypoints(tmp_path, monkeypatch):
    """Dispatch named options through every public stage entry point.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    for mod, callback, args in [
        (report_public, "build_report", ["--run-dir", "x", "--output", "y"]),
        (check_collection, "check_collection", ["--run-dir", "x", "--job-id", "123"]),
        (model_stage, "run_models", ["--profiles", "x", "--output-dir", "y", "--device", "cpu"]),
        (profile_stage, "describe_profiles", ["--profiles", "x", "--output-dir", "y"]),
    ]:
        fake = Mock()
        monkeypatch.setattr(mod, callback, fake)
        if mod is profile_stage:
            monkeypatch.setattr(mod, "load_plates", lambda **kw: (pd.DataFrame(), []))
        mod.main(argv=args)
        fake.assert_called_once()
    with pytest.raises(SystemExit):
        profile_stage.main(argv=["--profiles", "x", "--output-dir", "y", "--repeats", "0"])


def test_descriptive_pipeline_writes_actual_stages(tmp_path):
    """Run real descriptive CPATK methods on a small artificial well cohort.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    rng = np.random.default_rng(91)
    metadata = pd.DataFrame(
        [
            {
                "plate": plate,
                "well": f"{'AB'[i // 16]}{i % 16 + 1:02}",
                "cell_line": "A549",
                "guide": f"g{i % 10}" if i < 30 else "EMPTY",
                "target": f"t{i % 3}",
            }
            for plate in ["p1", "p2", "p3"]
            for i in range(32)
        ]
    )
    features = [f"Cells_f{i}" for i in range(14)]
    frame = metadata.join(pd.DataFrame(rng.normal(size=(len(metadata), 14)), columns=features))
    profile_stage.describe_profiles(
        wells=frame, features=features, output=tmp_path / "qc", seed=42, repeats=2
    )
    assert (tmp_path / "qc/COMPLETE").is_file()
    assert len(pd.read_parquet(tmp_path / "qc/guide_consensus.parquet")) == 10


@pytest.mark.skipif(
    not os.environ.get("CPATK_TEST_PROFILES"),
    reason="Set CPATK_TEST_PROFILES to the nine original plates",
)
def test_full_measured_pipeline(tmp_path):
    """Fit and verify every measured outer plate, run QC and build an offline report.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    profiles = Path(os.environ["CPATK_TEST_PROFILES"])
    model_stage.run_models(
        profiles=profiles,
        output=tmp_path / "models",
        settings={
            "device": "cpu",
            "threads": 3,
            "epochs": 2,
            "patience": 1,
            "dimensions": 16,
            "seed": 42,
        },
    )
    profile_stage.main(
        argv=[
            "--profiles",
            str(profiles),
            "--output-dir",
            str(tmp_path / "profiles"),
            "--repeats",
            "2",
        ]
    )
    verify_public_results.main(argv=["--models-dir", str(tmp_path / "models")])
    report_public.build_report(root=tmp_path, output=tmp_path / "index.html")
    assert (tmp_path / "index.html").stat().st_size > 100000


def test_collection_requires_matching_job_and_membership(tmp_path, monkeypatch):
    """Accept a matching simulated scheduler receipt and reject a leaked test plate.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    model = tmp_path / "models"
    model.mkdir()
    (tmp_path / "profiles").mkdir()
    for stage in (model, tmp_path / "profiles"):
        (stage / "COMPLETE").write_text("ok")
    (model / "run.json").write_text(
        json.dumps({"slurm_job_id": "22", "device": "cuda", "gpu": "test fixture"})
    )
    monkeypatch.setattr(
        check_collection, "input_manifest", lambda: pd.DataFrame({"plate": ["test"]})
    )
    folder = model / "folds" / "test"
    folder.mkdir(parents=True)
    mem = pd.DataFrame({"plate": ["ref1"] * 328 + ["ref2"] * 328})
    mem.to_csv(folder / "membership.tsv", sep="\t", index=False)
    pd.DataFrame(
        {"plate": "test", "well": range(20736), "method": "fixture", "candidate_set": "fixture"}
    ).to_csv(model / "heldout_queries.tsv.gz", sep="\t", index=False)
    check_collection.main(argv=["--run-dir", str(tmp_path), "--job-id", "22"])
    mem.loc[0, "plate"] = "test"
    mem.to_csv(folder / "membership.tsv", sep="\t", index=False)
    with pytest.raises(ValueError, match="membership"):
        check_collection.check_collection(root=tmp_path, job="22")


def test_independent_verification_rejects_incomplete_queries(tmp_path):
    """Reject incomplete per-query evidence before trusting saved summary tables.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    pd.DataFrame({"plate": ["P"], "well": ["A01"], "method": ["M"], "candidate_set": ["C"]}).to_csv(
        tmp_path / "heldout_queries.tsv.gz", sep="\t", index=False
    )
    with pytest.raises(ValueError, match="quantity"):
        verify_public_results.verify_results(models=tmp_path)
