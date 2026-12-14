"""Check public command boundaries, cross-file consistency and failure handling."""

import json
import os
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd
import pytest

from cpatk.cli import explain, moa


@pytest.mark.parametrize("design", ["paired_exports", "plate_confounded", "invalid_map"])
def test_cli_from_raw_files_to_html(tmp_path, design):
    """Run two installed commands in isolation and reconcile their report with the well table.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        design: Assay design to generate, including any intended confounding.

    Returns:
        None. Assertions check the expected behaviour.
    """
    raw = tmp_path / "raw exports"
    result = tmp_path / "project report"
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MPLBACKEND": "Agg"}
    subprocess.run(
        [
            sys.executable,
            "-m",
            "cpatk.assay_examples",
            "--design",
            "dose_series" if design == "invalid_map" else design,
            "--output-dir",
            str(raw),
            "--seed",
            "13",
        ],
        cwd=tmp_path,
        env=env,
        check=True,
        timeout=240,
    )
    config = raw / "project.json"
    if design == "invalid_map":
        metadata = raw / json.loads(config.read_text())["metadata"]
        pd.read_table(metadata).iloc[:-1].to_csv(metadata, sep="\t", index=False)
    job = subprocess.run(
        [
            sys.executable,
            "-m",
            "cpatk.project",
            "--config",
            str(config),
            "--output-dir",
            str(result),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    page = result / "index.html"
    status = pd.read_table(result / "run_status.tsv").loc[0, "status"]
    if design == "invalid_map":
        assert job.returncode != 0 and "matched" in job.stderr
        assert status == "failed" and not page.exists()
        return
    assert job.returncode == 0, job.stderr
    assert status == "complete"
    html = page.read_text(encoding="utf-8")
    assert "Well profile space" in html and "data-profiles" in html
    links = [urlsplit(link) for link in re.findall(r'(?:href|src)=["\x27]([^"\x27]+)', html)]
    local = [unquote(link.path) for link in links if link.path and not link.scheme]
    assert any("retrieval_queries.tsv" in link for link in local)
    for link in local:
        path = (result / link).resolve()
        assert result.resolve() in path.parents and path.is_file(), link
    queries = pd.read_table(result / "retrieval_queries.tsv")
    wells = pd.read_table(result / "well_profiles.tsv.gz")
    assert len(queries) == len(wells) == 96
    assert len(pd.read_table(result / "site_profiles.tsv.gz")) == 192
    assert queries.status.eq("excluded").sum() == 16
    scored = queries.query("status == 'scored'")
    if design == "plate_confounded":
        assert scored.empty and queries.status.eq("unseen_label").sum() == 80
        assert "80 eligible wells were unscored" in html and "No well had a supported" in html
    else:
        assert len(scored) == 80
        assert f"top-one retrieval was {scored.top1_credit.mean():.1%}" in html
        assert f"would give {scored.expected.mean():.1%}" in html
        assert pd.read_table(result / "retrieval_by_block.tsv").scored.sum() == 80


@pytest.mark.parametrize("anchors", ["file", "labels"])
def test_profile_to_mechanism_report(tmp_path, monkeypatch, anchors):
    """Check separate annotation and in-table label routes through classification and plotting.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.
        anchors: Source of the mechanism annotations for this test.

    Returns:
        None. Assertions check the expected behaviour.
    """
    rng = np.random.default_rng(7)
    data = pd.DataFrame(rng.normal(size=(16, 5)), columns=[f"Cells_Area_{i}" for i in range(5)])
    data["cpd_id"] = list("ABCDEFGHIJKLMNOP")
    data["label"] = np.repeat(["alpha", "beta"], 8)
    source = tmp_path / "profiles.tsv"
    data.to_csv(source, sep="\t", index=False)
    out = tmp_path / "results"
    args = [
        "cpatk-moa",
        "--input_table",
        str(source),
        "--output_dir",
        str(out),
        "--class_column",
        "label",
        "--run_knn",
        "--n_neighbors",
        "3",
        "--n_permutations",
        "0",
        "--score_method",
        "csls",
        "--make_projection_plots",
        "--projection",
        "pca",
    ]
    if anchors == "file":
        ref = tmp_path / "annotations.tsv"
        data.iloc[::2][["cpd_id", "label"]].to_csv(ref, sep="\t", index=False)
        args += ["--anchor_table", str(ref), "--anchor_moa_column", "label"]
    monkeypatch.setattr(sys, "argv", args)
    moa.main()
    assert len(pd.read_table(out / "moa_anchor_table.tsv")) == (8 if anchors == "file" else 16)
    assert len(pd.read_table(out / "knn_predictions.tsv")) == 16
    assert (out / "moa_summary.xlsx").is_file() and (out / "moa_report.html").is_file()
    assert len(pd.read_table(out / "advanced_moa_pca_coordinates.tsv")) >= 16


def test_query_explanation_and_control_reports(tmp_path, monkeypatch):
    """Explain one query, exclude its self-match and report controls separately.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    source = tmp_path / "profiles.tsv"
    table = pd.DataFrame(
        np.random.default_rng(42).normal(size=(16, 4)),
        columns=[f"Cells__AreaShape_{i}" for i in range(4)],
    )
    table["cpd_id"] = np.repeat(["drug", "near", "other", "vehicle"], 4)
    table["cpd_type"] = np.repeat(["active", "active", "other", "DMSO"], 4)
    table.to_csv(source, sep="\t", index=False)
    neighbours = tmp_path / "near.tsv"
    neighbours.write_text("query_id\tneighbour_id\ndrug\tdrug\ndrug\tnear\nmissing\tnear\n")
    dest = tmp_path / "explanations"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cpatk-explain",
            "--input_table",
            str(source),
            "--output_dir",
            str(dest),
            "--class_column",
            "cpd_type",
            "--query_ids",
            "drug,vehicle,missing",
            "--nn_file",
            str(neighbours),
            "--run_feature_tests",
            "--run_neighbourhood_shap",
            "--run_query_background_shap",
            "--n_repeats",
            "1",
            "--include_shap",
            "--n_top_features",
            "3",
            "--n_dependence_plots",
            "1",
        ],
    )
    explain.main()
    folders = dest / "query_neighbourhoods"
    drug = folders / "drug"
    assert pd.read_table(drug / "selected_neighbours.tsv").neighbour_id.tolist() == ["near"]
    assert len(pd.read_table(drug / "query_vs_background_feature_statistics.tsv")) == 4
    assert len(pd.read_table(drug / "top_shap_features_driving_query_difference.tsv")) == 3
    assert (drug / "query_explanation_report.html").exists()
    assert (dest / "feature_explanation_report.html").exists()
    control = folders / "vehicle" / "query_vs_background_feature_statistics_status.tsv"
    assert pd.read_table(control).loc[0, "status"] == "skipped_query_is_background"
    assert (
        pd.read_table(folders / "missing" / "neighbourhood_shap_status.tsv").loc[0, "status"]
        == "failed"
    )
