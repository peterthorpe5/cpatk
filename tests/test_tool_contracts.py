"""Focused contracts for profile inputs, optional backends, projection and evaluation."""

from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.svm import LinearSVC

from cpatk import (
    ai,
    clipn_adapter,
    embedding,
    explainability,
    features,
    metadata_validation,
    ml,
    moa,
    moa_advanced,
    neighbourhood_explain,
    reporting,
    visualisation,
)
from cpatk.cli import clipn, synthetic_latent_benchmark
from cpatk.cli.moa import _normalise_anchor_columns


def test_backend_paths_and_manifest(tmp_path):
    """A relative-path manifest resolves from its directory and loads both matrices.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    table = pd.DataFrame({"area": [1, 2]})
    for name in ("one", "two"):
        table.to_csv(tmp_path / f"{name}.tsv", sep="\t", index=False)
    manifest = tmp_path / "inputs.tsv"
    pd.DataFrame({"name": ["one", "two"], "file": ["one.tsv", "two.tsv"]}).to_csv(
        manifest, sep="\t", index=False
    )
    sources = clipn._dataset_paths_from_args(argparse.Namespace(datasets_csv=str(manifest)), None)
    loaded, audit = clipn_adapter.load_clipn_datasets(dataset_paths=sources)
    assert (
        list(loaded) == ["one", "two"]
        and loaded["one"]["area"].tolist() == [1, 2]
        and set(audit["dataset"]) == {"one", "two"}
    )
    assert clipn.parse_named_datasets(values=["left=left.tsv"]) == {"left": Path("left.tsv")}
    assert clipn.parse_int_list(value="5, 2") == [5, 2]
    assert (
        ai.run_optional_clipn_placeholder(input_tables=loaded)["ai_status"].loc[0, "n_input_tables"]
        == 2
    )
    path = clipn_adapter.save_model_pickle(model={"reference": [1, 2]}, path=tmp_path / "model.pkl")
    assert clipn_adapter.load_model_pickle(path=path) == {"reference": [1, 2]}


def test_column_lists_and_conflicts(tmp_path):
    """Read a feature list and locate conflicting annotations within a key.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    file = tmp_path / "features.txt"
    file.write_text("# selected features\nCells_AreaShape_Area\n\n")
    assert features.read_column_list_file(path=str(file)) == ["Cells_AreaShape_Area"]
    assert metadata_validation._conflicting_columns(
        block=pd.DataFrame({"key": ["x", "x"], "drug": ["a", "b"], "same": [1, 1]}), keys=["key"]
    ) == ["drug"]
    actual = _normalise_anchor_columns(
        anchors=pd.DataFrame({"id": [" a", "a", "b"], "moa": ["m", "m", None]}),
        id_column="id",
        moa_column="moa",
    )
    assert actual.to_dict("records") == [{"id": "a", "moa": "m"}]


def test_explainability_sampling_and_models():
    """SHAP axes and feature rankings preserve measured feature identity.

    Returns:
        None. Assertions check the expected behaviour.
    """
    raw = np.arange(24).reshape(4, 3, 2)
    np.testing.assert_array_equal(
        neighbourhood_explain._normalise_shap_values(
            shap_raw=raw, n_features=3, prefer_class_index=1
        ),
        raw[:, :, 1],
    )
    importance = explainability.calculate_tree_native_importance(
        model=SimpleNamespace(feature_importances_=[0.1, 0.9]), feature_names=["a", "b"]
    )
    assert importance["feature"].tolist() == ["b", "a"]
    labels = pd.Series(list("aaaabbcc"), index=np.arange(8) + 10)
    indices = explainability._sample_indices_stratified(labels=labels, max_rows=4, random_state=4)
    assert len(set(indices)) == 4 and set(labels.iloc[indices]) == {"a", "b", "c"}
    assert (
        len(explainability._sample_indices_stratified(labels=labels, max_rows=2, random_state=5))
        == 2
    )
    calibrated = ml._make_calibrated_classifier(base_estimator=LinearSVC())
    assert calibrated.cv == 3


def test_projections_and_neighbour_statistics(tmp_path):
    """Verify coordinate alignment and the hypergeometric expectation on small known data.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    x = pd.DataFrame({"f": [1.0, 1.1, 1.2, -1, -1.1, -1.2], "g": [0, 0.1, 0.2, 0, 0.1, 0.2]})
    coords = embedding.run_tsne(features=x, perplexity=2, random_state=7)
    assert coords.shape == (6, 2) and np.isfinite(coords).all().all()
    k, stats = moa_advanced.choose_k_by_silhouette(values=x.to_numpy(), k_values=[1, 2])
    assert k == 2 and "skipped_invalid_k" in stats["status"].tolist()
    ids = x.assign(id=list("abcdef"))
    centres = x.iloc[[0, 3]].assign(moa=["a", "b"], centroid_id=["a1", "b1"])
    comp, cent, both = moa_advanced.project_embedding_with_centroids(
        embedding_table=ids, centroid_table=centres, id_column="id", feature_columns=["f", "g"]
    )
    assert len(both) == 8 and len(comp) == 6 and len(cent) == 2
    out = tmp_path / "projection.png"
    moa_advanced.plot_projection(
        compound_coords=comp, centroid_coords=cent, id_column="id", method="pca", output_path=out
    )
    assert out.is_file()
    enriched = moa.calculate_nearest_neighbour_moa_enrichment(
        neighbour_table=pd.DataFrame({"query_index": [0, 0], "neighbour_class": ["x", "x"]}),
        class_labels=pd.Series(["x", "x", "y", "y"]),
    )
    assert enriched.loc[0, "hypergeom_p_value"] == pytest.approx(1 / 6)


@pytest.mark.parametrize(
    ("module", "fn"),
    [("umap", visualisation.calculate_umap), ("phate", visualisation.calculate_phate)],
)
def test_optional_coordinate_backends_report_missing_dependency(module, fn, monkeypatch):
    """Each optional coordinate method clearly identifies its missing package.

    Args:
        module: Module providing the implementation under test.
        fn: Callable exercised by this parameterised case.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(ImportError):
        fn(features=pd.DataFrame({"a": [0.0, 1.0, 2.0], "b": [1.0, 2.0, 3.0]}))


def test_report_asset_collisions_and_review_priority(tmp_path):
    """Identically named figures remain distinct and warnings take priority over passes.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    dirs = [tmp_path / "left", tmp_path / "right"]
    for i, folder in enumerate(dirs):
        folder.mkdir()
        (folder / "image.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg"><text>{i}</text></svg>'
        )
    out = reporting.make_html_report(
        title="QC <case>",
        output_path=tmp_path / "index.html",
        summary_tables={"QC": pd.DataFrame({"status": ["ok", "warning"]})},
        plot_paths=[p / "image.svg" for p in dirs],
    )
    html = out.read_text()
    assert "QC &lt;case&gt;" in html and "Review flagged tables" in html
    assert [p.read_text() for p in sorted((tmp_path / "report_assets").rglob("*.svg"))] == [
        (p / "image.svg").read_text() for p in dirs
    ]
    assert "data:image/svg+xml;base64," in html


def test_benchmark_cli_minimum(tmp_path, monkeypatch):
    """Exercise the installed synthetic benchmark API and verify its shared partition.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    dest = tmp_path / "latent"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench",
            "--output_dir",
            str(dest),
            "--scenarios",
            "clean_biology",
            "--seed_values",
            "9",
            "--n_compounds",
            "8",
            "--n_moa_classes",
            "2",
            "--n_features",
            "12",
            "--n_informative_features",
            "5",
            "--latent_dim",
            "3",
            "--skip_native_contrastive",
        ],
    )
    synthetic_latent_benchmark.main()
    summary = pd.read_table(dest / "synthetic_metric_summary.tsv")
    assert set(summary["method"]) == {"raw_scaled_features", "pca"}
    assert set(pd.read_table(next(dest.glob("*/benchmark_partition.tsv")))["split"]) == {
        "train",
        "validation",
    }


def test_execution_audit_distinguishes_import_from_test(tmp_path, monkeypatch):
    """A function passes the coverage audit only with a test context on its body.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    script = Path(__file__).resolve().parents[1] / "scripts/check_function_coverage.py"
    audit = runpy.run_path(str(script))["audit_functions"]
    region = {"executed_lines": [10], "summary": {"covered_lines": 1, "num_statements": 2}}
    report = {
        "files": {
            "cpatk/x.py": {"functions": {"f": region}, "contexts": {"10": ["", "suite.test_data"]}}
        }
    }
    out = tmp_path / "out.tsv"
    assert audit(report=report, output=out) == 0
    assert pd.read_table(out).loc[0, "test_contexts"] == "suite.test_data"
    report["files"]["scripts/y.py"] = {"functions": {"g": region}, "contexts": {"10": [""]}}
    assert audit(report=report, output=out) == 1
    assert set(pd.read_table(out)["module"]) == {"cpatk/x.py", "scripts/y.py"}
    report["files"]["cpatk/x.py"]["contexts"]["10"] = [""]
    src = tmp_path / "cov.json"
    src.write_text(json.dumps(report))
    monkeypatch.setattr(sys, "argv", ["audit", "--coverage-json", str(src), "--output", str(out)])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(script), run_name="__main__")
    assert stopped.value.code == 1
