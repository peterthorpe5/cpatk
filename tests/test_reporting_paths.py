"""Validate diagnostic visualisations with valid, degenerate and unavailable source data."""

import logging
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from cpatk import diagnostics, merging, moa_advanced, neighbour_analysis
from cpatk import neighbourhood_explain as local
from cpatk.cli import clipn, explain

LOG = logging.getLogger(__name__)


def test_projection_and_matrix_status():
    """Identify missing PCA results, non-finite data and degenerate profile norms.

    Returns:
        None. Assertions check the expected behaviour.
    """
    with pytest.raises(ValueError, match="threshold"):
        diagnostics.diagnose_pca_dominance(explained_variance=pd.DataFrame(), dominance_threshold=2)
    with pytest.raises(ValueError, match="ratio"):
        diagnostics.diagnose_pca_dominance(explained_variance=pd.DataFrame({"PC": [1]}))
    empty = diagnostics.diagnose_pca_dominance(explained_variance=pd.DataFrame())
    assert empty.diagnostic.iloc[0] == "missing_pca_variance"
    for vals in [[np.nan] * 3, [0.0] * 3, [0.0, 0.0, 1.0]]:
        summary = diagnostics.summarise_matrix_extremes(
            stage="input", features=pd.DataFrame({"a": vals})
        )
        assert len(summary) == 1 and summary.n_nonfinite.iloc[0] == np.isnan(vals).sum()


def test_report_detects_native_and_unknown_table_formats(tmp_path):
    """Discover column headers without treating unsupported formats as delimited tables.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    data = pd.DataFrame({"ImageNumber": [1], "x": [2]})
    path = tmp_path / "features.xlsx"
    data.to_excel(path, index=False)
    assert merging.read_table_columns(path=path) == list(data)
    with pytest.raises(ValueError, match="Unsupported"):
        merging.read_table_columns(path=tmp_path / "bad.raw")
    for cols, kind in [
        (["ImageNumber"], "image"),
        (["Cells_AreaShape_Area"], "profile"),
        (["unrecognised"], "unknown"),
    ]:
        assert merging.infer_table_role(file_name="test.tsv", columns=cols)[0] == kind
    assert (
        merging.infer_table_role(file_name="metadata.tsv", columns=["Metadata_Well", "cpd_id"])[0]
        == "metadata"
    )
    pytest.importorskip("pyarrow")
    path = tmp_path / "source.parquet"
    data.to_parquet(path, index=False)
    assert merging.read_table_columns(path=path) == list(data)


def test_manifest_and_duplicate_paths_are_resolved_relative_to_input(tmp_path):
    """Resolve a manifest beside its files and keep empty or missing queries out of controls.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    path = tmp_path / "studies.tsv"
    path.write_text("dataset\tpath\nalpha\ta.tsv\nbeta\tb.tsv\n")
    (tmp_path / "a.tsv").touch()
    result = clipn._dataset_paths_from_args(args=SimpleNamespace(datasets_csv=path), logger=LOG)
    assert result["alpha"] == tmp_path / "a.tsv" and result["beta"].name == "b.tsv"
    for table in [pd.DataFrame(), pd.DataFrame({"id": ["A"], "type": ["vehicle"]})]:
        assert not explain._query_matches_background(
            query_id="absent",
            metadata=table,
            id_column="id",
            background_column="type",
            background_values=["vehicle"],
        )


def test_neighbour_distance_and_rank_audits(tmp_path):
    """Preserve unordered distances, self-removal, numerical rank order and absent-query status.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    source = tmp_path / "neighbours.tsv"
    table = pd.DataFrame(
        {"query_id": ["a"] * 3, "neighbour_id": ["b", "c", "a"], "distance": [0.5, 0.3, 0.0]}
    )
    table.assign(rank=[2, 1, 0]).drop(columns="distance").to_csv(source, sep="\t", index=False)
    _, order, distance, _ = neighbour_analysis.load_neighbour_table(path=source)
    assert order["a"] == ["c", "b"] and distance["a"] is None
    wide = pd.DataFrame({"id": ["a"], "NN10": ["d"], "NN2": ["c"], "NN1": ["b"], "NNother": ["a"]})
    wide.to_csv(source, sep="\t", index=False)
    assert neighbour_analysis.load_neighbour_table(path=source)[1]["a"] == ["b", "c", "d"]
    for compound in ["a", "unknown"]:
        _, plots = neighbour_analysis.plot_top_neighbours(
            neighbours=table,
            compound_id=compound,
            output_path_base=tmp_path / compound,
            use_similarity=False,
        )
        assert bool(plots) == (compound == "a")
    shared = pd.DataFrame(
        {"first_similarity": [0.3, 0.5, 0.2, 0.1], "second_similarity": [0.2, 0.9, 0.4, 0.3]}
    )
    assert neighbour_analysis.plot_shared_neighbours(
        shared=shared,
        first_compound="A",
        second_compound="B",
        output_path_base=tmp_path / "density",
    )


def test_scatter_projection_is_editable_as_data(tmp_path):
    """Retain compound and centroid rows in the same coordinate frame and write static output.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    table = pd.DataFrame({"id": list("abcd"), "x": [1.0, 3.0, 2.0, 5.0], "y": [3.0, 1.0, 2.0, 9.0]})
    centroids = pd.DataFrame({"centroid_id": ["mean"], "moa": ["a"], "x": [2.0], "y": [1.0]})
    compounds, centres, all_rows = moa_advanced.project_embedding_with_centroids(
        embedding_table=table, centroid_table=centroids, id_column="id", feature_columns=["x", "y"]
    )
    assert len(all_rows) == 5
    plots = moa_advanced.plot_projection(
        compound_coords=compounds,
        centroid_coords=centres,
        id_column="id",
        method="pca",
        interactive=True,
        output_path=tmp_path / "projection.png",
    )
    assert {".png", ".svg"} <= {p.suffix for p in plots}
    assert all(p.stat().st_size for p in plots)


def test_failed_explainer_and_plotting_do_not_fabricate_results(tmp_path, monkeypatch, caplog):
    """Isolate optional library errors and retain their diagnostic messages.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.
        caplog: Log records captured during the test.

    Returns:
        None. Assertions check the expected behaviour.
    """
    backend = MagicMock()
    backend.Explainer.side_effect = RuntimeError("unavailable explainer")
    backend.LinearExplainer.side_effect = ValueError("unsupported")
    backend.summary_plot.side_effect = ValueError("unsupported summary")
    backend.plots.bar.side_effect = ValueError("unsupported bars")
    backend.plots.beeswarm.side_effect = ValueError("unsupported swarm")
    backend.dependence_plot.side_effect = ValueError("unsupported dependence")
    monkeypatch.setitem(sys.modules, "shap", backend)
    x = pd.DataFrame(np.random.default_rng(4).normal(size=(24, 3)), columns=["x", "y", "z"])
    result = local.calculate_neighbourhood_shap(
        x=x, y=pd.Series([0, 1] * 12), query_id="A", logger=LOG
    )
    assert result["top_features"].empty and "unavailable explainer" in result["status"].to_string()
    import matplotlib.pyplot as plt

    try:
        local.plot_shap_outputs(
            shap_array=x.values,
            explained_x=x,
            top_features=pd.DataFrame({"feature": ["x", "unknown"]}),
            output_path_base=tmp_path / "broken",
            logger=LOG,
        )
        assert "unsupported summary" in caplog.text
    finally:
        plt.close("all")
