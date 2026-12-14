"""Validate inference on small and partially annotated morphology experiments."""

import logging
import sys
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from cpatk import explainability, moa, visualisation
from cpatk import moa_advanced as advanced
from cpatk import neighbourhood_explain as local
from cpatk.cli import moa as command

LOG = logging.getLogger(__name__)
F = ["Cells_area", "Nuclei_area", "Cells_shape"]
X = pd.DataFrame(np.random.default_rng(7).normal(size=(12, 3)), columns=F)
Y = pd.Series(["a", "b"] * 6)
PROFILE = X.assign(drug=list("ABCDEFGHIJKL"))
ANNOT = PROFILE[["drug"]].assign(moa=Y)
EMBED = dict(embedding_table=PROFILE, id_column="drug", feature_columns=F)


@pytest.mark.parametrize(
    "update", [{"values": np.ones(3)}, {"values": np.ones((2, 3))}, {"subsample_fraction": 1.1}]
)
def test_bootstrap_requires_a_valid_population(update):
    """Reject single-axis data, tiny samples and impossible resampling fractions.

    Args:
        update: Override applied to the valid input arguments.

    Returns:
        None. Assertions check the expected behaviour.
    """
    with pytest.raises(ValueError):
        advanced.bootstrap_kmeans_stability(**{**dict(values=X.values, k_values=[2]), **update})


def test_oversized_clusters_and_invalid_shapes(tmp_path, monkeypatch):
    """Report unsupported cluster counts and retain valid stability measurements.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    with pytest.raises(ValueError):
        advanced.simple_kmeans_labels(values=np.ones(3), n_clusters=1)
    with pytest.raises(ValueError):
        advanced.simple_kmeans_labels(values=np.eye(2), n_clusters=3)
    with pytest.raises(ValueError):
        advanced.l2_normalise_matrix(values=np.ones(3))
    k, report = advanced.bootstrap_kmeans_stability(
        values=X.values, k_values=[1, 15], n_bootstraps=2
    )
    assert 2 <= k < len(X) and not report.status.eq("tested").any()
    _, table = advanced.bootstrap_kmeans_stability(values=X.values, k_values=[2, 3], n_bootstraps=2)
    assert advanced.plot_k_selection(table=table, output_path=tmp_path / "choices.png")
    with pytest.raises(ValueError, match="unique"):
        advanced.make_pseudo_anchors(table=PROFILE.iloc[:1], id_column="drug", feature_columns=F)
    for dep in ["scipy", "sklearn"]:
        monkeypatch.setattr(advanced, dep.upper() + "_IMPORT_ERROR", ImportError())
        with pytest.raises(ImportError, match="projection"):
            getattr(advanced, "require_" + dep + "_stack")(purpose="projection")


def test_identity_aggregation_and_missing_measurements():
    """Require a valid aggregation unit and impute missing values before normalisation.

    Returns:
        None. Assertions check the expected behaviour.
    """
    for module in [advanced, visualisation]:
        key = "table" if module is advanced else "data_frame"
        args = {key: PROFILE, "id_column": "drug", "feature_columns": F}
        for option in [{"id_column": "absent"}, {"feature_columns": []}, {"method": "mode"}]:
            with pytest.raises((KeyError, ValueError)):
                module.aggregate_profiles(**{**args, **option})
        result = module.aggregate_profiles(**args, method="mean")
        assert len(result[0] if module is advanced else result) == 12
    table = PROFILE.copy()
    table.loc[0, F[0]] = np.nan
    clean, *_ = advanced.prepare_embedding_matrix(table=table, id_column="drug", feature_columns=F)
    assert clean[F].notna().all().all()


def test_annotations_and_unlabelled_clusters():
    """Reject incomplete mappings, split multiple labels and bound purity thresholds.

    Returns:
        None. Assertions check the expected behaviour.
    """
    assert command._parse_k_values(value=" ") is None
    for bad in [ANNOT[["drug"]], ANNOT[["moa"]]]:
        with pytest.raises(KeyError):
            command._normalise_anchor_columns(anchors=bad, id_column="drug", moa_column="moa")
    with pytest.raises(KeyError):
        advanced.normalise_phenotype_label_table(
            label_table=X, id_column="drug", label_column="moa"
        )
    labels = advanced.normalise_phenotype_label_table(
        label_table=ANNOT.iloc[:1].assign(moa="A|B"),
        id_column="drug",
        label_column="moa",
        split_regex=r"\|",
    )
    assert len(labels) == 2
    anchors = ANNOT.assign(pseudo_moa=np.repeat(["c1", "c2"], 6))
    args = dict(
        anchors=anchors,
        clusters=pd.DataFrame({"pseudo_moa": ["c1", "c2"]}),
        label_table=ANNOT.iloc[:2],
        id_column="drug",
        label_column="moa",
    )
    for extra in [
        {"min_labelled_fraction": 2},
        {"min_dominant_fraction": -1},
        {"anchors": X},
        {"label_table": X},
    ]:
        with pytest.raises((KeyError, ValueError)):
            advanced.label_pseudo_anchor_clusters(**{**args, **extra})


def test_multiple_centroids_and_invalid_anchors(tmp_path):
    """Check aggregation over multiple centroids and exclude unsupported annotation choices.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    options = dict(**EMBED, anchors=ANNOT, moa_column="moa")
    for change in [{"embedding_table": X}, {"anchors": X}, {"centroid_method": "mode"}]:
        with pytest.raises((ValueError, KeyError)):
            advanced.build_moa_centroids(**{**options, **change})
    empty = advanced.anchor_permutation_test(**options, n_permutations=0)
    assert empty[0].empty
    centroids, _ = advanced.build_moa_centroids(**options, centroid_method="mean", n_subcentroids=2)
    assert len(centroids) == 4
    assert advanced.csls_scores(query=np.empty((0, 3)), centroids=X.values).shape == (0, 12)
    assert not advanced.plot_score_heatmap(
        score_matrix=X.iloc[:0], id_column="drug", output_path=tmp_path / "empty.png"
    )
    scores = np.array([[1.0, 2.0, 6.0, 4.0]])
    for how, want in [("mean", 3), ("median", 2)]:
        collapsed, order = advanced.collapse_centroid_scores_to_moa(
            scores=scores, centroid_table=pd.DataFrame({"moa": list("aaab")}), collapse=how
        )
        assert collapsed[0, order.index("a")] == want
    for extra in [{"centroid_table": X}, {"collapse": "minimum"}]:
        with pytest.raises((KeyError, ValueError)):
            advanced.collapse_centroid_scores_to_moa(
                **{**dict(scores=scores, centroid_table=centroids), **extra}
            )
    for extra in [{"centroid_table": X}, {"embedding_table": X}, {"score_method": "pearson"}]:
        with pytest.raises((KeyError, ValueError)):
            advanced.score_against_moa_centroids(**{**EMBED, "centroid_table": centroids, **extra})


def test_classification_rejects_misaligned_and_unobserved_classes():
    """Distinguish missing overlapping features from a class with too few training examples.

    Returns:
        None. Assertions check the expected behaviour.
    """
    for fn in [moa.calculate_class_centroids, moa.calculate_moa_separability]:
        with pytest.raises(ValueError):
            fn(features=X, labels=Y.iloc[:-1])
    for opts in [{"n_permutations": 0}, {"features": X.assign(missing=np.nan)}]:
        with pytest.raises(ValueError):
            moa.calculate_moa_separability(**{"features": X, "labels": Y, **opts})
    means, _ = moa.calculate_class_centroids(features=X, labels=Y, statistic="mean")
    np.testing.assert_allclose(means.loc["a", F], X[::2].mean())
    with pytest.raises(ValueError):
        moa.calculate_class_centroids(features=X, labels=Y, statistic="max")
    with pytest.raises(ValueError):
        moa.score_profiles_against_centroids(query_features=X, centroids=pd.DataFrame({"x": [2]}))
    with pytest.raises(ValueError):
        moa.classify_by_knn(
            train_features=X, train_labels=Y, query_features=pd.DataFrame({"x": [2]})
        )
    with pytest.raises((KeyError, ValueError)):
        moa.calculate_nearest_neighbour_moa_enrichment(neighbour_table=X, class_labels=Y)
    with pytest.raises((KeyError, ValueError)):
        moa.summarise_moa_predictions(predictions=X)
    result = moa.summarise_moa_predictions(
        predictions=ANNOT.assign(predicted_class=Y), group_columns=["moa"]
    )
    assert len(result) == 2
    assert moa._similarity_from_distance(distance=1.0, metric="euclidean") == 0.5


def test_local_query_selection_audit(tmp_path):
    """Verify query files, empty neighbourhoods, self-only hits and invalid feature tables.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    assert not local.benjamini_hochberg(p_values=[]).size
    source = tmp_path / "queries.tsv"
    with pytest.raises(FileNotFoundError):
        local.parse_query_ids(query_file=source)
    source.write_text("query_id\tnote\nB\tactive\nC\tcontrol\n")
    assert local.parse_query_ids(query_file=source, query_ids=["# hidden", "B"]) == ["B", "C"]
    for table in [ANNOT, ANNOT.assign(query_id="drug")]:
        with pytest.raises(ValueError):
            local.select_neighbour_ids(neighbour_table=table, query_id="drug")
    for table in [
        ANNOT.assign(query_id="drug"),
        pd.DataFrame({"query_id": ["drug"], "neighbour_id": ["drug"]}),
    ]:
        audit = local.audit_neighbour_selection(
            neighbour_table=table, query_id="drug", n_neighbours=5
        )
        assert len(audit) == 1 and audit.message.iloc[0]
    with pytest.raises(ValueError, match="numeric"):
        local.clean_numeric_feature_matrix(features=pd.DataFrame({"text": ["name"]}))
    for key in ["missing", "drug"]:
        with pytest.raises(ValueError):
            local.make_binary_neighbourhood_dataset(
                metadata=ANNOT, features=X, id_column=key, query_id="none", neighbour_ids=["absent"]
            )
        with pytest.raises(ValueError):
            local.calculate_query_background_statistics(
                metadata=ANNOT,
                features=X,
                id_column=key,
                query_id="A",
                background_column="moa",
                background_values=["unknown"],
            )
    assert not local.plot_signed_feature_statistics(
        stats_table=ANNOT, output_path_base=tmp_path / "missing"
    )
    assert local.group_importance_by_feature_family(importance_table=ANNOT).empty


def test_empty_feature_contrast_and_ks():
    """Verify simulation-free two-sample tests including a comparison with no controls.

    Returns:
        None. Assertions check the expected behaviour.
    """
    opts = dict(features=X, mask_a=Y == "a", mask_b=Y == "b", comparison_name="one")
    with pytest.raises(ValueError, match="test"):
        local.calculate_two_sample_feature_statistics(**opts, test="unsupported")
    ks = local.calculate_two_sample_feature_statistics(**opts, test="ks")
    assert ks.p_value.between(0, 1).all()
    no_controls = local.calculate_two_sample_feature_statistics(
        **{**opts, "mask_b": Y == "unknown"}
    )
    assert no_controls.p_value.eq(1).all() and no_controls.median_group_b.isna().all()


def test_shap_axis_and_label_identity():
    """Verify class-specific explanations for both standard three-dimensional output orders.

    Returns:
        None. Assertions check the expected behaviour.
    """
    values = np.array([np.zeros((4, 3)), np.ones((4, 3))])
    for source in [list(values), np.moveaxis(values, 0, 1), np.moveaxis(values, 0, 2)]:
        out = local._normalise_shap_values(shap_raw=source, n_features=3)
        np.testing.assert_array_equal(out, np.ones((4, 3)))
    first = local._normalise_shap_values(shap_raw=[values[0]], n_features=3)
    assert not first.any()
    for shape in [(2, 2, 2), (5,)]:
        with pytest.raises(ValueError):
            local._normalise_shap_values(shap_raw=np.zeros(shape), n_features=3)
        with pytest.raises(ValueError):
            explainability._shap_values_to_tables(shap_values=np.zeros(shape), feature_names=F)
    global_, by_class = explainability._shap_values_to_tables(
        shap_values=np.moveaxis(values, 0, 1), feature_names=F, class_names=["ref", "drug"]
    )
    assert global_.mean_absolute_shap.eq(0.5).all() and set(by_class.class_name) == {"ref", "drug"}
    with pytest.raises(ValueError):
        local.calculate_neighbourhood_shap(x=X, y=pd.Series([1] * 12), query_id="A")


@pytest.mark.parametrize("count", [24, 32])
def test_real_shap_with_bounded_sample(count):
    """Fit both linear and tree explainers on a bounded, reproducible example.

    Args:
        count: Number of profiles in the fitted example.

    Returns:
        None. Assertions check the expected behaviour.
    """
    pytest.importorskip("shap")
    x = pd.DataFrame(np.random.default_rng(8).normal(size=(count, 3)), columns=F)
    y = pd.Series(np.arange(count) % 2)
    result = local.calculate_neighbourhood_shap(
        x=x, y=y, query_id="A", max_background=12, max_explain=6, n_top_features=2, logger=LOG
    )
    assert result["shap_array"].shape == (6, 3), result["status"].to_dict()
    assert len(result["top_features"]) == 2


def test_missing_optional_shap_is_reported(monkeypatch):
    """Return an explicit status and empty feature evidence when the explainer cannot import.

    Args:
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    monkeypatch.setitem(sys.modules, "shap", None)
    result = local.calculate_neighbourhood_shap(
        x=pd.concat([X, X], ignore_index=True), y=pd.Series([0, 1] * 12), query_id="A"
    )
    assert result["top_features"].empty and not result["status"].empty


def test_projection_interfaces_without_manifold_dependencies(monkeypatch, tmp_path):
    """Use fixed coordinates to isolate input order, plotting and small-sample guardrails.

    Args:
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    coordinates = X.values[:, :2].copy()
    for module, cls, fn in [
        ("phate", "PHATE", visualisation.calculate_phate),
        ("umap", "UMAP", visualisation.calculate_umap),
    ]:
        backend = MagicMock()
        getattr(backend, cls).return_value.fit_transform.return_value = coordinates
        monkeypatch.setitem(sys.modules, module, backend)
        with pytest.raises(ValueError, match="three"):
            fn(features=X.iloc[:2])
    source = tmp_path / "features.tsv"
    X.assign(line=Y).to_csv(source, sep="\t", index=False)
    result = visualisation.run_visualisation_workflow(
        input_table=source,
        output_dir=tmp_path / "map",
        colour_columns=["line"],
        metadata_columns=["line"],
        make_pca=False,
        make_heatmap=False,
        make_topology=False,
        make_phate=True,
        logger=LOG,
    )
    for key in ["umap_coordinates", "phate_coordinates"]:
        frame = pd.read_table(result[key])
        np.testing.assert_allclose(frame.filter(regex=r"(UMAP|PHATE)[12]").to_numpy(), coordinates)
    centroid, _ = advanced.build_moa_centroids(**EMBED, anchors=ANNOT, moa_column="moa")
    args = dict(**EMBED, centroid_table=centroid)
    sys.modules["umap"].UMAP.return_value.fit_transform.return_value = np.zeros((14, 2))
    profiles, centres, combined = advanced.project_embedding_with_centroids(**args, method="umap")
    assert len(combined) == 14 and len(profiles) == 12 and len(centres) == 2
    with pytest.raises(ValueError):
        advanced.project_embedding_with_centroids(**args, method="tsne")
    monkeypatch.setitem(sys.modules, "umap", None)
    with pytest.raises(ImportError):
        advanced.project_embedding_with_centroids(**args, method="umap")


def test_small_plotting_and_clustering_inputs(tmp_path):
    """Check single-row matrices, cosine zeros, invalid modes and feature restrictions.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    assert visualisation.is_metadata_like(column="test_metadata")
    assert visualisation.is_metadata_like(column="Metadata_Plate")
    assert len(visualisation.select_feature_columns(data_frame=X, latent_prefix="Cells")) == 2
    with pytest.raises(ValueError):
        visualisation.zscore_matrix(matrix=X, mode="bad")
    assert visualisation.clustered_order(matrix=X.iloc[:1], axis=0) == ([0], None)
    order, _ = visualisation.clustered_order(matrix=X * 0, axis=0, linkage_method="ward")
    assert sorted(order) == list(range(12))
    with pytest.raises(ValueError):
        visualisation.build_knn_topology(
            features=X.iloc[:1], metadata=ANNOT.iloc[:1], id_column="drug", colour_column="moa"
        )
    nodes, edges, _ = visualisation.build_knn_topology(
        features=X, metadata=ANNOT, id_column=None, colour_column="moa", n_neighbours=2
    )
    assert len(nodes) == 12 and len(edges) > 0
    with pytest.raises(ValueError):
        visualisation.calculate_pca(features=X, n_components=0)
