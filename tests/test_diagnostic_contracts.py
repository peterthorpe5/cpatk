"""Check adapter failures, configuration validation and sparse replicate diagnostics."""

import json
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from cpatk import clipn_adapter as adapter
from cpatk import contrastive, diagnostics, project
from cpatk import reproducibility as rep
from cpatk.cli import clipn, report

X = pd.DataFrame({"x": [1.0, 2.0, 4.0, 7.0], "y": [2.0, 1.0, 8.0, 6.0]})
CFG = adapter.LatentAdapterConfig
LOG = logging.getLogger(__name__)


@pytest.mark.parametrize(
    "option,bad,reason",
    [
        ("title", " ", "non-empty"),
        ("exclude_labels", ["x", "x"], "distinct"),
        ("image_keys", [], "ImageNumber"),
        ("sources", {}, "one source"),
        ("sources", {"../bad": "."}, "Invalid source"),
        ("sources", {"A": "missing"}, "Missing source"),
        ("sources", {"A": ".", "B": "."}, "distinct export"),
        ("metadata", "not-found.tsv", "Missing plate map"),
    ],
)
def test_malformed_project_never_starts(tmp_path, option, bad, reason):
    """Reject ambiguous key lists and invalid source paths before creating results.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        option: Name of the configuration option under test.
        bad: Invalid value supplied for the parameter under test.
        reason: Diagnostic phrase expected for this invalid case.

    Returns:
        None. Assertions check the expected behaviour.
    """
    config = dict(
        title="A",
        metadata="meta.tsv",
        label="drug",
        block="plate",
        sources={"A": "."},
        exclude_labels=["ref"],
        image_keys=["ImageNumber"],
    )
    config[option] = bad
    path = tmp_path / "project.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=reason):
        project.load_project(path=path)


def test_named_file_options_and_supervision_exclusions(tmp_path):
    """Preserve the order of explicit exclusions, de-duplicate values and reject name collisions.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    source = tmp_path / "exclusions.tsv"
    source.write_text("# reference\nvehicle\nblank\n")
    inputs = dict(inline_values="vehicle,empty", file_path=str(source))
    assert clipn.parse_native_ignore_values(**inputs, train_on_all=False) == [
        "vehicle",
        "empty",
        "blank",
    ]
    assert clipn.parse_native_ignore_values(**inputs, train_on_all=True) == []
    assert report.parse_named_paths(values=["a=x.tsv", "b.tsv"]) == {
        "a": Path("x.tsv"),
        "b": Path("b.tsv"),
    }
    for invalid in [["a=one", "a=two"], ["=empty"], ["name="]]:
        with pytest.raises(ValueError):
            report.parse_named_paths(values=invalid)
    with pytest.raises(ValueError):
        clipn.parse_named_datasets(values=["bad"])
    assert clipn.parse_int_list(value="2,4,8") == [2, 4, 8]
    with pytest.raises(ValueError, match="required"):
        adapter.read_datasets_manifest(path=source)


def test_adapter_alignment_requires_shared_measurements():
    """Keep absent features separate from zeros and preserve missing-label information.

    Returns:
        None. Assertions check the expected behaviour.
    """
    for inputs in [{}, {"A": X, "B": X.rename(columns={"x": "s", "y": "t"})}]:
        with pytest.raises(ValueError):
            adapter.align_dataset_features(datasets=inputs, feature_columns=["x", "y"])
        status = adapter.run_clipn_adapter(datasets=inputs, config=CFG(feature_columns=["x", "y"]))
        assert not status["clipn_status"].available.iloc[0]
    for col in ["id", "x"]:
        table = X.assign(id="constant")
        with pytest.raises(ValueError):
            adapter.split_single_dataset_by_group(
                data_frame=table, group_column="id" if col == "id" else "unknown"
            )
    labels, encoder, _ = adapter.encode_labels_for_clipn(datasets={"A": X}, config=CFG())
    assert set(encoder.classes_) == {"unknown"}
    data = dict(cleaned={"A": X}, labels=labels)
    values, _, order = adapter._build_indexed_arrays(**data, reference_names=["A"])
    assert order == {0: "A"} and len(values[0]) == len(X)
    with pytest.raises(ValueError, match="reference_names"):
        adapter._build_indexed_arrays(**data, reference_names=["other"])
    assert adapter._loss_to_float_list(loss=None) == []
    assert adapter._loss_to_float_list(loss=["bad", "1.2"]) == [1.2]
    assert adapter._loss_to_float_list(loss=object()) == []


def test_adapter_cleaning_thresholds_and_failed_sources():
    """Do not silently proceed when one or all sources lose every usable profile.

    Returns:
        None. Assertions check the expected behaviour.
    """
    for tables, settings, reason in [
        ({"a": X * 0}, {}, "features"),
        (
            {"a": X.assign(x=[1.0, np.nan, np.nan, 1.0], y=[np.nan, 1.0, 2.0, np.nan])},
            {
                "max_feature_missing_fraction": 0.6,
                "max_sample_missing_fraction": 0.1,
                "remove_all_zero_features": False,
            },
            "samples",
        ),
        (
            {"a": X.assign(x=[1.0, 0.0, 1.0, 0.0], y=[0.0, 2.0, 0.0, 1.0])},
            {"drop_rows_with_any_zero": True, "scaling_method": "none"},
            "zero filtering",
        ),
        ({"a": X, "b": X * 0}, {}, "datasets"),
        ({"a": X}, {"imputation_method": "bad"}, "imputation"),
    ]:
        with pytest.raises(ValueError, match=reason):
            adapter.clean_impute_and_scale_aligned(
                aligned=tables, metadata=tables, config=CFG(**settings), logger=LOG
            )
    for mode in ["knn", "none"]:
        table = X.copy()
        table.loc[0, "x"] = 1e15
        results, _ = adapter.clean_impute_and_scale_aligned(
            aligned={"S": table},
            metadata={"S": table},
            config=CFG(scaling_method="none", imputation_method=mode),
            logger=LOG,
        )
        assert pd.isna(results["S"].iloc[0, 0]) == (mode == "none")
    for policy in ["error", "bad"]:
        with pytest.raises(ValueError):
            adapter.apply_clipn_zero_policy(
                table=X * 0, feature_cols=["x"], config=CFG(zero_policy=policy)
            )
    table, _, audit = adapter.apply_clipn_zero_policy(table=X, feature_cols=[], config=CFG())
    assert table.equals(X) and "n_features_checked" in set(audit["item"])


def test_missing_training_evidence_and_model_alerts(tmp_path):
    """Distinguish poor retrieval, technical structure and a small enriched effect.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    assert not adapter.diagnose_feature_alignment_quality(feature_summary=X.iloc[:0]).empty
    for fold, expected in [
        (1.0, "low_same_id_retrieval"),
        (3.1, "low_absolute_but_enriched_same_id_retrieval"),
    ]:
        stats = {
            "nearest_neighbour_same_id_rate": 0.1,
            "same_id_retrieval_fold_over_random": fold,
            "nearest_neighbour_same_label_rate": 0.2,
            "same_dataset_neighbour_rate": 0.9,
            "silhouette_Dataset": 0.7,
            "silhouette_cpd_type": 0.2,
        }
        result = adapter.diagnose_latent_space_quality(
            diagnostic_summary=pd.DataFrame({"metric": stats.keys(), "value": stats.values()}),
            config=CFG(),
            backend_module="native",
        )
        assert expected in set(result.diagnostic) and len(result) == 4
    empty = adapter.diagnose_latent_space_quality(
        diagnostic_summary=pd.DataFrame(), config=CFG(), backend_module="native"
    )
    assert empty.diagnostic.tolist() == ["no_latent_diagnostics"]
    for data, reason in [
        (X, "no_standard_loss_column"),
        (
            pd.DataFrame(
                {"loss": [0.0, 0.0], "train_loss": [np.nan, np.nan], "monitor_loss": [0.0, 1.0]}
            ),
            "loss_all_zero",
        ),
    ]:
        alerts = adapter.diagnose_training_curve(loss_table=data, backend_module="external")
        assert reason in set(alerts.diagnostic)
    assert (
        "Insufficient"
        in adapter.calculate_latent_diagnostics(latent_table=X, config=CFG())[
            "latent_diagnostic_status"
        ].message.iloc[0]
    )
    assert not adapter.write_latent_plots(latent_table=X, config=CFG(), output_dir=tmp_path)
    status, neighbours = adapter.calculate_compound_holdout_embedding_metrics(
        latent_table=X, holdout_values=["A"], holdout_column="drug", label_column="class"
    )
    assert not status.empty and neighbours.empty
    assert np.isnan(adapter._safe_boolean_rate(values=None))
    assert adapter._first_present_column(table=X, candidates=["z"]) is None
    with pytest.raises(ValueError, match="n_holdout"):
        adapter.select_unique_holdout_groups(
            eligible_groups=["a"], n_holdout=1, repeat_index=2, base_seed=1
        )
    choice = adapter.select_unique_holdout_groups(
        eligible_groups=["a", "b"],
        n_holdout=1,
        repeat_index=2,
        base_seed=1,
        previous_selections={("a",), ("b",)},
        max_attempts=1,
    )
    assert len(choice) == 1 and choice[0] in ("a", "b")


def test_legacy_output_links_never_overwrite_results(tmp_path):
    """Cover missing files, cross-device linking and a filesystem without link support.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    opts = dict(
        output_dir=tmp_path, output_tables={"new": X}, aliases={"old": X, "unknown": X.copy()}
    )
    adapter._create_legacy_output_links(**opts)
    assert not list(tmp_path.iterdir())
    for name in ["new.tsv", "new_report.html", "new_summary.xlsx"]:
        (tmp_path / name).write_bytes(b"preserve")
    with patch("os.link", side_effect=OSError):
        with patch.object(Path, "symlink_to", side_effect=OSError):
            adapter._create_legacy_output_links(**opts)
            assert not (tmp_path / "old.tsv").exists()
        adapter._create_legacy_output_links(**opts)
    assert (tmp_path / "old.tsv").read_bytes() == b"preserve"
    adapter._create_legacy_output_links(**opts)
    assert (tmp_path / "clipn_report.html").read_bytes() == b"preserve"


def test_optional_backend_resolution_and_chunking(monkeypatch):
    """Resolve explicitly named classes and preserve empty batches during batched inference.

    Args:
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    assert (
        adapter._resolve_backend_class(config=CFG(backend_module="pandas", model_class="Series"))
        is pd.Series
    )
    with pytest.raises(ValueError, match="CLIPn"):
        adapter._resolve_backend_class(config=CFG(backend_module="math"))
    model = MagicMock()
    model.model.eval.side_effect = RuntimeError()
    adapter._safe_model_eval(model=model)
    model.eval.assert_called_once()
    model.predict.side_effect = lambda part: part
    out = adapter._predict_clipn_model(
        model=model,
        data_dict={1: X.values, 2: np.empty((0, 2))},
        predict_method="predict",
        chunk_rows=2,
        logger=LOG,
    )
    assert out[2].shape == (0, 0) and model.predict.call_count == 2
    np.testing.assert_array_equal(out[1], X.values)
    monkeypatch.setattr(adapter, "SKLEARN_IMPORT_ERROR", ImportError("absent"))
    with pytest.raises(ImportError, match="audit"):
        adapter.require_sklearn_stack(purpose="audit")


def test_failed_gpu_inspection_does_not_block_cpu(monkeypatch):
    """Treat device enumeration errors as unavailable GPU metadata.

    Args:
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "device_count", MagicMock(side_effect=RuntimeError("offline")))
    record = contrastive.get_native_contrastive_status().iloc[0]
    assert record.torch_cuda_device_names == "unavailable" and not record.torch_cuda_available


def test_replicate_boundaries_and_sampling():
    """Validate pair indices, pair budgets and the denominator of sampled correlations.

    Returns:
        None. Assertions check the expected behaviour.
    """
    for n, index in [(1, 0), (2, 1), (3, -1)]:
        with pytest.raises(ValueError):
            rep._linear_pair_to_indices(n_items=n, pair_index=index)
    args = dict(
        features=X,
        metadata=pd.DataFrame({"id": ["a", "a", "a", "b"]}),
        replicate_group_columns=["id"],
    )
    for extra in [
        {"method": "euclidean"},
        {"max_pairs_per_group": 0},
        {"replicate_group_columns": ["missing"]},
    ]:
        with pytest.raises(ValueError):
            rep.calculate_replicate_correlations(**{**args, **extra})
    pairs = rep.calculate_replicate_correlations(**args, max_pairs_per_group=1, logger=LOG)
    assert len(pairs) == 1
    result = rep.summarise_replicate_correlations(replicate_correlations=pairs)
    assert result.n_pairs.tolist() == [1]
    assert rep.summarise_replicate_correlations(replicate_correlations=pd.DataFrame()).empty
    with pytest.raises(ValueError):
        rep.calculate_replicate_group_audit(metadata=X, replicate_group_columns=["absent"])


def test_invalid_stability_and_scale_arguments():
    """Prevent unstable resampling and misleading scale summaries from incomplete inputs.

    Returns:
        None. Assertions check the expected behaviour.
    """
    for frame in [X.iloc[:0], X.assign(x=np.nan), X.iloc[:1]]:
        with pytest.raises(ValueError):
            rep._validate_non_empty_numeric_features(features=frame)
    for fn, settings in [
        (rep.bootstrap_cluster_stability, {"sample_fraction": 0}),
        (rep.consensus_clustering, {"sample_fraction": 1.1}),
        (rep.consensus_clustering, {"n_clusters": 5}),
        (rep.consensus_clustering, {"n_bootstraps": 0}),
    ]:
        with pytest.raises(ValueError):
            fn(features=X, **{"n_clusters": 2, **settings})
    with pytest.raises(ValueError):
        rep.bootstrap_neighbour_stability(features=X, feature_fraction=0)
    for update in [
        {"features": None},
        {"stage": " "},
        {"warning_abs_value": 0},
        {"warning_profile_norm_ratio": 0},
    ]:
        with pytest.raises((ValueError, TypeError)):
            diagnostics.summarise_matrix_extremes(**{"features": X, "stage": "check", **update})
    report = diagnostics.summarise_matrix_extremes(
        features=X.assign(x=np.nan),
        stage="qc",
        warning_abs_value=0.5,
        warning_profile_norm_ratio=0.2,
        logger=LOG,
    )
    assert report.status.iloc[0] == "warning"
