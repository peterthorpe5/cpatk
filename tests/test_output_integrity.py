"""Test reporting, table exchange, workflow utilities and interpretation of incomplete data."""

import gzip
import logging
import sys

import numpy as np
import pandas as pd
import pytest

from cpatk import io, metadata, ml, plotting, profile_combining, reporting, strategy_selection
from cpatk import workflow_support as flow
from cpatk.cli import preprocess, report

TABLE = pd.DataFrame({"x": [1.0, 4.0, 2.0, 3.0], "y": [2.0, 5.0, 3.0, 6.0]})
LOG = logging.getLogger(__name__)


def test_plot_contracts_without_measurements(tmp_path):
    """Distinguish invalid mandatory plot columns from unavailable optional figures.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    for name, options in [
        ("feature_importance", dict(importance_table=TABLE, value_column="weight")),
        ("confusion_matrix", dict(confusion_table=TABLE)),
        ("missingness_histogram", dict(qc_table=TABLE, missing_column="missing", title="Missing")),
        ("feature_variance_histogram", dict(feature_qc=TABLE)),
        ("feature_qc_status", dict(feature_qc=TABLE)),
        ("preprocessing_retention", dict(summary=TABLE)),
        ("feature_family_summary", dict(feature_family_summary=TABLE)),
    ]:
        with pytest.raises(ValueError):
            getattr(plotting, "plot_" + name)(output_path_base=tmp_path / name, **options)
    for name, options in [
        ("all_zero_row_summary", dict(all_zero_row_report=TABLE)),
        ("feature_family_summary", dict(feature_family_summary=TABLE.iloc[:0])),
        ("column_role_summary", dict(column_role_report=TABLE)),
        ("imputation_missingness_top_features", dict(imputation_report=TABLE)),
        ("model_summary", dict(summary=TABLE, metric_column="unknown")),
        ("prediction_confidence", dict(predictions=TABLE, confidence_column="unknown")),
        ("prediction_confidence", dict(predictions=TABLE.assign(c=np.nan), confidence_column="c")),
    ]:
        assert not getattr(plotting, "plot_" + name)(output_path_base=tmp_path / name, **options)
    assert not list(tmp_path.iterdir())
    paths = plotting.plot_correlation_filter_summary(
        correlation_report=pd.DataFrame({"correlation": [0.95, 0.99]}),
        output_path_base=tmp_path / "plot",
    )
    assert paths and all(path.stat().st_size > 0 for path in paths)


def test_output_discovery_and_report_command(tmp_path, monkeypatch):
    """Discover figures once, exclude hidden assets and preserve the source table link.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    source = tmp_path / "measurements.tsv"
    TABLE.to_csv(source, sep="\t", index=False)
    out = tmp_path / "out.html"
    out.write_text("old")
    plot = tmp_path / "map.svg"
    plot.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="9" height="9"></svg>')
    (tmp_path / "report_assets").mkdir()
    for item in [tmp_path / ".ignore.svg", tmp_path / "report_assets" / "copy.svg"]:
        item.write_text(plot.read_text())
    assert not reporting.discover_plot_paths(root_dir=tmp_path / "absent")
    assert reporting.discover_plot_paths(root_dir=tmp_path, output_html=out) == [plot]
    assert reporting.discover_plot_paths(root_dir=tmp_path, max_plots=1) == [plot]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cpatk-report",
            "--table",
            str(source),
            "--output_html",
            str(out),
            "--plot",
            str(plot),
            "--plot",
            str(plot),
            "--export_method_guide",
        ],
    )
    report.main()
    assert "measurements.tsv" in out.read_text() and (tmp_path / "method_guides").exists()


def test_excel_export_and_unknown_format(tmp_path):
    """Read back a tabular workbook and surface a specific error on unsupported file types.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    book = io.write_table(data_frame=TABLE, path=tmp_path / "test.xlsx")
    result = io.read_table(path=book, sheet_name="Sheet1", logger=LOG)
    pd.testing.assert_frame_equal(TABLE, result, check_dtype=False)
    io.write_excel_workbook(
        tables={"sample": TABLE}, path=tmp_path / "brief.xlsx", logger=LOG, max_preview_rows=1
    )
    with pytest.raises(ValueError, match="Unsupported"):
        io.write_table(data_frame=TABLE, path=tmp_path / "raw.dat")


def test_malformed_and_duplicate_metadata_fields():
    """Keep colliding headings distinct and preserve unknown well components.

    Returns:
        None. Assertions check the expected behaviour.
    """
    data = TABLE.set_axis(["a", "a"], axis=1)
    result, _ = metadata.normalise_column_names(data_frame=data)
    assert list(result.columns) == ["a", "a__duplicate_1"]
    for fn in [
        metadata.canonicalise_well_value,
        metadata.canonicalise_row_value,
        metadata.canonicalise_column_value,
    ]:
        assert pd.isna(fn(value=None))
    assert metadata.canonicalise_well_value(value="plate one") == "plate one"
    data = pd.DataFrame({"Metadata_Row": ["B", None, "C"], "Metadata_Column": [1, 2, "unknown"]})
    derived, _ = metadata.derive_well_from_row_column(data_frame=data)
    assert pd.isna(derived.Metadata_Well.iloc[1])
    clean, _ = metadata.drop_unnamed_index_columns(
        data_frame=TABLE.assign(**{"Unnamed: 0": range(4)}), logger=LOG
    )
    assert "Unnamed: 0" not in clean


def test_profile_combination_ambiguity():
    """Reject ambiguous source labels, empty inputs and a non-existent join policy.

    Returns:
        None. Assertions check the expected behaviour.
    """
    pc = profile_combining
    for inputs in [
        dict(profile_tables=[TABLE]),
        dict(profile_tables=[TABLE, TABLE], source_labels=["one"]),
    ]:
        with pytest.raises(ValueError):
            pc.combine_profile_tables(**inputs)
    with pytest.raises(ValueError):
        pc._select_columns_for_combination(tables=[TABLE], feature_join="left", key_columns=[])
    assert pc._count_duplicate_key_rows(data_frame=TABLE, key_columns=[]) == (0, 0)
    assert (
        "skipped"
        in pc.check_combined_key_uniqueness(data_frame=TABLE, key_columns=[]).status.iloc[0]
    )
    dup = TABLE.assign(id="same")
    with pytest.raises(ValueError, match="duplicate_policy"):
        pc.check_combined_key_uniqueness(
            data_frame=dup, key_columns=["id"], duplicate_policy="drop"
        )
    for frame in [pd.DataFrame(), pd.DataFrame({"is_unique": [False], "key_columns": ["id"]})]:
        assert "No unique" in pc._format_unique_key_suggestions(candidate_report=frame)
    data = TABLE.assign(**{pc.COMBINE_SOURCE_COLUMN: "old"})
    result, _, _ = pc._prepare_profile_table(data_frame=data, source_label="new")
    assert result[pc.COMBINE_SOURCE_COLUMN + "__input"].eq("old").all()


def test_reject_unsupported_supervised_models():
    """Check classifier dispatch, minimum label support and common feature requirements.

    Returns:
        None. Assertions check the expected behaviour.
    """
    for name in [
        "random_forest",
        "extra_trees",
        "knn",
        "logistic_regression",
        "gradient_boosting",
        "linear_svm",
    ]:
        assert hasattr(ml.build_classifier(model_name=name, calibrate=False), "predict")
    assert hasattr(ml.build_classifier(model_name="linear_svm", calibrate=True), "predict_proba")
    with pytest.raises(ValueError, match="Unsupported"):
        ml.build_classifier(model_name="unrecognised")
    labels = pd.Series(["x"] * len(TABLE))
    with pytest.raises(ValueError):
        ml.cross_validate_classifier(features=TABLE, labels=labels)
    with pytest.raises(ValueError):
        ml.train_predict_classifier(
            train_features=TABLE,
            train_labels=labels,
            query_features=TABLE.rename(columns={"x": "a", "y": "b"}),
        )


def test_control_status_is_conservative():
    """Summarise ambiguous controls independently of a measured failure.

    Returns:
        None. Assertions check the expected behaviour.
    """
    for value, expected in [
        (None, "not_reported"),
        ("missing", "review"),
        ("partial", "mixed"),
        ("ok", "ok"),
    ]:
        assert (
            strategy_selection._control_status(table=pd.DataFrame({"status": [value]})) == expected
        )
    assert np.isnan(strategy_selection._to_float(value="absent"))
    assert np.isnan(
        strategy_selection._summary_value(
            summary=pd.DataFrame({"item": ["x"], "value": [1]}), item="y"
        )
    )


def test_shell_workflow_outputs_and_unsafe_source_names(tmp_path, monkeypatch):
    """Validate preview boundaries and require a one-to-one mapping to output names.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    path = tmp_path / "sample.tsv.gz"
    dest = tmp_path / "preview.tsv"
    TABLE.to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="positive"):
        flow.preview_gzip(source=path, target=dest, lines=0)
    base = ["cpatk", "--source", str(path), "--action"]
    monkeypatch.setattr(sys, "argv", base + ["preview"])
    with pytest.raises(SystemExit) as exc:
        flow.main()
    assert exc.value.code == 2
    monkeypatch.setattr(sys, "argv", base + ["preview", "--target", str(dest), "--lines", "2"])
    flow.main()
    with gzip.open(path, "rt") as handle:
        assert dest.read_text().splitlines() == handle.read().splitlines()[:2]
    for action in ["split", "labels"]:
        monkeypatch.setattr(sys, "argv", base + [action, "--target", str(tmp_path / action)])
        with pytest.raises(ValueError):
            flow.main()
    TABLE.assign(Metadata_Profile_Source=["A B", "A_B", "C", "C"]).to_csv(
        path, sep="\t", index=False
    )
    with pytest.raises(ValueError, match="distinct"):
        flow.split_sources(source=path, target=tmp_path / "tables")


def test_processing_command_aggregates_fields_before_qc(tmp_path, monkeypatch):
    """Read a field-level table and verify the physical unit written by the CLI.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    pytest.importorskip("pyarrow")
    data = pd.DataFrame(
        np.random.default_rng(16).normal(size=(24, 5)),
        columns=[f"Cells_Texture_{n}" for n in range(5)],
    )
    data["Metadata_Well"] = np.repeat([f"A{i:02d}" for i in range(1, 13)], 2)
    path = tmp_path / "fields.tsv"
    data.to_csv(path, sep="\t", index=False)
    out = tmp_path / "processed"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cpatk-preprocess",
            "--input_table",
            str(path),
            "--output_dir",
            str(out),
            "--aggregate_by",
            "Metadata_Well",
        ],
    )
    preprocess.main()
    frame = pd.read_parquet(out / "aggregated_profiles.parquet")
    assert len(frame) == 12 and frame.Metadata_Well.is_unique
    assert len(pd.read_parquet(out / "preprocessed.parquet")) == 12
