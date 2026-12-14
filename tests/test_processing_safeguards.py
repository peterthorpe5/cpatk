"""Test morphology data loss, missingness, control selection and plate effects."""

import logging

import numpy as np
import pandas as pd
import pytest

from cpatk import merging as merge
from cpatk import preprocessing as prep
from cpatk import synthetic_latent as synth

LOG = logging.getLogger(__name__)
X = pd.DataFrame({"a": [0.0, 0.0, 3.0, 4.0], "b": [1.0, 2.0, 2.0, 6.0]})
M = pd.DataFrame({"type": ["ref", "ref", "x", "y"], "batch": ["p", "p", "p", "q"]})


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_feature_missing_fraction", -1),
        ("max_sample_missing_fraction", 1.1),
        ("max_absolute_correlation", 0),
        ("min_unique_values", 0),
        ("correlation_method", "invalid"),
        ("correlation_filter_strategy", "invalid"),
        ("max_zero_fraction", 1.1),
        ("all_zero_row_tolerance", -1),
    ],
)
def test_processing_thresholds(field, value):
    """Reject nonsensical cut-offs before they discard measured profiles.

    Args:
        field: Name of the field being validated.
        value: Parameter value for this case.

    Returns:
        None. Assertions check the expected behaviour.
    """
    args = dict(
        max_feature_missing_fraction=0.1,
        max_sample_missing_fraction=0.1,
        max_absolute_correlation=0.95,
        min_unique_values=2,
    )
    args[field] = value
    with pytest.raises(ValueError, match=field):
        prep.validate_preprocessing_parameters(**args)


@pytest.mark.parametrize(
    "options",
    [
        {"reference_column": "missing"},
        {"reference_values": []},
        {"min_reference_profiles": 0},
        {"minimum_scale_absolute": -1},
        {"minimum_scale_fraction": -0.1},
        {"scale_floor_policy": "bad"},
        {"normalised_value_clip": 0},
        {"method": "bad"},
    ],
)
def test_reference_parameters(options):
    """Require controls, a valid scale floor and positive clipping bounds.

    Args:
        options: Options for the current test case.

    Returns:
        None. Assertions check the expected behaviour.
    """
    args = dict(
        features=X, metadata=M, reference_column="type", reference_values=["ref"], method="zscore"
    )
    with pytest.raises(ValueError, match="reference|minimum|scale_floor|normalis"):
        prep.normalise_features_to_reference(**{**args, **options})


def test_controls_and_scale_floor_are_traceable():
    """Verify hand-computed centring, constant controls and a plate with no vehicles.

    Returns:
        None. Assertions check the expected behaviour.
    """
    inputs = dict(features=X, metadata=M, reference_column="type", reference_values=["ref"])
    centre, audit = prep.normalise_features_to_reference(**inputs, method="median_center")
    np.testing.assert_allclose(centre["b"], [-0.5, 0.5, 0.5, 4.5])
    assert not audit.empty
    scaled, _ = prep.normalise_features_to_reference(
        **inputs, method="robust_z", scale_floor_policy="replace_one", minimum_scale_absolute=0.1
    )
    np.testing.assert_allclose(scaled["a"], X["a"])
    with pytest.raises(ValueError, match="Reference column"):
        prep.calculate_reference_control_qc(
            **{**inputs, "reference_column": "absent"}, method="zscore"
        )
    for extra in [
        {"reference_column": None},
        {"group_columns": ["batch"]},
    ]:
        report = prep.calculate_reference_control_qc(**{**inputs, **extra}, method="zscore")
        assert not report.empty


def test_imputation_fallbacks_and_unsupported_options():
    """Use plate means when available and safe neighbours on very small tables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    data = X.copy()
    data.loc[2, "b"] = np.nan
    filled = prep.impute_features(
        features=data, method="group_mean", metadata=M, group_columns=["batch"]
    )
    assert filled.loc[2, "b"] == 1.5
    for sample in [data.iloc[:1], data]:
        result = prep.impute_features(features=sample, method="knn", n_neighbors=8, logger=LOG)
        assert result.shape == sample.shape and result.notna().all().all()
    for args in [
        {"method": "group_mean"},
        {"method": "group_median", "metadata": M, "group_columns": ["missing"]},
        {"method": "knn", "n_neighbors": 0},
        {"method": "other"},
    ]:
        with pytest.raises(ValueError):
            prep.impute_features(features=data, **args)
    with pytest.raises(ValueError):
        prep._simple_numeric_impute(features=data, statistic="minimum")
    with pytest.raises(ValueError):
        prep.calculate_all_zero_row_report(features=X, tolerance=-1)
    with pytest.raises(ValueError):
        prep.winsorise_features(features=X, lower_quantile=0.9, upper_quantile=0.2)
    with pytest.raises(ValueError):
        prep.scale_features(features=X, method="variance")
    np.testing.assert_allclose(prep.scale_features(features=X, method="minmax").max(), 1.0)


def test_plate_correction_preserves_small_groups_and_flags_confounding():
    """Leave undersized plates unchanged and avoid division by zero on flat features.

    Returns:
        None. Assertions check the expected behaviour.
    """
    table = X.assign(c=1.0)
    inputs = dict(features=table, metadata=M, batch_column="batch", method="combat_location_scale")
    for extra in [{"method": "bad"}, {"batch_column": "other"}, {"min_batch_size": 1}]:
        with pytest.raises(ValueError):
            prep.combat_style_location_scale_correction(**{**inputs, **extra})
    out, audit, _ = prep.combat_style_location_scale_correction(**inputs, logger=LOG)
    np.testing.assert_allclose(out.iloc[-1], table.iloc[-1])
    assert len(audit) > 0 and out.notna().all().all()
    for col in ["type", "batch"]:
        audit = prep.assess_batch_confounding(
            metadata=M, batch_column="batch", protected_columns=[col]
        )
        assert isinstance(audit, pd.DataFrame)
    for cols, method in [(["invalid"], "median_center"), (["batch"], "bad")]:
        with pytest.raises(ValueError):
            prep.batch_center_features(features=X, metadata=M, batch_columns=cols, method=method)
    centred, _ = prep.batch_center_features(
        features=X, metadata=M, batch_columns=["batch"], method="mean_center", logger=LOG
    )
    np.testing.assert_allclose(centred.groupby(M.batch).mean(), 0, atol=1e-12)


@pytest.mark.parametrize("policy", ["table_order", "min_redundancy"])
def test_correlation_choices_are_reproducible(policy):
    """Retain a protected feature when two scaled copies compete for retention.

    Args:
        policy: Processing policy selected for this case.

    Returns:
        None. Assertions check the expected behaviour.
    """
    table = X.assign(c=X.a * 2, d=X.a * 3)
    original = table.copy()
    kept, _ = prep.remove_correlated_features(
        features=table, correlation_filter_strategy=policy, protected_features=["c"]
    )
    assert "c" in kept and "a" not in kept and "d" not in kept
    pd.testing.assert_frame_equal(original, table)


def test_filter_limits_and_non_numeric_metadata():
    """Audit a skipped quadratic calculation separately from an empty feature set.

    Returns:
        None. Assertions check the expected behaviour.
    """
    kept, status = prep.remove_correlated_features(
        features=X, max_features_for_correlation=1, logger=LOG
    )
    assert kept.equals(X) and status.status.iloc[0] == "skipped_too_many_features"
    for table in [X[["a"]], X[["a"]].assign(label="L")]:
        kept, _ = prep.remove_correlated_features(features=table, logger=LOG)
        assert "a" in kept
    for arg in ["correlation_method", "correlation_filter_strategy"]:
        with pytest.raises(ValueError, match=arg):
            prep.remove_correlated_features(features=X, **{arg: "x"})
    for frame in [X.iloc[:0], X.iloc[:, :0], X.assign(a=np.inf)]:
        with pytest.raises(ValueError):
            prep.validate_final_feature_matrix(features=frame)
    requested = prep.normalise_protected_feature_names(
        protected_features=["a", "", "# omit", "d", "b"]
    )
    assert list(requested) == ["a", "d", "b"]
    audit = prep.build_protected_feature_audit(
        requested_features=requested,
        all_feature_columns=["a", "b"],
        features=pd.DataFrame({"a": [np.nan], "b": ["text"]}),
    )
    assert len(audit) == 3


def test_aggregate_and_feature_families():
    """Check mean aggregation counts and distinct summaries for missingness and spatial features.

    Returns:
        None. Assertions check the expected behaviour.
    """
    args = dict(
        data_frame=X.join(M), feature_columns=["a"], group_columns=["batch"], statistic="mean"
    )
    result = prep.aggregate_profiles(**args)
    assert list(result.n_objects) == [3, 1] and list(result.a) == [1.0, 4.0]
    for extra in [{"feature_columns": []}, {"group_columns": []}, {"statistic": "x"}]:
        with pytest.raises(ValueError):
            prep.aggregate_profiles(**{**args, **extra})
    assert prep.summarise_feature_families(feature_names=[]).empty
    names = ["Correlation_a", "Neighbors_b", "Location_c", "MissingIndicator__d"]
    assert len(prep.summarise_feature_families(feature_names=names)) == 4


def test_preprocess_preserves_ids_after_zero_filter_and_indicator_selection():
    """Follow a missing value and an empty well through combined preprocessing operations.

    Returns:
        None. Assertions check the expected behaviour.
    """
    table = pd.DataFrame(
        {
            "plate": ["a"] * 4 + ["b"] * 4,
            "sample": list("ABCDEFGH"),
            "x": [0, 1, 2, 3, 4, 5, 6, 9],
            "y": [0.0, 1.0, np.nan, 3.0, 7.0, 6.0, 4.0, 11.0],
        }
    )
    result = prep.preprocess_profiles(
        data_frame=table,
        feature_columns=["x", "y"],
        metadata_columns=["plate", "sample"],
        standardise_metadata=False,
        drop_unnamed_indexes=False,
        winsorise_lower_quantile=0.05,
        winsorise_upper_quantile=0.95,
        add_missing_indicators=True,
        include_missing_indicators_in_correlation_filter=True,
        batch_centering_method="median_center",
        batch_centering_columns=["plate"],
        logger=LOG,
    )
    assert set(result["preprocessed"]["sample"]) == set("BCDEFGH")
    assert any(c.startswith("MissingIndicator") for c in result["preprocessed"])


@pytest.mark.parametrize(
    "name,bad",
    [
        ("n_compounds", 1),
        ("n_moa_classes", 0),
        ("n_features", 3),
        ("n_informative_features", 0),
        ("n_datasets", 0),
        ("replicates_per_compound_dataset", 1),
    ],
)
def test_synthetic_dimensions(name, bad):
    """Enforce the design requirements of a simulated retrieval experiment.

    Args:
        name: Identifier for the current case.
        bad: Invalid value supplied for the parameter under test.

    Returns:
        None. Assertions check the expected behaviour.
    """
    with pytest.raises(ValueError, match="Synthetic benchmark|n_informative_features|replicates"):
        synth._validate_synthetic_config(config=synth.SyntheticCellPaintingConfig(**{name: bad}))


def test_synthetic_damage_is_recorded_against_individual_wells():
    """Check the simulated missing measurements and outliers against their recorded truth.

    Returns:
        None. Assertions check the expected behaviour.
    """
    config = synth.SyntheticCellPaintingConfig(
        n_compounds=4,
        n_moa_classes=2,
        n_features=12,
        n_informative_features=6,
        replicates_per_compound_dataset=4,
        high_missing_row_fraction=0.25,
        missing_compartment_fraction=0.25,
        segmentation_outlier_fraction=0.125,
        compound_plate_confounding=1.0,
    )
    table, _, _ = synth.generate_synthetic_cell_painting_profiles(config=config, logger=LOG)
    assert len(table) == 32
    assert table.synthetic_high_missing_row.sum() == 8
    assert table.synthetic_missing_compartment.all()
    assert table.synthetic_segmentation_outlier.sum() == 4
    with pytest.raises(ValueError, match="scenario"):
        synth.config_for_scenario(scenario_name="typo", base_config=config)
    with pytest.raises(ValueError, match="Dataset"):
        synth.split_profiles_by_dataset(profiles=X)


def test_synthetic_status_and_membership():
    """Record unusable embeddings without reporting spurious zero retrieval.

    Returns:
        None. Assertions check the expected behaviour.
    """
    table = pd.DataFrame({"cpd_id": list("aaaabbbbcc"), "latent_1": np.arange(10.0)})
    summary, *rest = synth.calculate_validation_to_train_retrieval_metrics(embedding=X.iloc[:1])
    assert "status" in summary.metric.iloc[0] and all(frame.empty for frame in rest)
    with pytest.raises(ValueError, match="mask"):
        synth.calculate_validation_to_train_retrieval_metrics(
            embedding=table, training_membership=[0, 1]
        )
    train, val, _ = synth.make_label_stratified_row_split(
        labels=table.cpd_id.to_numpy(), validation_fraction=0.2, random_state=1
    )
    assert (train ^ val).all() and not val[-2:].any()
    status, *_ = synth.calculate_embedding_retrieval_metrics(embedding=X.iloc[:1])
    assert not status.empty


@pytest.mark.parametrize(
    "field,value",
    [
        ("keep_central_fraction", 0),
        ("trim_quantile", 1.1),
        ("max_feature_missing_fraction", -0.5),
        ("min_feature_fraction_per_object", 2),
        ("metric", "rms"),
        ("group_keys", ["absent"]),
    ],
)
def test_trimming_guardrails(field, value):
    """Validate thresholds, the distance name and the group identity before trimming.

    Args:
        field: Name of the field being validated.
        value: Parameter value for this case.

    Returns:
        None. Assertions check the expected behaviour.
    """
    args = dict(
        data_frame=X, table_label="cells", group_keys=["ImageNumber"], feature_columns=["a"]
    )
    args[field] = value
    with pytest.raises(ValueError, match="missing" if field == "group_keys" else field):
        merge.trim_object_table_by_robust_distance(**args)


@pytest.mark.parametrize("metric", ["l2", "max", "q"])
def test_trimming_keeps_uninformative_groups_and_rejects_extremes(metric):
    """Preserve groups without spread while discarding a clear outlier in a valid group.

    Args:
        metric: Distance or similarity measure for this case.

    Returns:
        None. Assertions check the expected behaviour.
    """
    for table in [X.assign(a=np.nan, b=np.nan), X.assign(a=1.0, b=1.0)]:
        kept, _, audit = merge.trim_object_table_by_robust_distance(
            data_frame=table,
            table_label="cells",
            group_keys=[],
            feature_columns=["a", "b"],
            metric=metric,
            logger=LOG,
        )
        assert kept.equals(table) and not audit.empty
    table = pd.DataFrame(
        {"img": 1, "a": [1.0, 2.0, 3.0, 4.0, 900.0], "b": [4.0, 1.0, 3.0, 2.0, 850.0]}
    )
    kept, _, _ = merge.trim_object_table_by_robust_distance(
        data_frame=table,
        table_label="cells",
        group_keys=["img"],
        feature_columns=["a", "b"],
        metric=metric,
        logger=LOG,
    )
    assert kept.a.max() == 4
    kept, _, _ = merge.trim_object_table_by_robust_distance(
        data_frame=table, table_label="cells", group_keys=["img"], feature_columns=[]
    )
    assert kept.equals(table)
