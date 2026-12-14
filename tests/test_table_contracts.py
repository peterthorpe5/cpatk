"""Test table identities and audit records at the boundaries between processing stages."""

import logging

import numpy as np
import pandas as pd
import pytest

from cpatk import aggregation, merging
from cpatk import metadata_validation as metadata
from cpatk import neighbour_analysis as neighbours
from cpatk import qc_drift as drift

LOG = logging.getLogger(__name__)
TABLE = pd.DataFrame({"plate": ["p", "p", "q"], "x": [2.0, 6.0, 3.0], "id": ["a", "b", "b"]})


@pytest.mark.parametrize(
    "options,exc",
    [
        ({"data_frame": None}, TypeError),
        ({"data_frame": TABLE.iloc[:0]}, ValueError),
        ({"statistic": "sum"}, ValueError),
        ({"minimum_rows_per_group": 0}, ValueError),
        ({"metadata_preservation_policy": "x"}, ValueError),
        ({"group_columns": []}, ValueError),
        ({"feature_columns": ["missing"]}, ValueError),
        ({"minimum_rows_per_group": 4}, ValueError),
    ],
)
def test_aggregation_rejects_unusable_groups(options, exc):
    """Reject invalid aggregation units, unknown measurements and empty groups.

    Args:
        options: Options for the current test case.
        exc: Expected exception type.

    Returns:
        None. Assertions check the expected behaviour.
    """
    with pytest.raises(exc):
        aggregation.aggregate_profile_table(
            **{**dict(data_frame=TABLE, group_columns=["plate"], feature_columns=["x"]), **options}
        )


def test_forbid_inconsistent_metadata_in_aggregates():
    """Preserve a constant identifier only where that group supports it.

    Returns:
        None. Assertions check the expected behaviour.
    """
    result, audit = aggregation.aggregate_profile_table(
        data_frame=TABLE,
        group_columns=["plate"],
        statistic="mean",
        feature_columns=["x"],
        preserve_metadata_columns=["id"],
        metadata_preservation_policy="preserve_constant_groups",
        logger=LOG,
    )
    assert result.x.tolist() == [4.0, 3.0]
    assert pd.isna(result.id.iloc[0]) and result.id.iloc[1] == "b"
    assert audit.metadata_preservation_warnings.iloc[0] > 0
    with pytest.raises(ValueError, match="missing"):
        aggregation.summarise_replicate_structure(data_frame=TABLE, positive_column="drug")
    assert aggregation.summarise_replicate_structure(
        data_frame=TABLE.iloc[:0], positive_column="id"
    ).empty


@pytest.mark.parametrize("layer", ["objects", "metadata"])
def test_duplicate_key_policies(layer):
    """Distinguish a repeated assignment from contradictory annotations for one well.

    Args:
        layer: Table type on which the duplicate policy is being tested.

    Returns:
        None. Assertions check the expected behaviour.
    """
    fn = (
        metadata.collapse_duplicate_keys
        if layer == "metadata"
        else merging._collapse_duplicate_rows
    )
    opts = {} if layer == "metadata" else {"context": "assay"}
    opts.update(keys=["plate"], data_frame=TABLE)
    for choice in ["invalid", "error", "identical"]:
        with pytest.raises(ValueError):
            fn(**opts, duplicate_policy=choice)
    result = fn(**opts, duplicate_policy="first")
    assert result.id.tolist() == ["a", "b"]
    opts["data_frame"] = pd.concat([result, result], ignore_index=True)
    pd.testing.assert_frame_equal(
        fn(**opts, duplicate_policy="identical").reset_index(drop=True),
        result.reset_index(drop=True),
    )


def test_metadata_key_selection_and_duplicate_audit():
    """Opt in to single-key merges and expose duplicate and missing key status explicitly.

    Returns:
        None. Assertions check the expected behaviour.
    """
    frame = TABLE.assign(Metadata_Well=["B01", "B01", "B02"])
    opts = dict(left=frame, right=frame)
    assert metadata.choose_merge_keys(**opts, requested_keys=[" plate "]) == ["plate"]
    assert metadata.choose_merge_keys(**opts, allow_well_only=True) == ["Metadata_Well"]
    with pytest.raises(ValueError):
        metadata.choose_merge_keys(**opts, requested_keys=["absent"])
    with pytest.raises(ValueError, match="not found"):
        metadata._resolve_explicit_column(data_frame=frame, column_name="sample")
    assert metadata._resolve_explicit_column(data_frame=frame, column_name="  ") is None
    for key, status in [("plate", "duplicate_key"), ("missing", "skipped_missing_keys")]:
        assert metadata.duplicate_key_report(data_frame=frame, keys=[key]).status.tolist() == [
            status
        ]
    for report in [pd.DataFrame(), frame]:
        assert metadata._find_source_like_primary_aliases(report).empty


def test_metadata_workflow_joins_across_repeated_well_addresses(tmp_path):
    """Use the physical plate to distinguish the same address in two annotation tables.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    keys = ["Metadata_Plate", "Metadata_Well"]
    frame = pd.DataFrame(dict(zip(keys, [["plate1", "plate2"], ["A01", "A01"]])))
    source, labels = tmp_path / "map.tsv", tmp_path / "annot.tsv"
    frame.to_csv(source, sep="\t", index=False)
    frame.assign(compound=["x", "y"]).iloc[::-1].to_csv(labels, sep="\t", index=False)
    out = tmp_path / "output"
    metadata.run_metadata_validation_workflow(
        metadata_table=source,
        output_dir=out,
        annotation_tables=[labels],
        merge_keys=keys,
        logger=LOG,
    )
    result = pd.read_table(out / "formatted_metadata.tsv")
    assert result.filter(regex="compound|cpd").iloc[:, 0].tolist() == ["x", "y"]
    assert (out / "metadata_validation_report.html").is_file()


def test_image_backbone_conflicts_and_missing_keys(tmp_path):
    """Stop explicit image propagation when local image numbers have ambiguous mappings.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    keys = ["Metadata_Plate", "ImageNumber"]
    profiles = pd.DataFrame({"ImageNumber": [1, 1], "Metadata_Plate": ["P1", "P2"]})
    for frame in [profiles, profiles.drop(columns="ImageNumber")]:
        table = frame.drop(columns="Metadata_Plate")
        with pytest.raises(ValueError):
            merging._propagate_image_keys_to_object_table(
                object_table=table,
                profiles=frame,
                table_label="cells",
                requested_keys=keys,
                logger=LOG,
            )
        kept, _ = merging._propagate_image_keys_to_object_table(
            object_table=table, profiles=frame, table_label="cells", logger=LOG
        )
        assert len(kept) == 2
    same, _ = merging._propagate_image_keys_to_object_table(
        object_table=profiles, profiles=profiles, table_label="cells", requested_keys=keys
    )
    assert same.equals(profiles)
    for requested in [["absent"], ["Metadata_Plate"]]:
        with pytest.raises(ValueError):
            merging.choose_profile_merge_keys(
                left=profiles, right=profiles, requested_keys=requested
            )
    kept, report = merging._merge_external_metadata(
        profiles=profiles, metadata=TABLE[["x"]], metadata_label="other"
    )
    assert report.status.iloc[0] == "skipped" and kept.equals(profiles)
    with pytest.raises(FileNotFoundError):
        merging.discover_table_files(input_dir=tmp_path / "absent")
    with pytest.raises(ValueError, match="No supported"):
        merging.build_profiles_from_folder(input_dir=tmp_path)
    pd.DataFrame({"ImageNumber": [1], "ObjectNumber": [1], "AreaShape_Area": [3.0]}).to_csv(
        tmp_path / "Cells.tsv", sep="\t", index=False
    )
    with pytest.raises(ValueError, match="Image|backbone"):
        merging.build_profiles_from_folder(input_dir=tmp_path)


def test_object_feature_identity_and_mean():
    """Require a numeric morphology measurement alongside the complete image key.

    Returns:
        None. Assertions check the expected behaviour.
    """
    obj = pd.DataFrame(
        {"ImageNumber": [1, 1], "ObjectNumber": [1, 2], "AreaShape_Area": [1.0, 5.0]}
    )
    args = dict(data_frame=obj, table_label="Cells", group_keys=["ImageNumber"])
    for extra in [
        {"group_keys": ["absent"]},
        {"group_keys": ["ObjectNumber"]},
        {"data_frame": obj[["ImageNumber"]]},
        {"statistic": "sum"},
    ]:
        with pytest.raises(ValueError):
            merging._aggregate_object_table(**{**args, **extra})
    result, *_ = merging._aggregate_object_table(**args, statistic="mean")
    assert result.filter(like="AreaShape_Area").iloc[0, 0] == 3


@pytest.mark.parametrize("ranked", [False, True])
def test_neighbour_list_round_trip_and_overlaps(tmp_path, ranked):
    """Sort by rank or distance, remove self and verify the overlap report on identical runs.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        ranked: Whether explicit rank values are supplied.

    Returns:
        None. Assertions check the expected behaviour.
    """
    frame = pd.DataFrame(
        {
            "query_id": ["A", "A", "A", "B", "B"],
            "neighbour_id": ["B", "A", "C", "A", "C"],
            "distance": [0.5, 0.0, 0.2, 0.3, 0.8],
        }
    )
    if ranked:
        frame["rank"] = [2, 0, 1, 1, 2]
    path = tmp_path / "list.tsv"
    frame.to_csv(path, sep="\t", index=False)
    _, lists, dists, k = neighbours.load_neighbour_table(path=path)
    assert lists["A"] == ["C", "B"] and dists["A"] == [0.2, 0.5] and k == 2
    dest = tmp_path / "overlaps"
    result = neighbours.run_neighbour_workflow(
        output_dir=dest, baseline_neighbours=path, run_neighbours=[path], k="auto"
    )
    items = result["neighbour_overlap_per_query"]
    assert len(items) == 2 and items.filter(like="jaccard").iloc[:, 0].eq(1).all()
    assert (dest / "neighbour_analysis_report.html").exists()


def test_no_neighbours_and_invalid_formats(tmp_path):
    """Handle absent neighbours and reject tables without identifiable query columns.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    for table in [pd.DataFrame({"NN1": ["x"]}), TABLE]:
        path = tmp_path / "invalid.tsv"
        table.to_csv(path, sep="\t", index=False)
        with pytest.raises(ValueError):
            neighbours.load_neighbour_table(path=path)
    with pytest.raises(ValueError):
        neighbours.normalise_neighbour_long_table(data_frame=TABLE)
    shared = dict(shared=pd.DataFrame(), first_compound="a", second_compound="b")
    assert not neighbours.plot_shared_neighbours(**shared, output_path_base=tmp_path / "shared")
    assert not neighbours.write_interactive_shared_neighbours(
        **shared, output_path=tmp_path / "x.html"
    )


def test_undefined_acquisition_statistics():
    """Represent missing or constant time series by missing estimates.

    Returns:
        None. Assertions check the expected behaviour.
    """
    empty = np.array([])
    for x in [np.ones(2), np.ones(4)]:
        assert np.isnan(drift.safe_spearmanr(x=x, y=x)).all()
    assert np.isnan(drift.cliffs_delta(early=empty, late=np.ones(5)))
    assert np.isnan(drift.benjamini_hochberg(p_values=[np.nan])).all()
    assert not drift.rolling_median(values=empty, window=3).size
    table = pd.DataFrame({"ImageNumber": [1, 2, 3], "A": [np.nan] * 3})
    assert not drift.per_image_median_series(
        data_frame=table, image_col="ImageNumber", feature="A"
    )[0].size
    with pytest.raises(KeyError):
        drift.compute_drift_statistics(data_frame=TABLE, feature_columns=["x"])
    assert drift.compute_drift_statistics(data_frame=table, feature_columns=["A", "B"]).empty
    assert drift.select_drift_features(data_frame=table, explicit_features=["A"]) == ["A"]
    with pytest.raises(KeyError):
        drift.select_drift_features(data_frame=table, explicit_features=["B"])


def test_drift_inventory_distinguishes_unreadable_and_unindexed_tables(tmp_path, caplog):
    """Retain the inventory of readable tables and log why unusable files were omitted.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        caplog: Log records captured during the test.

    Returns:
        None. Assertions check the expected behaviour.
    """
    for name, kind in [
        ("mitochondria", "Mitochondria"),
        ("acrosome", "Acrosome"),
        ("image", "Image"),
        ("unknown", None),
    ]:
        assert drift.infer_compartment_from_name(filename=name) == kind
    folder = tmp_path / "raw"
    folder.mkdir()
    for name in ["Mitochondria", "Image", "other", "._Cell"]:
        TABLE.to_csv(folder / f"{name}.tsv", sep="\t", index=False)
    (folder / "Acrosome.tsv").write_bytes(b"")
    result = drift.run_drift_qc(
        input_dir=folder, output_dir=tmp_path / "out", include_globs=["*.tsv"], logger=LOG
    )
    assert "missing ImageNumber" in caplog.text and "Could not read" in caplog.text
    assert len(result["input_inventory"]) == 1
