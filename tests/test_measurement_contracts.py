"""Direct numerical and identity contracts for the small helpers used by multi-stage runs."""

import numpy as np
import pandas as pd
import pytest

from cpatk import (
    clipn_adapter,
    contrastive,
    merging,
    metadata,
    moa_advanced,
    neighbour_analysis,
    profile_combining,
    qc_drift,
    synthetic_latent,
)


@pytest.mark.parametrize(
    "function,arguments,expected",
    [
        (metadata.clean_column_name, {"column_name": "\ufeff  plate   id "}, "plate id"),
        (metadata.canonicalise_row_value, {"value": " a "}, "A"),
        (metadata.canonicalise_column_value, {"value": "007"}, 7),
        (metadata.canonicalise_column_value, {"value": "x07"}, "x07"),
        (merging._can_propagate_object_key, {"column": "Metadata_Plate"}, True),
        (merging._can_propagate_object_key, {"column": "Metadata_Source_Well"}, False),
        (merging._parse_merge_key_list, {"value": "Plate,ImageNumber"}, ["Plate", "ImageNumber"]),
        (merging._parse_merge_key_list, {"value": ["  ", "ImageNumber "]}, ["ImageNumber"]),
        (
            profile_combining._deduplicate_preserving_order,
            {"values": ["b", "", " a", "b "]},
            ["b", "a"],
        ),
        (synthetic_latent._index_to_well, {"index": 1}, "A01"),
        (synthetic_latent._index_to_well, {"index": 16}, "P01"),
        (synthetic_latent._index_to_well, {"index": 17}, "A02"),
        (synthetic_latent._index_to_well, {"index": 384}, "P24"),
        (contrastive.normalise_positive_value_set, {"values": [" DMSO", "dmso ", ""]}, {"dmso"}),
    ],
)
def test_scientific_identifier_contract(function, arguments, expected):
    """Check exact identifiers and permitted keys against hand-specified values.

    Args:
        function: Function under test.
        arguments: Arguments supplied to the command in this case.
        expected: Expected result for this parameterised case.

    Returns:
        None. Assertions check the expected behaviour.
    """
    assert function(**arguments) == expected


def test_count_duplicate_physical_keys():
    """Two duplicated rows on one plate are a single ambiguous well.

    Returns:
        None. Assertions check the expected behaviour.
    """
    frame = pd.DataFrame({"plate": ["p", "p", "q", "q"], "well": ["A01", "A01", "A01", "A02"]})
    assert profile_combining._count_duplicate_key_rows(
        data_frame=frame, key_columns=["plate", "well"]
    ) == (2, 1)


@pytest.mark.parametrize(
    "normalise,argument",
    [
        (moa_advanced.l2_normalise_matrix, "values"),
        (clipn_adapter._normalise_latent, "latent"),
        (contrastive._normalise_numpy_rows, "values"),
    ],
)
def test_unit_vectors_and_empty_rows(normalise, argument):
    """A 3–4 vector is divided by five and an all-zero vector remains finite.

    Args:
        normalise: Whether to normalise the example before comparison.
        argument: Command option under test.

    Returns:
        None. Assertions check the expected behaviour.
    """
    observed = normalise(**{argument: np.array([[3.0, 4.0], [0.0, 0.0]])})
    np.testing.assert_allclose(observed, [[0.6, 0.8], [0.0, 0.0]])


def test_centroid_similarities_and_local_scaling():
    """Orthogonal unit centroids have exact cosine and neighbourhood-corrected scores.

    Returns:
        None. Assertions check the expected behaviour.
    """
    x = np.eye(2)
    np.testing.assert_array_equal(moa_advanced.cosine_scores(query=x, centroids=x), x)
    np.testing.assert_array_equal(
        moa_advanced.csls_scores(query=x, centroids=x, k=1), [[0, -2], [-2, 0]]
    )
    np.testing.assert_allclose(
        moa_advanced._softmax(values=np.array([5.0, 5.0]), temperature=0.1), [0.5, 0.5]
    )


@pytest.mark.parametrize("include_ties,expected", [(False, {"x"}), (True, {"x", "y"})])
def test_neighbour_cutoff_ties(include_ties, expected):
    """Only the tie-inclusive mode includes a second compound at the same distance.

    Args:
        include_ties: Whether to include neighbours tied at the cut-off.
        expected: Expected result for this parameterised case.

    Returns:
        None. Assertions check the expected behaviour.
    """
    selected = neighbour_analysis.select_set_with_ties(
        ordered_ids=["x", "y", "z"],
        ordered_distances=[0.1, 0.1, 0.2],
        depth=1,
        include_ties=include_ties,
    )
    assert selected == expected
    assert neighbour_analysis.jaccard(first=selected, second={"x", "z"}) == pytest.approx(
        1 / len(selected | {"x", "z"})
    )


@pytest.mark.parametrize(
    "early,late,expected", [([1, 1], [2, 3], -1), ([3, 4], [1, 2], 1), ([2, 2], [2], 0)]
)
def test_drift_effect_direction(early, late, expected):
    """The sign of Cliff's delta represents early minus late and is zero for ties.

    Args:
        early: Early acquisition measurements.
        late: Late acquisition measurements.
        expected: Expected result for this parameterised case.

    Returns:
        None. Assertions check the expected behaviour.
    """
    assert qc_drift.cliffs_delta(early=np.array(early), late=np.array(late)) == expected


def test_drift_medians_follow_image_order():
    """Repeated objects within an image contribute one central value to the drift series.

    Returns:
        None. Assertions check the expected behaviour.
    """
    data = pd.DataFrame({"image": [3, 1, 3, 2], "area": [12, 2, 8, 4]})
    x, y = qc_drift.per_image_median_series(data_frame=data, image_col="image", feature="area")
    np.testing.assert_array_equal(x, [1, 2, 3])
    np.testing.assert_array_equal(y, [2, 4, 10])
    np.testing.assert_array_equal(qc_drift.rolling_median(values=y, window=3), [3, 4, 7])


def test_seed_matched_advantage():
    """Choose the better unsupervised score separately for each matched random seed.

    Returns:
        None. Assertions check the expected behaviour.
    """
    native = pd.DataFrame({"seed": [1, 2], "rate": [0.7, 0.4]})
    pca = pd.DataFrame({"seed": [2, 1], "rate": [0.3, 0.1]})
    raw = pd.DataFrame({"seed": [1, 2], "rate": [0.6, 0.2]})
    advantage = synthetic_latent._safe_native_minus_baseline(
        native=native, raw=raw, pca=pca, column="rate"
    )
    assert advantage == pytest.approx(0.1)
    np.testing.assert_array_equal(
        synthetic_latent._series_or_nan(frame=native, column="absent"), [np.nan, np.nan]
    )
