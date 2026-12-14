"""Regression tests for imputation scaling."""

from __future__ import annotations

import logging
import unittest

import numpy as np
import pandas as pd

from cpatk.preprocessing import impute_features


class TestFastNumericImputation(unittest.TestCase):
    """Validate the fast median/mean/zero imputation path."""

    def test_fast_median_preserves_shape_index_and_columns(self) -> None:
        """Median imputation should preserve table layout and remove missing values.

        Returns:
            None. Assertions check the expected behaviour.
        """
        features = pd.DataFrame(
            {
                "f1": [1.0, np.nan, 5.0],
                "f2": [np.nan, 10.0, 20.0],
                "f3": [np.nan, np.nan, np.nan],
            },
            index=["a", "b", "c"],
        )
        result = impute_features(
            features=features,
            method="median",
            logger=logging.getLogger("test_fast_median"),
        )
        self.assertEqual(result.shape, features.shape)
        self.assertEqual(list(result.index), ["a", "b", "c"])
        self.assertEqual(list(result.columns), ["f1", "f2", "f3"])
        self.assertEqual(float(result.loc["b", "f1"]), 3.0)
        self.assertEqual(float(result.loc["a", "f2"]), 15.0)
        self.assertEqual(float(result.loc["a", "f3"]), 0.0)
        self.assertEqual(int(result.isna().sum().sum()), 0)

    def test_fast_mean_and_zero_imputation(self) -> None:
        """Mean and zero imputation should use the same safe numeric path.

        Returns:
            None. Assertions check the expected behaviour.
        """
        features = pd.DataFrame({"f1": [1.0, np.nan, 7.0], "f2": [np.nan, 2.0, 4.0]})
        mean_result = impute_features(features=features, method="mean")
        zero_result = impute_features(features=features, method="zero")
        self.assertEqual(float(mean_result.loc[1, "f1"]), 4.0)
        self.assertEqual(float(mean_result.loc[0, "f2"]), 3.0)
        self.assertEqual(float(zero_result.loc[1, "f1"]), 0.0)
        self.assertEqual(float(zero_result.loc[0, "f2"]), 0.0)

    def test_knn_single_row_falls_back_to_fast_median(self) -> None:
        """A one-row KNN request should use the safe median fallback.

        Returns:
            None. Assertions check the expected behaviour.
        """
        features = pd.DataFrame({"f1": [np.nan], "f2": [2.0]})
        result = impute_features(features=features, method="knn", n_neighbors=5)
        self.assertEqual(float(result.loc[0, "f1"]), 0.0)
        self.assertEqual(float(result.loc[0, "f2"]), 2.0)


if __name__ == "__main__":
    unittest.main()
