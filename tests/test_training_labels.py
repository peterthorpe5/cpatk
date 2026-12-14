"""Regression tests for training labels."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from cpatk.cli.clipn import build_parser, parse_native_ignore_values
from cpatk.clipn_adapter import ClipnAdapterConfig, run_native_compound_holdout_validation
from cpatk.contrastive import (
    NativeContrastiveConfig,
    combine_cleaned_matrices,
    fit_native_contrastive_backend,
    normalise_positive_value,
)

try:
    import torch  # noqa: F401

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - only for broken torch environments
    TORCH_AVAILABLE = False


class TestNativeIgnorePositiveValues(unittest.TestCase):
    """Tests for excluding empty/control-like labels from native supervision."""

    def _make_data(self) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
        """Create a small dataset with compounds and a dominant empty class.

        Returns:
            Source matrices and aligned positive-label metadata.
        """
        rng = np.random.default_rng(seed=11)
        records = []
        features = []
        sample_id = 0
        for label in ["A", "A", "B", "B", "empty", "empty", "empty", "empty"]:
            centre = np.zeros(4)
            if label == "A":
                centre[0] = 2.0
            elif label == "B":
                centre[1] = 2.0
            values = centre + rng.normal(scale=0.05, size=4)
            features.append(values)
            records.append(
                {
                    "Dataset": "mitotox",
                    "Sample": sample_id,
                    "cpd_id": label,
                    "cpd_type": "empty" if label == "empty" else "compound",
                    "Metadata_Plate": "P1",
                }
            )
            sample_id += 1
        cleaned = {"mitotox": pd.DataFrame(features, columns=[f"f{i}" for i in range(4)])}
        return cleaned, pd.DataFrame.from_records(records)

    def test_normalise_positive_value_is_case_and_separator_robust(self) -> None:
        """Control-label matching should be robust to common spelling variants.

        Returns:
            None. Assertions check the expected behaviour.
        """
        self.assertEqual(normalise_positive_value(value=" EMPTY_WELL "), "empty well")
        self.assertEqual(normalise_positive_value(value="Blank-Well"), "blank well")

    def test_positive_label_report_marks_empty_as_excluded(self) -> None:
        """The audit table should show that empty labels are not trainable positives.

        Returns:
            None. Assertions check the expected behaviour.
        """
        cleaned, metadata = self._make_data()
        _x, _labels, _meta, report = combine_cleaned_matrices(
            cleaned=cleaned,
            metadata=metadata,
            config=NativeContrastiveConfig(
                positive_column="cpd_id",
                ignored_positive_values=["empty"],
            ),
        )
        empty_row = report.loc[report["positive_label"].astype(str).eq("empty")].iloc[0]
        compound_rows = report.loc[~report["positive_label"].astype(str).eq("empty")]
        self.assertTrue(bool(empty_row["excluded_from_contrastive_training"]))
        self.assertFalse(bool(empty_row["usable_for_contrastive_training"]))
        self.assertTrue(compound_rows["usable_for_contrastive_training"].all())

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is required for native fit tests.")
    def test_native_training_summary_counts_ignored_profiles(self) -> None:
        """Fitting should exclude ignored labels from supervised training.

        Returns:
            None. Assertions check the expected behaviour.
        """
        cleaned, metadata = self._make_data()
        result = fit_native_contrastive_backend(
            cleaned=cleaned,
            metadata=metadata,
            config=NativeContrastiveConfig(
                latent_dim=3,
                hidden_dims=[8],
                epochs=3,
                batch_size=4,
                validation_fraction=0.0,
                early_stopping_patience=2,
                eval_batches=1,
                steps_per_epoch=1,
                random_state=5,
                positive_column="cpd_id",
                ignored_positive_values=["empty"],
                device="cpu",
            ),
        )
        summary = result.training_summary.iloc[0]
        self.assertEqual(int(summary["n_profiles_excluded_ignored_positive_values"]), 4)
        self.assertIn("empty", str(summary["ignored_positive_values"]))
        self.assertIn(
            "nearest_neighbour_same_trainable_positive_label_rate",
            result.training_summary.columns,
        )

    def test_compound_holdout_does_not_select_ignored_groups(self) -> None:
        """Whole-compound holdout should not choose empty wells as held-out groups.

        Returns:
            None. Assertions check the expected behaviour.
        """
        cleaned, metadata = self._make_data()
        outputs = run_native_compound_holdout_validation(
            cleaned=cleaned,
            metadata=metadata,
            config=ClipnAdapterConfig(
                native_positive_column="cpd_id",
                compound_holdout_column="cpd_id",
                compound_holdout_min_profiles=2,
                compound_holdout_fraction=0.5,
                compound_holdout_repeats=1,
                native_ignore_positive_values=["empty"],
                epochs=2,
                native_hidden_dims=[8],
                native_batch_size=4,
                native_steps_per_epoch=1,
                native_device="cpu",
                validation_fraction=0.0,
            ),
        )
        group_report = outputs["compound_holdout_validation_group_report"]
        empty_row = group_report.loc[group_report["holdout_group"].astype(str).eq("empty")].iloc[0]
        self.assertTrue(bool(empty_row["excluded_from_holdout"]))
        self.assertFalse(bool(empty_row["eligible_for_holdout"]))

    def test_cli_parses_ignore_values_and_disable_flag(self) -> None:
        """CLI should expose native ignore-positive-value controls.

        Returns:
            None. Assertions check the expected behaviour.
        """
        parser = build_parser()
        args = parser.parse_args(
            [
                "--dataset",
                "demo=/tmp/demo.tsv",
                "--output_dir",
                "/tmp/out",
                "--native_ignore_positive_values",
                "empty,DMSO",
            ]
        )
        parsed = parse_native_ignore_values(
            inline_values=args.native_ignore_positive_values,
            file_path=args.native_ignore_positive_values_file,
            train_on_all=args.native_train_on_all_positive_values,
        )
        self.assertEqual(parsed, ["empty", "DMSO"])
        self.assertEqual(
            parse_native_ignore_values(
                inline_values="empty",
                file_path=None,
                train_on_all=True,
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
