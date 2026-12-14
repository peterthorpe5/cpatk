"""Regression tests for matrix diagnostics."""

from __future__ import annotations

import logging
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from cpatk.aggregation import aggregate_profile_table, summarise_replicate_structure
from cpatk.clipn_adapter import (
    backend_run_succeeded,
    select_unique_holdout_groups,
)
from cpatk.diagnostics import diagnose_pca_dominance, summarise_matrix_extremes
from cpatk.neighbourhood_explain import audit_neighbour_selection
from cpatk.preprocessing import normalise_features_to_reference, preprocess_profiles
from cpatk.reproducibility import (
    _linear_pair_to_indices,
    _normalise_group_value,
    _select_replicate_pairs,
    calculate_replicate_correlations,
    calculate_replicate_group_audit,
)


class TestNumericalDiagnostics(unittest.TestCase):
    """Test robust scaling and numerical diagnostics."""

    def test_matrix_extremes_flags_large_profile_norm_ratio(self) -> None:
        """Extreme profiles should be visible in the diagnostics table.

        Returns:
            None. Assertions check the expected behaviour.
        """
        features = pd.DataFrame(
            [[1.0, 1.0], [1.1, 0.9], [1000.0, 1000.0]],
            columns=["f1", "f2"],
        )
        report = summarise_matrix_extremes(
            features=features,
            stage="test",
            warning_abs_value=100.0,
            warning_profile_norm_ratio=10.0,
        )
        self.assertEqual(report.loc[0, "status"], "warning")
        self.assertGreater(
            float(report.loc[0, "maximum_to_median_profile_norm_ratio"]),
            10.0,
        )

    def test_matrix_extremes_validates_thresholds(self) -> None:
        """Invalid diagnostic thresholds should fail early.

        Returns:
            None. Assertions check the expected behaviour.
        """
        with self.assertRaises(ValueError):
            summarise_matrix_extremes(
                features=pd.DataFrame({"f": [1.0]}),
                stage="test",
                warning_abs_value=0.0,
            )

    def test_pca_dominance_warning(self) -> None:
        """A PC1 ratio above the threshold should produce a warning.

        Returns:
            None. Assertions check the expected behaviour.
        """
        report = diagnose_pca_dominance(
            explained_variance=pd.DataFrame(
                {
                    "component": ["PC1", "PC2"],
                    "explained_variance_ratio": [0.95, 0.05],
                }
            ),
            dominance_threshold=0.90,
        )
        self.assertEqual(report.loc[0, "severity"], "warning")
        self.assertEqual(report.loc[0, "diagnostic"], "pc1_dominance")

    def test_reference_scale_floor_and_clipping(self) -> None:
        """Tiny control dispersion should be floored and transformed values clipped.

        Returns:
            None. Assertions check the expected behaviour.
        """
        features = pd.DataFrame(
            {
                "f1": [1.0, 1.0 + 1e-10, 100.0, -100.0],
                "f2": [2.0, 2.0, 3.0, 1.0],
            }
        )
        metadata = pd.DataFrame(
            {
                "cpd_type": ["DMSO", "DMSO", "compound", "compound"],
                "Metadata_Plate": ["P1"] * 4,
            }
        )
        output, report = normalise_features_to_reference(
            features=features,
            metadata=metadata,
            reference_column="cpd_type",
            reference_values=["DMSO"],
            group_columns=["Metadata_Plate"],
            method="robust_z",
            minimum_scale_absolute=1e-3,
            minimum_scale_fraction=0.0,
            normalised_value_clip=25.0,
        )
        self.assertLessEqual(float(output.abs().max().max()), 25.0)
        self.assertTrue(report["status"].astype(str).str.contains("small_scale").any())
        self.assertGreater(
            int(report["n_values_clipped_high"].sum()) + int(report["n_values_clipped_low"].sum()),
            0,
        )

    def test_reference_logging_handles_groups_without_controls(self) -> None:
        """Logging should remain safe when every group lacks controls.

        Returns:
            None. Assertions check the expected behaviour.
        """
        features = pd.DataFrame({"f": [1.0, 2.0, 3.0]})
        metadata = pd.DataFrame(
            {
                "type": ["compound", "compound", "compound"],
                "plate": ["P1", "P1", "P2"],
            }
        )
        output, report = normalise_features_to_reference(
            features=features,
            metadata=metadata,
            reference_column="type",
            reference_values=["DMSO"],
            group_columns=["plate"],
            method="robust_z",
            logger=logging.getLogger("cpatk-test"),
        )
        pd.testing.assert_frame_equal(output, features)
        self.assertTrue(report["status"].astype(str).str.contains("insufficient_reference").all())

    def test_reference_scale_error_policy(self) -> None:
        """Strict mode should reject unusably small control scales.

        Returns:
            None. Assertions check the expected behaviour.
        """
        features = pd.DataFrame({"f": [1.0, 1.0, 2.0]})
        metadata = pd.DataFrame({"type": ["DMSO", "DMSO", "compound"]})
        with self.assertRaises(ValueError):
            normalise_features_to_reference(
                features=features,
                metadata=metadata,
                reference_column="type",
                reference_values=["DMSO"],
                method="robust_z",
                scale_floor_policy="error",
                minimum_scale_absolute=1e-3,
            )


class TestScalableReplicateQC(unittest.TestCase):
    """Test pair capping, exclusions and audit logic."""

    def test_normalise_group_value(self) -> None:
        """Exclusion matching should be case and separator robust.

        Returns:
            None. Assertions check the expected behaviour.
        """
        self.assertEqual(_normalise_group_value(" EMPTY_WELL "), "empty well")
        self.assertEqual(_normalise_group_value("Blank-Well"), "blank well")

    def test_linear_pair_mapping_matches_combinations(self) -> None:
        """Linear upper-triangle mapping should match itertools ordering.

        Returns:
            None. Assertions check the expected behaviour.
        """
        expected = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        observed = [_linear_pair_to_indices(pair_index=index, n_items=4) for index in range(6)]
        self.assertEqual(observed, expected)

    def test_pair_sampling_is_reproducible_and_capped(self) -> None:
        """Large groups should yield a deterministic capped pair set.

        Returns:
            None. Assertions check the expected behaviour.
        """
        first, n_possible, selection = _select_replicate_pairs(
            n_profiles=100,
            max_pairs=20,
            random_state=7,
        )
        second, _, _ = _select_replicate_pairs(
            n_profiles=100,
            max_pairs=20,
            random_state=7,
        )
        self.assertEqual(n_possible, 4950)
        self.assertEqual(selection, "sampled_pairs")
        self.assertEqual(first, second)
        self.assertEqual(len(first), 20)
        self.assertEqual(len(set(first)), 20)

    def test_replicate_group_audit_excludes_empty_and_caps_pairs(self) -> None:
        """Audit should show excluded controls and sampled compound pairs.

        Returns:
            None. Assertions check the expected behaviour.
        """
        metadata = pd.DataFrame(
            {
                "compound": ["empty"] * 10 + ["A"] * 20,
            }
        )
        audit = calculate_replicate_group_audit(
            metadata=metadata,
            replicate_group_columns=["compound"],
            excluded_group_values=["empty"],
            max_pairs_per_group=25,
        )
        empty = audit.loc[audit["compound"].eq("empty")].iloc[0]
        compound = audit.loc[audit["compound"].eq("A")].iloc[0]
        self.assertEqual(empty["selection"], "excluded")
        self.assertEqual(int(compound["n_selected_pairs"]), 25)
        self.assertEqual(compound["selection"], "sampled_pairs")

    def test_replicate_correlations_respect_exclusions_and_cap(self) -> None:
        """Pair output should not contain excluded groups or exceed the cap.

        Returns:
            None. Assertions check the expected behaviour.
        """
        rng = np.random.default_rng(seed=9)
        metadata = pd.DataFrame({"compound": ["empty"] * 8 + ["A"] * 12})
        features = pd.DataFrame(rng.normal(size=(20, 5)))
        result = calculate_replicate_correlations(
            features=features,
            metadata=metadata,
            replicate_group_columns=["compound"],
            excluded_group_values=["empty"],
            max_pairs_per_group=15,
            random_state=2,
        )
        self.assertEqual(set(result["compound"]), {"A"})
        self.assertEqual(result.shape[0], 15)
        self.assertTrue(result["pair_selection"].eq("sampled_pairs").all())


class TestAggregationAndLatentStructure(unittest.TestCase):
    """Test separate classical and replicate-preserving aggregation."""

    def _data(self) -> pd.DataFrame:
        """Create a small image-level profile table.

        Returns:
            Small profile table with the numerical edge cases under test.
        """
        return pd.DataFrame(
            {
                "Metadata_Profile_Source": ["S1"] * 6,
                "Metadata_Plate": ["P1"] * 3 + ["P2"] * 3,
                "Metadata_Well": ["A01", "A01", "A02", "A01", "A01", "A02"],
                "cpd_id": ["A", "A", "B", "A", "A", "B"],
                "cpd_type": ["compound"] * 6,
                "f1": [1.0, 3.0, 5.0, 2.0, 4.0, 6.0],
                "f2": [10.0, 12.0, 14.0, 11.0, 13.0, 15.0],
            }
        )

    def test_aggregate_profile_table_preserves_replicates(self) -> None:
        """Plate/well aggregation should retain several rows per compound.

        Returns:
            None. Assertions check the expected behaviour.
        """
        aggregated, audit = aggregate_profile_table(
            data_frame=self._data(),
            group_columns=[
                "Metadata_Profile_Source",
                "Metadata_Plate",
                "Metadata_Well",
                "cpd_id",
            ],
            feature_columns=["f1", "f2"],
            preserve_metadata_columns=["cpd_type"],
            statistic="median",
        )
        self.assertEqual(aggregated.shape[0], 4)
        self.assertEqual(float(aggregated.loc[aggregated["cpd_id"].eq("A"), "f1"].min()), 2.0)
        self.assertEqual(int(audit.loc[0, "n_output_groups"]), 4)

    def test_aggregate_profile_table_rejects_missing_group(self) -> None:
        """Missing grouping metadata should fail clearly.

        Returns:
            None. Assertions check the expected behaviour.
        """
        with self.assertRaises(ValueError):
            aggregate_profile_table(
                data_frame=self._data(),
                group_columns=["not_present"],
                feature_columns=["f1"],
            )

    def test_replicate_structure_report(self) -> None:
        """Report should count repeated trainable labels and ignored controls.

        Returns:
            None. Assertions check the expected behaviour.
        """
        frame = pd.DataFrame({"cpd_id": ["A", "A", "B", "empty", "empty"]})
        report = summarise_replicate_structure(
            data_frame=frame,
            positive_column="cpd_id",
            ignored_values=["empty"],
        )
        self.assertEqual(int(report["n_repeated_trainable_labels"].iloc[0]), 1)
        empty = report.loc[report["positive_label"].eq("empty")].iloc[0]
        self.assertTrue(bool(empty["ignored"]))

    def test_unique_holdout_selection_changes_between_repeats(self) -> None:
        """Holdout repeats should use distinct group sets when possible.

        Returns:
            None. Assertions check the expected behaviour.
        """
        previous: set[tuple[str, ...]] = set()
        first = select_unique_holdout_groups(
            eligible_groups=list("ABCDEFGH"),
            n_holdout=3,
            repeat_index=1,
            base_seed=42,
            previous_selections=previous,
        )
        previous.add(tuple(first))
        second = select_unique_holdout_groups(
            eligible_groups=list("ABCDEFGH"),
            n_holdout=3,
            repeat_index=2,
            base_seed=42,
            previous_selections=previous,
        )
        self.assertNotEqual(first, second)

    def test_backend_run_succeeded(self) -> None:
        """Status parsing should work on the table written by cpatk-latent.

        Returns:
            None. Assertions check the expected behaviour.
        """
        self.assertTrue(
            backend_run_succeeded(
                run_status=pd.DataFrame({"backend_run": ["success"], "message": ["ok"]})
            )
        )
        self.assertFalse(backend_run_succeeded(run_status=pd.DataFrame()))


class TestNeighbourSelectionAudit(unittest.TestCase):
    """Test explainability neighbour-selection audit output."""

    def test_audit_reports_missing_query(self) -> None:
        """A query absent from the neighbour table should be explicit.

        Returns:
            None. Assertions check the expected behaviour.
        """
        table = pd.DataFrame(
            {
                "query_id": ["A"],
                "neighbour_id": ["B"],
                "distance": [0.1],
            }
        )
        audit = audit_neighbour_selection(
            neighbour_table=table,
            query_id="X",
            n_neighbours=5,
        )
        self.assertEqual(audit.loc[0, "status"], "query_not_found_in_neighbour_table")

    def test_audit_reports_schema_problem(self) -> None:
        """Missing neighbour columns should be visible rather than silent.

        Returns:
            None. Assertions check the expected behaviour.
        """
        audit = audit_neighbour_selection(
            neighbour_table=pd.DataFrame({"foo": ["A"]}),
            query_id="A",
            n_neighbours=5,
        )
        self.assertEqual(audit.loc[0, "status"], "missing_query_column")


class TestV0235EndToEnd(unittest.TestCase):
    """Run small CLI and workflow integration tests."""

    def _write_input(self, path: Path) -> None:
        """Write a compact profile table with two controls and compounds.

        Args:
            path: File used for this test.

        Returns:
            None.
        """
        frame = pd.DataFrame(
            {
                "Metadata_Profile_Source": ["S1"] * 8,
                "Metadata_Plate": ["P1"] * 4 + ["P2"] * 4,
                "Metadata_Well": [
                    "A01",
                    "A02",
                    "B01",
                    "B02",
                    "A01",
                    "A02",
                    "B01",
                    "B02",
                ],
                "cpd_id": ["DMSO", "DMSO", "A", "A"] * 2,
                "cpd_type": ["DMSO", "DMSO", "compound", "compound"] * 2,
                "f1": [1.0, 1.0, 2.0, 2.1, 1.0, 1.0, 2.2, 2.3],
                "f2": [3.0, 3.0, 4.0, 4.1, 3.0, 3.0, 4.2, 4.3],
                "f3": [0.0, 0.0, 1.0, 1.1, 0.0, 0.0, 1.2, 1.3],
            }
        )
        frame.to_csv(path, sep="\t", index=False)

    def test_preprocess_function_end_to_end_outputs_new_audits(self) -> None:
        """The Python workflow should expose all new production audit tables.

        Returns:
            None. Assertions check the expected behaviour.
        """
        frame = pd.DataFrame(
            {
                "Metadata_Plate": ["P1"] * 6,
                "cpd_id": ["DMSO", "DMSO", "A", "A", "empty", "empty"],
                "cpd_type": ["DMSO", "DMSO", "compound", "compound", "empty", "empty"],
                "f1": [1.0, 1.0 + 1e-10, 2.0, 2.1, 1.0, 1.0],
                "f2": [3.0, 3.0, 4.0, 4.1, 3.0, 3.0],
            }
        )
        result = preprocess_profiles(
            data_frame=frame,
            metadata_columns=["Metadata_Plate", "cpd_id", "cpd_type"],
            reference_normalisation_method="robust_z",
            reference_column="cpd_type",
            reference_values=["DMSO"],
            reference_group_columns=["Metadata_Plate"],
            reference_minimum_scale_absolute=1e-3,
            reference_normalised_value_clip=25.0,
            replicate_group_columns=["cpd_id"],
            replicate_excluded_group_values=["empty"],
            replicate_max_pairs_per_group=2,
            batch_correction_method="none",
            remove_correlated=False,
        )
        self.assertIn("transformation_value_diagnostics", result)
        self.assertIn("replicate_group_audit", result)
        after = result["before_after_replicate_summary"].loc[
            result["before_after_replicate_summary"]["stage"].eq("after_batch_correction")
        ]
        self.assertEqual(after.iloc[0]["status"], "not_applicable_no_batch_correction")

    def test_cli_preprocess_aggregate_and_classical(self) -> None:
        """A small real-file pipeline should run across three command-line modes.

        Returns:
            None. Assertions check the expected behaviour.
        """
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "profiles.tsv"
            preprocess_dir = root / "preprocess"
            aggregate_dir = root / "aggregate"
            classical_dir = root / "classical"
            self._write_input(input_path)
            environment = {"PYTHONPATH": str(Path.cwd())}
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "cpatk.cli.preprocess",
                    "--input_table",
                    str(input_path),
                    "--output_dir",
                    str(preprocess_dir),
                    "--metadata_columns",
                    "Metadata_Profile_Source,Metadata_Plate,Metadata_Well,cpd_id,cpd_type",
                    "--reference_normalisation_method",
                    "robust_z",
                    "--reference_column",
                    "cpd_type",
                    "--reference_values",
                    "DMSO",
                    "--reference_group_columns",
                    "Metadata_Plate",
                    "--reference_minimum_scale_absolute",
                    "0.001",
                    "--reference_normalised_value_clip",
                    "25",
                    "--replicate_group_columns",
                    "cpd_id",
                    "--replicate_max_pairs_per_group",
                    "10",
                    "--disable_correlation_filter",
                    "--disable_plots",
                    "--disable_html_report",
                ],
                check=True,
                cwd=Path.cwd(),
                env={**dict(__import__("os").environ), **environment},
            )
            preprocessed = (
                preprocess_dir / "preprocessed.parquet"
                if (preprocess_dir / "preprocessed.parquet").exists()
                else preprocess_dir / "preprocessed.tsv.gz"
            )
            self.assertTrue(preprocessed.exists())
            self.assertTrue((preprocess_dir / "transformation_value_diagnostics.tsv").exists())
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "cpatk.cli.aggregate",
                    "--input_table",
                    str(preprocessed),
                    "--output_dir",
                    str(aggregate_dir),
                    "--group_columns",
                    "Metadata_Profile_Source,Metadata_Plate,Metadata_Well,cpd_id",
                    "--preserve_metadata_columns",
                    "cpd_type",
                    "--positive_column",
                    "cpd_id",
                    "--output_format",
                    "tsv.gz",
                ],
                check=True,
                cwd=Path.cwd(),
                env={**dict(__import__("os").environ), **environment},
            )
            aggregate_path = aggregate_dir / "aggregated_profiles.tsv.gz"
            self.assertTrue(aggregate_path.exists())
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "cpatk.cli.classical",
                    "--input_table",
                    str(aggregate_path),
                    "--output_dir",
                    str(classical_dir),
                    "--metadata_columns",
                    (
                        "Metadata_Profile_Source,Metadata_Plate,Metadata_Well,"
                        "cpd_id,cpd_type,n_input_profiles"
                    ),
                    "--id_column",
                    "cpd_id",
                    "--n_clusters",
                    "2",
                    "--n_neighbours",
                    "2",
                    "--threads",
                    "1",
                ],
                check=True,
                cwd=Path.cwd(),
                env={**dict(__import__("os").environ), **environment},
            )
            self.assertTrue((classical_dir / "pca_quality_warnings.tsv").exists())
            self.assertTrue((classical_dir / "classical_matrix_diagnostics.tsv").exists())


if __name__ == "__main__":
    unittest.main()
