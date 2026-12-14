"""Regression tests for runtime and assets."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import cpatk
from cpatk.cli.batch import main as batch_main
from cpatk.clipn_adapter import LatentAdapterConfig, write_latent_plots
from cpatk.metadata_validation import run_metadata_validation_workflow
from cpatk.runtime_info import collect_runtime_info


class TestReleaseMetadata(unittest.TestCase):
    """Test the public package version."""

    def test_package_version(self) -> None:
        """The installed package should expose the maintenance release version.

        Returns:
            None. Assertions check the expected behaviour.
        """
        self.assertEqual(cpatk.__version__, "0.3.0")

    def test_runtime_provenance_is_tabular_and_complete(self) -> None:
        """Runtime provenance should expose the resolved interpreter and version.

        Returns:
            None. Assertions check the expected behaviour.
        """
        table = collect_runtime_info()
        values = table.set_index("item")["value"]
        self.assertEqual(values["cpatk_version"], "0.3.0")
        self.assertTrue(Path(values["python_executable"]).is_absolute())
        self.assertIn("package_numpy", values.index)


class TestOptionalInteractivePlotting(unittest.TestCase):
    """Test graceful behaviour when optional Plotly output is unavailable."""

    def test_latent_plots_do_not_append_missing_interactive_path(self) -> None:
        """Static plots should survive an unavailable interactive writer.

        Returns:
            None. Assertions check the expected behaviour.
        """
        latent_table = pd.DataFrame(
            {
                "Dataset": ["a", "a", "b", "b"],
                "cpd_type": ["one", "two", "one", "two"],
                "latent_1": [0.0, 0.2, 1.0, 1.2],
                "latent_2": [0.1, 0.3, 1.1, 1.3],
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch(
                "cpatk.plotting.write_interactive_embedding_html",
                return_value=None,
            ):
                paths = write_latent_plots(
                    latent_table=latent_table,
                    output_dir=Path(temp_dir),
                    config=LatentAdapterConfig(),
                )
            self.assertTrue(paths)
            self.assertTrue(all(isinstance(path, Path) for path in paths))
            self.assertTrue(all(path.exists() for path in paths))
            self.assertFalse(any(path.suffix == ".html" for path in paths))


class TestNewDatasetDocumentationAssets(unittest.TestCase):
    """Test the metadata example supplied to first-time users."""

    def test_metadata_example_validates_without_key_warnings(self) -> None:
        """The documented example should produce clean assay and source keys.

        Returns:
            None. Assertions check the expected behaviour.
        """
        repository_root = Path(__file__).resolve().parents[1]
        metadata_path = repository_root / "examples" / "new_dataset_metadata_example.tsv"
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            tables = run_metadata_validation_workflow(
                metadata_table=metadata_path,
                output_dir=output_dir,
                plate_column="Metadata_Plate",
                well_column="Metadata_Well",
                source_plate_column="Metadata_Source_Plate",
                source_well_column="Metadata_Source_Well",
            )
            key_report = tables["metadata_key_validation"]
            self.assertTrue((key_report["status"] == "ok").all())
            self.assertEqual(tables["formatted_metadata"].shape[0], 8)
            self.assertTrue((output_dir / "metadata_validation_report.html").exists())
            self.assertTrue((output_dir / "formatted_metadata.tsv").exists())


class TestBatchHtmlReporting(unittest.TestCase):
    """Test the v0.3.0 batch-diagnostics HTML report."""

    def test_batch_cli_writes_html_report(self) -> None:
        """Batch diagnostics should be reviewable without opening a workbook.

        Returns:
            None. Assertions check the expected behaviour.
        """
        table = pd.DataFrame(
            {
                "Metadata_Batch": ["a"] * 6 + ["b"] * 6,
                "cpd_id": ["x", "x", "y", "y", "z", "z"] * 2,
                "feature_1": [0.0, 0.1, 1.0, 1.1, 2.0, 2.1] + [0.4, 0.5, 1.4, 1.5, 2.4, 2.5],
                "feature_2": [2.0, 2.1, 1.0, 1.1, 0.0, 0.1] + [2.4, 2.5, 1.4, 1.5, 0.4, 0.5],
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_path = root / "profiles.tsv"
            output_dir = root / "batch"
            table.to_csv(input_path, sep="\t", index=False)
            arguments = [
                "cpatk-batch",
                "--input_table",
                str(input_path),
                "--output_dir",
                str(output_dir),
                "--metadata_columns",
                "Metadata_Batch,cpd_id",
                "--batch_column",
                "Metadata_Batch",
                "--columns_to_test",
                "Metadata_Batch,cpd_id",
            ]
            with patch.object(sys, "argv", arguments):
                batch_main()
            report_path = output_dir / "batch_report.html"
            self.assertTrue(report_path.exists())
            report_text = report_path.read_text(encoding="utf-8")
            self.assertIn("CPATK batch and domain diagnostics", report_text)
            self.assertIn("Cross-validated batch prediction", report_text)


if __name__ == "__main__":
    unittest.main()
