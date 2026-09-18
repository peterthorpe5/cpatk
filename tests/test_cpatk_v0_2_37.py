"""Regression and end-to-end tests for CPATK v0.2.37."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from cpatk.synthetic_latent import build_internal_contrastive_validation_metrics

try:
    import torch  # noqa: F401

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - broken optional dependency environments
    TORCH_AVAILABLE = False


class TestOptionalTorchDependency(unittest.TestCase):
    """Test that classical CPATK imports remain usable without PyTorch."""

    def test_contrastive_module_imports_without_torch(self) -> None:
        """Import should succeed and defer a clear error until model use."""
        module_name = "cpatk._contrastive_without_torch_test"
        module_path = Path(__file__).resolve().parents[1] / "cpatk" / "contrastive.py"
        spec = importlib.util.spec_from_file_location(
            name=module_name,
            location=module_path,
        )
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec=spec)
        previous_module = sys.modules.get(module_name)
        sys.modules[module_name] = module
        try:
            with mock.patch.dict(in_dict=sys.modules, values={"torch": None}):
                spec.loader.exec_module(module)
            status = module.get_native_contrastive_status()
            self.assertFalse(bool(status.loc[0, "available"]))
            with self.assertRaisesRegex(ImportError, "PyTorch could not be imported"):
                module.ContrastiveEncoder(
                    input_dim=4,
                    latent_dim=2,
                    hidden_dims=[8],
                )
        finally:
            if previous_module is None:
                sys.modules.pop(module_name, None)
            else:
                sys.modules[module_name] = previous_module


class TestInternalSyntheticValidationMetrics(unittest.TestCase):
    """Test that synthetic summaries use the model's real held-out split."""

    def test_ground_truth_metrics_use_native_internal_neighbours(self) -> None:
        """Ground-truth retrieval must be calculated from native split indices."""
        latent = pd.DataFrame(
            {
                "latent_1": [1.0, 0.9, 0.0, 0.1],
                "latent_2": [0.0, 0.1, 1.0, 0.9],
                "cpd_id": ["A", "A", "B", "B"],
                "training_cpd_id": ["A", "X", "B", "B"],
                "cpd_type": ["M1", "M1", "M2", "M2"],
                "Dataset": ["D1", "D2", "D1", "D2"],
                "synthetic_batch": ["B1", "B2", "B1", "B2"],
            }
        )
        neighbours = pd.DataFrame(
            {
                "query_index": [1, 3],
                "neighbour_index": [0, 2],
                "rank": [1, 1],
                "distance": [0.01, 0.01],
            }
        )
        membership = pd.DataFrame(
            {"contrastive_split": ["train", "validation", "train", "validation"]}
        )
        summary = pd.DataFrame(
            {
                "n_train": [2],
                "n_validation": [2],
                "n_neighbours": [1],
                "random_expected_same_positive_label_rate": [0.25],
            }
        )
        metrics, enriched = build_internal_contrastive_validation_metrics(
            latent=latent,
            validation_neighbours=neighbours,
            validation_summary=summary,
            split_membership=membership,
        )
        pivot = metrics.set_index("metric")["value"]
        self.assertAlmostEqual(
            float(pivot["validation_to_train_top1_same_compound_rate"]), 1.0
        )
        self.assertAlmostEqual(
            float(pivot["validation_to_train_random_expected_same_compound_rate"]),
            0.5,
        )
        self.assertTrue(enriched["metric_source"].eq("native_internal_split").all())
        self.assertTrue(enriched["same_cpd_id"].all())

    def test_invalid_native_indices_fail_defensively(self) -> None:
        """Out-of-range native neighbour indices must raise a clear error."""
        latent = pd.DataFrame({"latent_1": [0.0], "cpd_id": ["A"]})
        neighbours = pd.DataFrame(
            {"query_index": [2], "neighbour_index": [0], "rank": [1]}
        )
        with self.assertRaisesRegex(ValueError, "out-of-range"):
            build_internal_contrastive_validation_metrics(
                latent=latent,
                validation_neighbours=neighbours,
                validation_summary=pd.DataFrame(),
            )


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is required for the benchmark test.")
class TestSyntheticBenchmarkEndToEnd(unittest.TestCase):
    """Exercise a native synthetic run from command line to decision table."""

    def test_top_level_native_metric_matches_training_split(self) -> None:
        """Scenario decisions must use the genuine internal held-out metric."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "benchmark"
            command = [
                sys.executable,
                "-m",
                "cpatk.cli.synthetic_latent_benchmark",
                "--output_dir",
                str(output_dir),
                "--benchmark_mode",
                "quick",
                "--scenarios",
                "no_biology_negative_control",
                "--n_compounds",
                "12",
                "--n_moa_classes",
                "3",
                "--n_batches",
                "2",
                "--n_datasets",
                "2",
                "--replicates_per_compound_dataset",
                "3",
                "--n_features",
                "24",
                "--n_informative_features",
                "8",
                "--latent_dim",
                "4",
                "--epochs",
                "2",
                "--batch_size",
                "24",
                "--steps_per_epoch",
                "1",
                "--validation_fraction",
                "0.25",
                "--hidden_dims",
                "16",
                "--n_neighbours",
                "2",
                "--threads",
                "1",
            ]
            completed = subprocess.run(
                command,
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                check=False,
                timeout=180,
            )
            self.assertEqual(
                completed.returncode,
                0,
                msg=completed.stdout + "\n" + completed.stderr,
            )
            scenario_dir = output_dir / "no_biology_negative_control"
            metrics = pd.read_csv(
                scenario_dir / "scenario_metric_summary.tsv", sep="\t"
            )
            native = metrics.loc[
                metrics["method"].eq("cpatk_contrastive")
                & metrics["metric"].eq("validation_to_train_top1_same_compound_rate")
            ]
            self.assertEqual(native.shape[0], 1)
            self.assertEqual(native.iloc[0]["metric_source"], "native_internal_split")
            self.assertTrue(
                (
                    scenario_dir
                    / "contrastive_learning_posthoc_embedding_split_summary.tsv"
                ).exists()
            )
            self.assertFalse(
                metrics["method"].eq("cpatk_contrastive_posthoc_embedding_split").any()
            )
            training = pd.read_csv(
                scenario_dir / "contrastive_learning_training_summary.tsv",
                sep="\t",
            )
            self.assertGreater(
                int(training.iloc[0]["validation_to_train_n_validation"]), 0
            )
            self.assertTrue(
                (scenario_dir / "contrastive_learning_split_membership.tsv.gz").exists()
            )


class TestAutoCollectionShells(unittest.TestCase):
    """Check that production Slurm scripts automatically collect review bundles."""

    def test_all_validation_shells_call_matching_collectors(self) -> None:
        """Synthetic, malaria, and mitotox scripts must auto-run collectors."""
        root = Path(__file__).resolve().parents[1]
        expected = {
            "run_cpatk_v0_2_37_comprehensive_synthetic_latent_validation_slurm.sh": (
                "collect_cpatk_v0_2_37_synthetic_validation_bundle.sh"
            ),
            "run_malaria_cpatk_v0_2_37_fast_tmp_parquet_slurm.sh": (
                "collect_cpatk_v0_2_37_individual_review_bundle.sh"
            ),
            "run_mitotox_cpatk_v0_2_37_fast_tmp_parquet_slurm.sh": (
                "collect_cpatk_v0_2_37_individual_review_bundle.sh"
            ),
        }
        for script_name, collector_name in expected.items():
            text = (root / script_name).read_text(encoding="utf-8")
            self.assertIn("AUTO_COLLECT_REVIEW_BUNDLE", text, script_name)
            self.assertIn(collector_name, text, script_name)
            completed = subprocess.run(
                ["bash", "-n", str(root / script_name)],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
