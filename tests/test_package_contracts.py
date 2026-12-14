"""Regression tests for package contracts."""

from __future__ import annotations

import ast
import inspect
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from cpatk.aggregation import aggregate_profile_table
from cpatk.clipn_adapter import (
    LatentAdapterConfig,
    latent_backend_namespace,
    run_native_compound_holdout_validation,
)
from cpatk.contrastive import (
    NativeContrastiveConfig,
    augment_contrastive_batch,
    calculate_validation_to_train_retrieval,
    chance_corrected_rate,
    expected_random_same_label_rate,
    make_stratified_validation_split,
    sample_positive_batch_with_audit,
    validate_native_contrastive_config,
)
from cpatk.latent_adapter import backend_run_succeeded

try:
    import torch

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only in broken environments
    torch = None
    TORCH_AVAILABLE = False


PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "cpatk"


class TestPackageDocumentation(unittest.TestCase):
    """Enforce complete Google-style function documentation across CPATK."""

    def test_all_functions_have_google_docstrings(self) -> None:
        """Every function must document purpose, parameters, and return values.

        Returns:
            None. Assertions check the expected behaviour.
        """
        failures: list[str] = []
        for path in sorted(PACKAGE_ROOT.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                doc = ast.get_docstring(node, clean=True)
                location = f"{path.relative_to(PACKAGE_ROOT.parent)}:{node.lineno}:{node.name}"
                if not doc:
                    failures.append(f"{location}: missing docstring")
                    continue
                vague_phrases = (
                    "Value supplied for",
                    "Input value defining",
                    "Calculated result produced by",
                    "Table containing the calculated results",
                    "Calculated floating-point value",
                    "Tuple containing the generated outputs",
                    "Dictionary containing the generated results",
                    "Flag controlling whether",
                    "Fraction controlling",
                    "Names of columns defining",
                    "Mapping from documented output names",
                    "Resolved or formatted text value",
                    "Tensor containing the calculated values",
                    "Validated configuration object controlling the operation",
                    "Directory containing or receiving input resources",
                    "Human-readable label used to identify a table in a report",
                    "Maximum allowed value or count for",
                )
                for phrase in vague_phrases:
                    if phrase in doc:
                        failures.append(
                            f"{location}: contains vague documentation phrase {phrase!r}"
                        )
                parameters = [
                    *node.args.posonlyargs,
                    *node.args.args,
                    *node.args.kwonlyargs,
                ]
                parameters = [
                    argument.arg for argument in parameters if argument.arg not in {"self", "cls"}
                ]
                if node.args.vararg is not None:
                    parameters.append("*" + node.args.vararg.arg)
                if node.args.kwarg is not None:
                    parameters.append("**" + node.args.kwarg.arg)
                if parameters:
                    if "Args:" not in doc:
                        failures.append(f"{location}: missing Args section")
                    for parameter in parameters:
                        pattern = f"{parameter}:"
                        plain_pattern = f"{parameter.lstrip('*')}:"
                        if pattern not in doc and plain_pattern not in doc:
                            failures.append(f"{location}: parameter {parameter!r} is undocumented")
                has_yield = any(
                    isinstance(child, (ast.Yield, ast.YieldFrom)) for child in ast.walk(node)
                )
                required_section = "Yields:" if has_yield else "Returns:"
                if required_section not in doc:
                    failures.append(
                        f"{location}: missing {required_section.splitlines()[0]} section"
                    )
        self.assertFalse(failures, "\n" + "\n".join(failures[:100]))

    def test_public_contrastive_functions_have_specific_docstrings(self) -> None:
        """Core contrastive APIs must explain their scientific purpose clearly.

        Returns:
            None. Assertions check the expected behaviour.
        """
        functions = [
            validate_native_contrastive_config,
            sample_positive_batch_with_audit,
            calculate_validation_to_train_retrieval,
            expected_random_same_label_rate,
            chance_corrected_rate,
        ]
        for function in functions:
            doc = inspect.getdoc(function) or ""
            self.assertGreater(len(doc), 180, function.__name__)
            self.assertIn("Args:", doc)
            self.assertIn("Returns:", doc)


class TestContrastiveConfigurationAndSampling(unittest.TestCase):
    """Test defensive validation and domain-aware sampling."""

    def test_config_validation_rejects_inconsistent_values(self) -> None:
        """Invalid training settings should fail before model allocation.

        Returns:
            None. Assertions check the expected behaviour.
        """
        with self.assertRaises(ValueError):
            validate_native_contrastive_config(
                config=NativeContrastiveConfig(
                    batch_size=4,
                    positives_per_label=5,
                )
            )
        with self.assertRaises(ValueError):
            validate_native_contrastive_config(
                config=NativeContrastiveConfig(
                    cross_domain_positive_fraction=1.5,
                )
            )

    def test_domain_aware_sampler_uses_cross_domain_pairs(self) -> None:
        """Eligible positive groups should span domains when requested.

        Returns:
            None. Assertions check the expected behaviour.
        """
        labels = np.asarray([0, 0, 1, 1], dtype=int)
        domains = np.asarray(["A", "B", "A", "B"], dtype=object)
        batch, audit = sample_positive_batch_with_audit(
            labels=labels,
            indices=np.arange(4),
            batch_size=4,
            positives_per_label=2,
            domains=domains,
            cross_domain_positive_fraction=1.0,
            rng=np.random.default_rng(7),
        )
        self.assertEqual(batch.shape[0], 4)
        self.assertEqual(audit["n_cross_domain_positive_groups"], 2)
        for label in np.unique(labels[batch]):
            sampled_domains = set(domains[batch][labels[batch] == label])
            self.assertEqual(sampled_domains, {"A", "B"})

    def test_domain_aware_validation_preserves_domain_diversity(self) -> None:
        """Repeated labels should retain multiple domains in training where possible.

        Returns:
            None. Assertions check the expected behaviour.
        """
        labels = np.repeat(np.arange(3), 4)
        domains = np.tile(np.asarray(["A", "A", "B", "B"]), 3)
        train, validation, report = make_stratified_validation_split(
            labels=labels,
            domains=domains,
            validation_fraction=0.25,
            random_state=11,
        )
        self.assertTrue(train.any())
        self.assertTrue(validation.any())
        self.assertTrue(report["domain_aware"].all())
        self.assertTrue((report["n_train_domains"] >= 2).all())

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is required for augmentation tests.")
    def test_augmentation_validates_parameters(self) -> None:
        """Training augmentations should reject unsafe parameter values.

        Returns:
            None. Assertions check the expected behaviour.
        """
        values = torch.ones((4, 3), dtype=torch.float32)
        with self.assertRaises(ValueError):
            augment_contrastive_batch(
                values=values,
                feature_dropout_fraction=1.0,
                gaussian_noise_std=0.0,
            )
        with self.assertRaises(ValueError):
            augment_contrastive_batch(
                values=values,
                feature_dropout_fraction=0.0,
                gaussian_noise_std=-0.1,
            )


class TestRetrievalDiagnostics(unittest.TestCase):
    """Test chance correction and held-out retrieval diagnostics."""

    def test_random_expectation_and_chance_correction(self) -> None:
        """Chance metrics should use the observed label-frequency distribution.

        Returns:
            None. Assertions check the expected behaviour.
        """
        labels = np.asarray(["A", "A", "B", "B"], dtype=object)
        expected = expected_random_same_label_rate(labels=labels)
        self.assertAlmostEqual(expected, 1.0 / 3.0)
        fold, adjusted = chance_corrected_rate(observed=2.0 / 3.0, expected=expected)
        self.assertAlmostEqual(fold, 2.0)
        self.assertAlmostEqual(adjusted, 0.5)

    def test_validation_to_train_retrieval_is_strict(self) -> None:
        """Validation queries should retrieve only from the training partition.

        Returns:
            None. Assertions check the expected behaviour.
        """
        latent = np.asarray(
            [
                [1.0, 0.0],
                [0.95, 0.05],
                [0.0, 1.0],
                [0.05, 0.95],
            ]
        )
        labels = np.asarray(["A", "A", "B", "B"], dtype=object)
        domains = np.asarray(["D1", "D2", "D1", "D2"], dtype=object)
        summary, neighbours = calculate_validation_to_train_retrieval(
            latent=latent,
            labels=labels,
            train_mask=np.asarray([True, False, True, False]),
            validation_mask=np.asarray([False, True, False, True]),
            domains=domains,
            n_neighbours=1,
            n_jobs=1,
        )
        self.assertEqual(summary.loc[0, "status"], "ok")
        self.assertAlmostEqual(
            float(summary.loc[0, "top1_same_positive_label_rate"]),
            1.0,
        )
        self.assertEqual(set(neighbours["query_index"]), {1, 3})
        self.assertEqual(set(neighbours["neighbour_index"]), {0, 2})


class TestAggregationAndHoldoutPolicies(unittest.TestCase):
    """Test metadata aggregation and control-aware holdout selection."""

    def test_nonconstant_metadata_is_dropped_and_audited(self) -> None:
        """Ambiguous metadata must not be silently copied into aggregated rows.

        Returns:
            None. Assertions check the expected behaviour.
        """
        frame = pd.DataFrame(
            {
                "compound": ["A", "A", "B", "B"],
                "source": ["S1", "S1", "S1", "S1"],
                "well": ["A01", "A02", "B01", "B01"],
                "feature_1": [1.0, 3.0, 4.0, 6.0],
            }
        )
        aggregated, audit = aggregate_profile_table(
            data_frame=frame,
            group_columns=["source", "compound"],
            feature_columns=["feature_1"],
            preserve_metadata_columns=["well"],
            metadata_preservation_policy="drop_nonconstant_columns",
        )
        self.assertNotIn("well", aggregated.columns)
        self.assertEqual(
            audit.loc[0, "dropped_nonconstant_metadata_columns"],
            "well",
        )
        with self.assertRaises(ValueError):
            aggregate_profile_table(
                data_frame=frame,
                group_columns=["source", "compound"],
                feature_columns=["feature_1"],
                preserve_metadata_columns=["well"],
                metadata_preservation_policy="error",
            )

    def test_holdout_excludes_controls_and_large_groups(self) -> None:
        """Control-like and oversized groups must be ineligible for holdout.

        Returns:
            None. Assertions check the expected behaviour.
        """
        metadata = pd.DataFrame(
            {
                "Dataset": ["D"] * 18,
                "Sample": np.arange(18),
                "cpd_id": ["DMSO"] * 6 + ["empty"] * 4 + ["A"] * 4 + ["B"] * 4,
            }
        )
        cleaned = {"D": pd.DataFrame(np.ones((18, 2)), columns=["f1", "f2"])}
        config = LatentAdapterConfig(
            run_compound_holdout_validation=True,
            compound_holdout_column="cpd_id",
            compound_holdout_min_profiles=2,
            compound_holdout_max_profiles_per_group=5,
            compound_holdout_excluded_values=["DMSO", "empty"],
        )
        outputs = run_native_compound_holdout_validation(
            cleaned=cleaned,
            metadata=metadata,
            config=config,
        )
        report = outputs["compound_holdout_validation_group_report"].set_index("holdout_group")
        self.assertTrue(report.loc["DMSO", "excluded_from_holdout"])
        self.assertTrue(report.loc["empty", "excluded_from_holdout"])
        self.assertTrue(report.loc["DMSO", "excluded_too_many_profiles"])
        self.assertTrue(report.loc["A", "eligible_for_holdout"])

    def test_public_latent_adapter_facade(self) -> None:
        """The current adapter facade should expose status parsing safely.

        Returns:
            None. Assertions check the expected behaviour.
        """
        status = pd.DataFrame({"backend_run": ["success"]})
        self.assertTrue(backend_run_succeeded(run_status=status))

    def test_backend_namespace_is_unambiguous(self) -> None:
        """Native and external latent backends must use distinct namespaces.

        Returns:
            None. Assertions check the expected behaviour.
        """
        self.assertEqual(
            latent_backend_namespace(backend_module="cpatk_contrastive"),
            "contrastive_learning",
        )
        self.assertEqual(
            latent_backend_namespace(backend_module="clipn"),
            "external_clipn",
        )


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is required for the native CLI test.")
class TestContrastiveCommandEndToEnd(unittest.TestCase):
    """Exercise the installed native contrastive command from files to report."""

    def test_native_cli_writes_only_native_namespace(self) -> None:
        """The native CLI should complete and avoid CLIPn-named output files.

        Returns:
            None. Assertions check the expected behaviour.
        """
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset_args: list[str] = []
            for dataset_index, dataset in enumerate(("D1", "D2")):
                records: list[dict[str, object]] = []
                for compound_index, compound in enumerate(("A", "B", "C", "D")):
                    centre = np.zeros(6, dtype=float)
                    centre[compound_index] = 2.5
                    for replicate in range(2):
                        values = centre + rng.normal(0.0, 0.08, size=6)
                        record: dict[str, object] = {
                            "cpd_id": compound,
                            "cpd_type": "compound",
                            "Metadata_Plate": f"P{dataset_index + 1}",
                            "Metadata_Well": f"{chr(65 + compound_index)}{replicate + 1:02d}",
                        }
                        record.update(
                            {f"feature_{index}": value for index, value in enumerate(values)}
                        )
                        records.append(record)
                path = root / f"{dataset}.tsv"
                pd.DataFrame.from_records(records).to_csv(path, sep="\t", index=False)
                dataset_args.extend(["--dataset", f"{dataset}={path}"])
            output_dir = root / "out"
            command = [
                sys.executable,
                "-m",
                "cpatk.cli.contrastive",
                *dataset_args,
                "--output_dir",
                str(output_dir),
                "--latent_dim",
                "2",
                "--epochs",
                "2",
                "--validation_fraction",
                "0.25",
                "--native_hidden_dims",
                "12",
                "--native_batch_size",
                "8",
                "--native_positives_per_label",
                "2",
                "--native_eval_batches",
                "1",
                "--native_steps_per_epoch",
                "1",
                "--native_device",
                "cpu",
                "--threads",
                "1",
                "--n_neighbours",
                "2",
            ]
            completed = subprocess.run(
                command,
                cwd=Path(__file__).resolve().parents[1],
                check=False,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(
                completed.returncode,
                0,
                msg=completed.stdout + "\n" + completed.stderr,
            )
            self.assertTrue((output_dir / "contrastive_learning_latent.tsv.gz").exists())
            self.assertTrue(
                (output_dir / "contrastive_learning_validation_to_train_summary.tsv").exists()
            )
            self.assertFalse((output_dir / "clipn_latent.tsv.gz").exists())
            self.assertTrue((output_dir / "contrastive_learning_report.html").exists())


if __name__ == "__main__":
    unittest.main()
