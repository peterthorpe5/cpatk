"""Ground-truth tests for raw-assay simulations, experimental units and HTML outputs."""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import pytest

from cpatk import assay_examples, assay_validation, cell_health, project, workflow_support
from cpatk.plate_retrieval import blocked_retrieval


@pytest.mark.parametrize("design", list(assay_examples.DESIGNS))
def test_simulated_assay_contract(tmp_path, design):
    """Check each experimental design through its normal raw-to-report entry point.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        design: Assay design to generate, including any intended confounding.

    Returns:
        None. Assertions check the expected behaviour.
    """
    data = tmp_path / "raw"
    config = assay_examples.generate_dataset(output_dir=data, design=design, seed=13)
    report = project.analyse_project(config_path=config, output_dir=tmp_path / "results")
    outcome = assay_validation.verify_assay(dataset=data, analysis=report.parent)
    assert outcome["sites"] == (160 if design == "missing_sites" else 192)
    assert outcome["scored"] == (
        0 if design == "plate_confounded" else 60 if design == "control_plate" else 80
    )
    assert outcome["wells"] == 96
    assert bool(outcome["sparse_sites"]) == (design == "sparse_cells")
    assert bool(outcome["responding_nuclei"]) == (design == "rare_phenotype")
    assert ("Metadata_Time_h" in pd.read_table(data / "metadata.tsv")) == (design == "time_course")
    assert ("Metadata_Donor" in pd.read_table(data / "metadata.tsv")) == (
        design == "donor_response"
    )
    assert ("source_2" in json.loads(config.read_text())["sources"]) == (design == "paired_exports")
    html = report.read_text()
    assert "top-one retrieval" in html or "No well had a supported" in html
    assert "report.css" not in html and "Metadata_Well" in html
    if design == "dose_series":
        assert outcome["top1"] > 0.7
    if design == "plate_confounded":
        assert "80 eligible wells were unscored" in html


def test_generator_reproducibility_and_cli(tmp_path, monkeypatch):
    """Independent runs under one seed reproduce every raw value and leave existing data intact.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    for run in ("a", "b"):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "generate",
                "--design",
                "missing_sites",
                "--seed",
                "5",
                "--output-dir",
                str(tmp_path / run),
            ],
        )
        assay_examples.main()
    for left in (tmp_path / "a").rglob("*"):
        if left.is_file():
            assert (
                left.read_bytes()
                == (tmp_path / "b" / left.relative_to(tmp_path / "a")).read_bytes()
            )
    with pytest.raises(FileExistsError):
        assay_examples.main()
    with pytest.raises(ValueError):
        assay_examples.generate_dataset(output_dir=tmp_path / "c", design="bad_name", seed=0)
    with pytest.raises(ValueError):
        assay_examples.simulate_plate(
            design="dose_series",
            plate_index=9,
            rng=np.random.default_rng(1),
            signatures=np.ones((6, 8)),
        )


def test_query_denominators_ties_and_unavailable_data():
    """Tied neighbours get fractional credit, absent labels remain explicitly unscored.

    Returns:
        None. Assertions check the expected behaviour.
    """
    wells = pd.DataFrame(
        {
            "Metadata_Plate": ["p", "q", "q", "q", "p", "p", "p"],
            "Metadata_Well": ["A01", "A01", "A02", "A03", "A02", "A03", "A04"],
            "id": ["a", "a", "b", "b", "c", "vehicle", None],
            "area": [0.0, 0, 0, 4, 8, 0, 4],
        }
    )
    options = dict(
        wells=wells,
        features=["area"],
        label="id",
        block="Metadata_Plate",
        exclude_labels=("VEHICLE",),
    )
    queries = blocked_retrieval(**options)
    assert queries.loc[0, "expected"] == pytest.approx(1 / 3)
    assert queries.loc[0, "top1_credit"] == 0.5
    assert queries.loc[4:, "status"].tolist() == [
        "unseen_label",
        "excluded",
        "missing_label_or_block",
    ]
    alternate = blocked_retrieval(**options, exclude_same_position=True)
    assert alternate.loc[0, "status"] == "unseen_label" and alternate.loc[0, "n_candidates"] == 2
    with pytest.raises(ValueError, match="unique"):
        blocked_retrieval(**{**options, "wells": pd.concat([wells, wells])})
    with pytest.raises(ValueError, match="features"):
        blocked_retrieval(**{**options, "features": ["id"]})
    single = blocked_retrieval(**{**options, "wells": wells.iloc[[0]]})
    assert single.loc[0, "status"] == "no_candidates"
    constant = blocked_retrieval(**{**options, "wells": wells.assign(area=0)})
    assert constant.loc[0, "status"] == "no_usable_features"
    missing = wells.copy()
    missing.loc[0, "area"] = np.nan
    assert (
        blocked_retrieval(**{**options, "wells": missing}).loc[0, "status"]
        == "no_query_measurements"
    )


def test_project_configuration_and_failed_run(tmp_path, monkeypatch):
    """Validate source paths, mandatory keys and incomplete well annotation before publishing.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    config = assay_examples.generate_dataset(
        output_dir=tmp_path / "data", design="dose_series", seed=7
    )
    current = json.loads(config.read_text())
    invalid = tmp_path / "bad.json"
    invalid.write_text(json.dumps({**current, "typo": True}))
    with pytest.raises(ValueError, match="keys"):
        project.load_project(path=invalid)
    with pytest.raises(ValueError, match="outside"):
        project.analyse_project(
            config_path=config, output_dir=config.parent / "raw/source_1/derived"
        )
    mapping = config.parent / current["metadata"]
    pd.read_table(mapping).iloc[1:].to_csv(mapping, sep="\t", index=False)
    dest = tmp_path / "bad_run"
    monkeypatch.setattr(sys, "argv", ["run", "--config", str(config), "--output-dir", str(dest)])
    with pytest.raises(ValueError, match="matched"):
        project.main()
    assert "failed" in (dest / "run_status.tsv").read_text()
    assert not (dest / "index.html").exists()


def test_suite_cli_and_corrupted_truth(tmp_path, monkeypatch):
    """Check summary denominators and verify that altered expected data fails the benchmark.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    root = tmp_path / "benchmark"
    monkeypatch.setattr(
        sys,
        "argv",
        ["validate", "--output-dir", str(root), "--seeds", "3", "--designs", "plate_confounded"],
    )
    assay_validation.main()
    summary = pd.read_table(root / "assay_runs.tsv")
    assert summary.loc[0, "eligible"] == 80 and pd.isna(summary.loc[0, "top1"])
    data = root / "plate_confounded/seed_3/data"
    source = data / "truth/images.tsv"
    truth = pd.read_table(source)
    truth.loc[0, "n_nuclei"] += 1
    truth.to_csv(source, sep="\t", index=False)
    with pytest.raises(ValueError, match="disagrees"):
        assay_validation.verify_assay(dataset=data, analysis=data.parent / "analysis")
    with pytest.raises(ValueError):
        assay_validation.validate_assays(output_dir=tmp_path / "invalid", designs=[], seeds=[3])


def test_public_example_cli(tmp_path, monkeypatch):
    """Score a local three-plate fixture through the same reader used for the published study.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    plates = ["P0", "P1", "P2"]
    monkeypatch.setattr(cell_health, "PLATES", plates)
    for p in plates:
        directory = tmp_path / p
        directory.mkdir()
        table = pd.DataFrame(
            {
                "Image_Metadata_Plate": p,
                "Image_Metadata_Well": ["A01", "A02", "A03", "A04"],
                "Metadata_cell_line": "example",
                "Metadata_pert_name": ["A", "A", "B", "B"],
                "Cells_AreaShape_Area": [0, 0, 4, 4],
            }
        )
        table.to_csv(directory / f"{p}_augmented.csv.gz", index=False)
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys, "argv", ["example", "--data-dir", str(tmp_path), "--output-dir", str(out)]
    )
    cell_health.main()
    assert pd.read_table(out / "public_retrieval.tsv")["top1"].tolist() == [1, 1]
    assert pd.read_table(out / "public_inputs.tsv")["sha256"].str.len().eq(64).all()


def test_workflow_file_operations(tmp_path, monkeypatch):
    """Check bounded previews, label ambiguity, source manifests and review collection.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    table = pd.DataFrame(
        {"Metadata_Profile_Source": ["a", "b"], "cpd_id": ["one", "two"], "phen": ["x", "y"]}
    )
    src = tmp_path / "matrix.tsv.gz"
    table.to_csv(src, sep="\t", index=False)
    out = tmp_path / "preview.tsv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "support",
            "--action",
            "preview",
            "--source",
            str(src),
            "--target",
            str(out),
            "--lines",
            "2",
        ],
    )
    workflow_support.main()
    assert len(pd.read_table(out)) == 1
    workflow_support.split_sources(source=src, target=tmp_path)
    assert pd.read_table(tmp_path / "contrastive_learning_datasets.tsv")["dataset"].tolist() == [
        "a",
        "b",
    ]
    workflow_support.phenotype_labels(source=src, target=out, column="phen")
    assert pd.read_table(out).to_dict("list") == {"cpd_id": ["one", "two"], "label": ["x", "y"]}
    table.assign(cpd_id="one").to_csv(src, sep="\t", index=False)
    with pytest.raises(ValueError, match="unambiguous"):
        workflow_support.phenotype_labels(source=src, target=out, column="phen")
    scenario = tmp_path / "case"
    scenario.mkdir()
    pd.DataFrame({"top1": [0.5]}).to_csv(
        scenario / "scenario_metric_summary.tsv", sep="\t", index=False
    )
    workflow_support.collect_tables(source=tmp_path, target=tmp_path / "bundle")
    assert (
        pd.read_table(tmp_path / "bundle/combined_tables/all_scenario_metric_summary.tsv").loc[
            0, "scenario_dir"
        ]
        == "case"
    )
