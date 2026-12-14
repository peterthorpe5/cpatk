"""Behavioural tests for the standalone tools and their documented outputs."""

from __future__ import annotations

import importlib
import sys
from importlib.metadata import distribution

import numpy as np
import pandas as pd
import pytest


@pytest.mark.parametrize(
    "entry",
    sorted(distribution("cpatk").entry_points, key=lambda e: e.name),
    ids=lambda entry: entry.name,
)
def test_installed_commands_offer_help(entry, monkeypatch, capsys):
    """Every installed tool accepts --help without inputs or side effects.

    Args:
        entry: Command entry point under test.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.
        capsys: Captured standard output and error streams.

    Returns:
        None. Assertions check the expected behaviour.
    """
    monkeypatch.setattr(sys, "argv", [entry.name, "--help"])
    with pytest.raises(SystemExit) as stop:
        entry.load()()
    assert stop.value.code == 0
    assert "--help" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("tool", "flags", "output"),
    [
        (
            "aggregate",
            ["--group_columns", "Metadata_Plate,cpd_id", "--output_format", "tsv"],
            "aggregated_profiles.tsv",
        ),
        ("classical", ["--id_column", "cpd_id", "--n_clusters", "2"], "pca_explained_variance.tsv"),
        (
            "explain",
            ["--class_column", "cpd_id", "--n_repeats", "1"],
            "global_supervised_attribution/global_permutation_importance.tsv",
        ),
        (
            "layout",
            ["--well_column", "Metadata_Well", "--metric_columns", "Cells_AreaShape_Area"],
            "plate_layout_diagnostics.xlsx",
        ),
        (
            "ml",
            [
                "--class_column",
                "cpd_id",
                "--compare_models",
                "--models",
                "logistic_regression",
                "--n_splits",
                "2",
            ],
            "ml_classifier_report.html",
        ),
        (
            "preprocess",
            ["--protected_features", "Cells_AreaShape_Area"],
            "preprocessing_summary.tsv",
        ),
        (
            "stability",
            [
                "--replicate_group_columns",
                "cpd_id",
                "--n_clusters",
                "2",
                "--n_bootstraps",
                "2",
                "--n_permutations",
                "2",
            ],
            "consensus_matrix.tsv.gz",
        ),
        (
            "visualise",
            [
                "--id_column",
                "cpd_id",
                "--aggregate_by_id",
                "--colour_columns",
                "cpd_id",
                "--no_umap",
            ],
            "visualisation_report.html",
        ),
    ],
)
def test_analysis_commands_write_results(tool, flags, output, tmp_path, monkeypatch):
    """Run each parser and workflow on measured columns and inspect its expected result.

    Args:
        tool: Command under test.
        flags: Command options for this case.
        output: Destination for the example results.
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    rng = np.random.default_rng(14)
    table = pd.DataFrame(
        rng.normal(size=(36, 4)),
        columns=[
            "Cells_AreaShape_Area",
            "Cells_Texture_DNA",
            "Nuclei_Intensity_Mean",
            "Nuclei_AreaShape_Area",
        ],
    )
    table["Metadata_Plate"] = np.repeat(["p1", "p2"], 18)
    table["Metadata_Well"] = [f"A{i % 18 + 1:02d}" for i in range(36)]
    table["cpd_id"] = np.tile(["a", "b", "c", "d", "e", "f"], 6)
    source, out = tmp_path / "sites.tsv", tmp_path / "out"
    table.to_csv(source, sep="\t", index=False)
    monkeypatch.setattr(
        sys, "argv", [tool, "--input_table", str(source), "--output_dir", str(out), *flags]
    )
    importlib.import_module("cpatk.cli." + tool).main()
    file = out / output
    assert file.is_file() and file.stat().st_size > 0
    if output.endswith((".tsv", ".gz")):
        assert not pd.read_table(file).empty


def test_file_stage_commands(tmp_path, monkeypatch):
    """Build, inspect and combine exported profiles with locally restarted image numbers.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    from cpatk.assay_examples import generate_dataset
    from cpatk.cli import (
        build_profiles,
        combine_profiles,
        drift_qc,
        inspect,
        metadata,
        runtime_info,
        strategy_summary,
    )
    from cpatk.io import read_table

    config = generate_dataset(output_dir=tmp_path / "data", design="paired_exports", seed=2)
    data = config.parent
    for module, flags in [
        (metadata, ["--metadata_table", str(data / "metadata.tsv")]),
        (inspect, ["--input_dir", str(data / "raw/source_1")]),
        (
            drift_qc,
            [
                "--input_dir",
                str(data / "raw/source_1"),
                "--include_glob",
                "Nuclei.tsv",
                "--plot_top_n",
                "1",
            ],
        ),
    ]:
        out = tmp_path / module.__name__.split(".")[-1]
        monkeypatch.setattr(sys, "argv", ["tool", "--output_dir", str(out), *flags])
        module.main()
        assert list(out.glob("*.tsv"))
    matrices = []
    for name in ("source_1", "source_2"):
        out = tmp_path / name
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "build",
                "--input_dir",
                str(data / "raw" / name),
                "--output_dir",
                str(out),
                "--metadata_table",
                str(data / "metadata.tsv"),
                "--image_merge_keys",
                "Metadata_Plate,ImageNumber",
            ],
        )
        build_profiles.main()
        matrices.append(next(out.glob("merged_profiles.*")))
    out = tmp_path / "combined"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "combine",
            "--profile_tables",
            ",".join(map(str, matrices)),
            "--source_labels",
            "one,two",
            "--output_dir",
            str(out),
            "--feature_join",
            "intersection",
        ],
    )
    combine_profiles.main()
    assert len(read_table(path=next(out.glob("combined_profiles.*")))) == 192
    monkeypatch.setattr(sys, "argv", ["runtime", "--output", str(tmp_path / "runtime.tsv")])
    runtime_info.main()
    assert "cpatk_version" in pd.read_table(tmp_path / "runtime.tsv")["item"].tolist()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "strategy",
            "--strategy_root",
            str(tmp_path),
            "--output_table",
            str(tmp_path / "strategy.tsv"),
        ],
    )
    strategy_summary.main()
    assert (tmp_path / "strategy.tsv").is_file()


def test_neighbour_command(tmp_path, monkeypatch):
    """Exercise numeric ordering of wide-format neighbour columns in the CLI.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    from cpatk.cli import neighbours
    from cpatk.neighbour_analysis import wide_neighbour_columns

    df = pd.DataFrame({"Compound": ["x", "y", "z"], "NN2": ["z", "z", "y"], "NN1": ["y", "x", "x"]})
    assert wide_neighbour_columns(data_frame=df) == ["NN1", "NN2"]
    src = tmp_path / "neighbours.tsv"
    pd.DataFrame(
        {
            "query_id": ["x", "x", "y", "y"],
            "neighbour_id": ["y", "z", "x", "z"],
            "distance": [0.1, 0.3, 0.1, 0.2],
        }
    ).to_csv(src, sep="\t", index=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "neighbours",
            "--output_dir",
            str(tmp_path),
            "--input_neighbours",
            str(src),
            "--compounds",
            "x,y",
        ],
    )
    neighbours.main()
    assert (tmp_path / "neighbour_analysis_report.html").is_file()


def test_fit_on_training_rows_only():
    """Held-out-only values cannot influence training imputation, scaling or PCA.

    Returns:
        None. Assertions check the expected behaviour.
    """
    from cpatk.synthetic_latent import build_pca_embedding, fit_benchmark_features

    df = pd.DataFrame(
        {"f": [0.0, 1.0, 2.0, 3.0], "g": [np.nan, np.nan, np.nan, 100.0], "h": [3.0, 2.0, 1.0, 2.0]}
    )
    train = np.array([True, True, True, False])
    changed = df.copy()
    changed.loc[3, ["f", "h"]] = [1e8, -9e7]
    fit = fit_benchmark_features(frame=df, train_mask=train, robust=True)
    assert fit["g"].eq(0).all()
    assert fit.loc[0, "f"] == -1
    first, _ = build_pca_embedding(
        profiles=df, feature_columns=list(df), n_components=2, random_state=1, train_mask=train
    )
    second, _ = build_pca_embedding(
        profiles=changed, feature_columns=list(df), n_components=2, random_state=1, train_mask=train
    )
    np.testing.assert_allclose(first.loc[train], second.loc[train])
    with pytest.raises(ValueError):
        fit_benchmark_features(frame=df, train_mask=np.array([1]), robust=True)
