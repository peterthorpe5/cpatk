"""Tests for data integrity, shell submission, stage dispatch, resumption and reporting."""

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import fetch_data
import index_report
import pandas as pd
import pytest
import runner


@pytest.fixture
def options(tmp_path):
    """Return CPU benchmark options whose destinations are isolated per test.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        Parsed run options pointing at isolated input and result paths.
    """
    return argparse.Namespace(
        output_dir=tmp_path / "results",
        data_dir=tmp_path / "cache",
        offline=True,
        threads=1,
        device="cpu",
        published_python=sys.executable,
    )


def test_manifest_and_atomic_download(tmp_path, monkeypatch):
    """Check pinned scopes, download, cache reuse and preservation on digest failure.

    Args:
        tmp_path: Isolated working directory supplied by pytest.
        monkeypatch: Fixture that restores patched arguments, modules and environment variables.

    Returns:
        None. Assertions check the expected behaviour.
    """
    assert [
        len(fetch_data.source_records(scope=s)) for s in ("all", "way", "public", "kalinin")
    ] == [37, 2, 9, 16]
    with pytest.raises(ValueError, match="Unknown"):
        fetch_data.source_records(scope="unrecognised")
    data = b"verified"
    record = {
        "url": "https://example.invalid/input",
        "sha256": hashlib.sha256(data).hexdigest(),
        "path": "x",
    }
    monkeypatch.setattr(fetch_data, "source_records", lambda **_: [record])
    with patch("urllib.request.urlopen", return_value=io.BytesIO(data)) as get:
        fetch_data.main(argv=["--data-dir", str(tmp_path)])
        fetch_data.fetch(data_dir=tmp_path, scope="way", offline=True)
        get.assert_called_once()
    assert fetch_data.file_sha256(path=tmp_path / "x") == record["sha256"]
    (tmp_path / "x").write_bytes(b"previous")
    with pytest.raises(ValueError, match="offline|online"):
        fetch_data.fetch(data_dir=tmp_path, scope="way", offline=True)
    with (
        patch("time.sleep"),
        patch("urllib.request.urlopen", side_effect=lambda *_, **k: io.BytesIO(b"bad")),
    ):
        with pytest.raises(ValueError, match="SHA-256"):
            fetch_data.fetch(data_dir=tmp_path, scope="way", offline=False)
    assert (tmp_path / "x").read_bytes() == b"previous"


def test_execute_and_completion(options):
    """Run a real subprocess, skip completed work and retain a first interrupted attempt.

    Args:
        options: Benchmark arguments using an isolated working directory.

    Returns:
        None. Assertions check the expected behaviour.
    """
    with pytest.raises(subprocess.CalledProcessError):
        runner.execute(
            command=[sys.executable, "-m", "module_not_a_real_cpatk_module"],
            cwd=Path.cwd(),
            env=os.environ.copy(),
        )
    out = options.output_dir / "way"
    out.mkdir(parents=True)
    (out / "partial").touch()

    def write_tables(**kwargs):
        """Emulate completed tables in an isolated stage.

        Args:
            **kwargs: Keyword options passed through to the wrapped function.

        Returns:
            None.
        """
        kwargs["out"].mkdir()
        for name in runner.EXPECTED["way"]:
            (kwargs["out"] / name).write_text("x\n")

    with patch.object(runner, "stage_commands", side_effect=write_tables) as stage:
        runner.run_stage(stage="way", args=options)
        runner.run_stage(stage="way", args=options)
        assert stage.call_count == 1
    assert len(list((options.output_dir / "incomplete").glob("way-*/partial"))) == 1
    (out / runner.EXPECTED["way"][0]).unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        runner.run_stage(stage="way", args=options)
    (options.output_dir / ".locks/way").mkdir()
    with pytest.raises(RuntimeError, match="lock"):
        runner.run_stage(stage="way", args=options)


@pytest.mark.parametrize("stage", runner.STAGES)
def test_dispatch_boundaries(options, stage):
    """Check every subprocess uses the stage-specific interpreter and benchmark flags.

    Args:
        options: Benchmark arguments using an isolated working directory.
        stage: Benchmark stage being exercised.

    Returns:
        None. Assertions check the expected behaviour.
    """
    out = options.output_dir / stage
    out.parent.mkdir()
    with (
        patch.object(runner, "execute") as call,
        patch.object(runner, "fetch"),
        patch("cpatk.contrastive.resolve_torch_device"),
    ):
        runner.stage_commands(stage=stage, out=out, args=options, env={})
    commands = [c.kwargs["command"] for c in call.call_args_list]
    assert commands and all(c[0] in {sys.executable, options.published_python} for c in commands)
    if stage == "latent":
        assert "42,101,202,303,404" in commands[0] and "comprehensive" in commands[0]
    elif stage == "public-full":
        assert [Path(c[1]).name for c in commands] == [
            "model_stage.py",
            "verify_public_results.py",
            "profile_stage.py",
            "report_public.py",
        ]


def test_cli_stages_and_report_prerequisites(options):
    """Check the all-stage graph, pure fetch mode and explicit missing-stage diagnostics.

    Args:
        options: Benchmark arguments using an isolated working directory.

    Returns:
        None. Assertions check the expected behaviour.
    """
    with (
        patch.object(runner, "fetch") as fetch,
        patch.object(runner, "run_stage") as stages,
        patch.object(index_report, "build_report") as report,
    ):
        runner.main(argv=["--stage", "fetch", "--data-dir", str(options.data_dir), "--offline"])
        assert fetch.call_args.kwargs["offline"]
        runner.main(argv=["--stage", "all", "--output-dir", str(options.output_dir)])
        assert [c.kwargs["stage"] for c in stages.call_args_list] == list(runner.STAGES)
        report.assert_called_once()
    with pytest.raises(ValueError, match="Complete the tests stage"):
        index_report.build_report(root=options.output_dir)
    with pytest.raises(SystemExit):
        runner.main(argv=["--threads", "0"])


def test_report_values_from_run(options):
    """Generate the HTML from small local records and preserve relative evidence links.

    Args:
        options: Benchmark arguments using an isolated working directory.

    Returns:
        None. Assertions check the expected behaviour.
    """
    root = options.output_dir
    for name, paths in runner.EXPECTED.items():
        for path in paths:
            f = root / name / path
            f.parent.mkdir(exist_ok=True, parents=True)
            if f.suffix == ".xml":
                f.write_text(
                    '<testsuites><testsuite tests="7" failures="0" errors="0" '
                    'skipped="1"/></testsuites>'
                )
            else:
                f.write_text("demo\n")
        (root / name / "benchmark_complete.json").write_text(
            json.dumps({"settings": {"stage": name}})
        )
    (root / "raw/assay_runs.tsv").write_text("sites\twells\n3\t2\n")
    (root / "raw/assay_designs.tsv").write_text("design\ntest\n")
    cols = (
        "scenario decision native_validation_top1_mean pca_validation_top1_mean "
        "raw_validation_top1_mean native_batch_leakage_mean"
    ).split()
    pd.DataFrame([["demo", "pass", 0.5, 0.5, 0.5, 0.2]], columns=cols).to_csv(
        root / "latent/synthetic_validation_decision_summary.tsv", sep="\t", index=False
    )
    public = pd.DataFrame(
        [
            dict(
                cell_line="A",
                method="PCA",
                scored=3,
                match_credit=1,
                retrieval=1 / 3,
                expected=0.2,
                candidate_set="other_plate_different_well",
            )
        ]
    )
    public.to_csv(root / "public-full/models/by_line.tsv", sep="\t", index=False)
    way = pd.DataFrame(
        [
            dict(
                cell_line="A",
                endpoint="name",
                strong_groups=1,
                tested_groups=1,
                recomputed_fraction=1,
                matches_reference_precision=True,
            )
        ]
    )
    way.to_csv(root / "way/way_reproduction.tsv", sep="\t", index=False)
    tab = pd.DataFrame(
        [
            dict(
                normalisation="median",
                cell_line="A",
                rule="test",
                tested_guides=100,
                recomputed_percent=39,
                published_percent=39,
                difference_pp=0,
            )
        ]
    )
    tab.to_csv(root / "kalinin/kalinin_reproduction.tsv", sep="\t", index=False)
    for study in ("bbbc021", "lincs"):
        pd.DataFrame([{"rule": "other_compound", "seed": 42}]).to_csv(
            root / study / "metrics.tsv", sep="\t", index=False
        )
    text = index_report.build_report(root=root).read_text()
    portable = (root / "benchmark_summary.html").read_text()
    assert (
        'download="kalinin_reproduction.tsv"' in portable
        and "data:application/octet-stream" in portable
    )
    assert "Axis 0–" in text
    assert "33.333" in text and 'href="public-full/index.html"' in text


def test_shell_submission_graph(tmp_path):
    """Rehearse the eleven Dundee submissions without contacting Slurm or downloading data.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    kit = runner.KIT
    dummy = tmp_path / "sbatch"
    calls = tmp_path / "calls"
    dummy.write_text('#!/bin/sh\necho "$*" >> "$MOCK_CALLS"\nwc -l < "$MOCK_CALLS" | tr -d " "\n')
    dummy.chmod(0o755)
    env = {
        **os.environ,
        "PATH": str(tmp_path) + ":" + os.environ["PATH"],
        "MOCK_CALLS": str(calls),
        "CPATK_PYTHON": "/bin/true",
        "CPATK_PUBLISHED_PYTHON": sys.executable,
        "CPATK_BENCH_OUT": str(tmp_path / "out"),
        "CPATK_BENCH_CACHE": str(tmp_path / "cache"),
    }
    proc = subprocess.run(
        ["bash", str(kit / "submit_dundee.sh")], env=env, capture_output=True, text=True, check=True
    )
    commands = calls.read_text().splitlines()
    assert len(commands) == 11 and "--dependency=afterok:10:6:7:8:9" in commands[-1]
    assert all("--offline" in c for c in commands)
    assert sum("--gpus=a40:1" in c for c in commands) == 2
    assert "report\t11" in proc.stdout


def test_slurm_spooled_script_uses_shared_checkout(tmp_path):
    """Slurm executes a copied job script from its spool while Python lives in the checkout.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    spool = tmp_path / "slurm_script"
    spool.write_bytes((runner.KIT / "run.sh").read_bytes())
    env = {**os.environ, "CPATK_BENCH_KIT": str(runner.KIT), "CPATK_PYTHON": sys.executable}
    result = subprocess.run(
        ["bash", str(spool), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--published-python" in result.stdout and "--stage" in result.stdout


def test_score_panel_from_matched_numerical_rows(tmp_path):
    """Reconstruct pooled credit and test a missing seed without altering static results.

    Args:
        tmp_path: Location for the two sets of chemical metric tables.

    Returns:
        None. The chart must distinguish a weighted mean from a mean across lines.
    """
    import json
    import re
    from pathlib import Path

    public = pd.read_table(Path(__file__).parents[1] / "figures/data/by_line.tsv")
    public.loc[public.cell_line.eq("A549"), "scored"] = 800
    assert index_report.score_panel(root=tmp_path, public=public) == ""
    for study in ("lincs", "bbbc021"):
        folder = tmp_path / study
        folder.mkdir()
        for name, seeds in [("metrics", [42, 101, 202]), ("sensitivity_metrics", [42])]:
            table = pd.DataFrame(
                dict(
                    method=method,
                    seed=seed,
                    rule="other_compound",
                    scored=25,
                    compounds=25,
                    correct_credit=5,
                    treatment_accuracy=0.2,
                    treatment_chance=0.1,
                    compound_accuracy=0.2,
                )
                for seed in seeds
                for method in ["PCA", "Scaled features", "CPATK encoder"]
            )
            table.to_csv(folder / (name + ".tsv"), sep="\t", index=False)
    html = index_report.score_panel(root=tmp_path, public=public)
    records = json.loads(re.search(r'id="cp-metrics">(.*?)</script>', html)[1])
    assert len(records) == 48
    stripe = next(
        r
        for r in records
        if r.get("cell_line") == "All"
        and r["candidate_set"] == "other_plate_different_well"
        and r["method"] == "Scaled features"
    )
    assert stripe["queries"] == 2768 and stripe["retrieval"] == pytest.approx(264 / 2768)
    assert index_report.score_panel(root=tmp_path, public=public.iloc[:-1]) == ""
    table.iloc[:-1].to_csv(folder / "sensitivity_metrics.tsv", sep="\t", index=False)
    assert index_report.score_panel(root=tmp_path, public=public) == ""
