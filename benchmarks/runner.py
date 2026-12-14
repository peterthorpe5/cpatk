"""Run the CPATK manuscript benchmarks from a workstation or a Slurm allocation."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from fetch_data import fetch

KIT = Path(__file__).resolve().parent
REPO = KIT.parent
LOG = logging.getLogger(__name__)
STAGES = (
    "tests",
    "raw",
    "latent",
    "public",
    "public-full",
    "way",
    "kalinin",
    "bbbc021",
    "lincs",
    "figures",
)
EXPECTED = {
    "tests": ["core.xml", "runner.xml", "public_full.xml", "published.xml", "figures.xml"],
    **{
        study: [
            "sensitivity_metrics.tsv",
            "sensitivity_queries.tsv.gz",
            "sensitivity_paired.tsv",
            "sensitivity_by_mechanism.tsv",
            "sensitivity_folds.tsv",
            "sensitivity_encoder_fits.tsv",
            "metrics.tsv",
            "queries.tsv.gz",
            "paired_differences.tsv",
            "folds.tsv",
            "treatments.tsv",
            "feature_fits.tsv.gz",
            "inputs.tsv",
            "well_inclusion.tsv.gz",
            "by_mechanism.tsv",
            "encoder_fits.tsv",
            "plate_controls.tsv",
            "settings.json",
            "index.html",
        ]
        for study in ("bbbc021", "lincs")
    },
    "raw": ["assay_runs.tsv", "assay_designs.tsv", "index.html"],
    "latent": [
        "synthetic_validation_decision_summary.tsv",
        "synthetic_pass_fail_summary.tsv",
        "synthetic_metric_summary.tsv",
        "index.html",
    ],
    "public": ["public_inputs.tsv", "public_queries.tsv.gz", "public_retrieval.tsv", "index.html"],
    "public-full": [
        "models/heldout_queries.tsv.gz",
        "models/public_verification.tsv",
        "models/joint/display_coordinates.tsv.gz",
        "profiles/COMPLETE",
        "index.html",
    ],
    "way": ["way_reproduction.tsv", "way_target_medians.tsv", "way_pair_counts.tsv"],
    "kalinin": [
        "kalinin_reproduction.tsv",
        "kalinin_query_ap.tsv.gz",
        "kalinin_guide_map.tsv.gz",
        "kalinin_pair_map.tsv.gz",
        "kalinin_archive_guide_check.tsv.gz",
        "kalinin_figure3a_archive.pdf",
    ],
    "figures": [
        "Figure_1_raw_assays.pptx",
        "Figure_2_synthetic_latent.pptx",
        "Figure_3_public_retrieval.pptx",
        "Figure_4_public_embedding.pptx",
    ],
}
LATENT_ARGS = """
--benchmark_mode comprehensive --seed_values 42,101,202,303,404 --n_compounds 48
--n_moa_classes 8 --n_batches 4 --n_datasets 2 --replicates_per_compound_dataset 4
--n_features 240 --n_informative_features 80 --latent_dim 16 --hidden_dims 512,256
--epochs 80 --batch_size 256 --steps_per_epoch 0 --validation_fraction 0.15
--learning_rate 0.001 --temperature 0.10 --dropout 0.10 --cross_domain_positive_fraction 1
--feature_dropout_fraction 0 --gaussian_noise_std 0 --random_state 42 --n_neighbours 5
""".split()


def execute(*, command: list, cwd: Path, env: dict[str, str]) -> None:
    """Execute one benchmark program with its paths as separate arguments.

    Args:
        command: Interpreter, program and options.
        cwd: Working directory required by the program.
        env: Environment and controlled thread limits for this run.

    Returns:
        None.
    """
    values = [str(value) for value in command]
    LOG.info("Running in %s: %s", cwd, subprocess.list2cmdline(values))
    subprocess.run(values, cwd=cwd, env=env, check=True)


def check_files(*, out: Path, stage: str) -> None:
    """Check stage outputs before publishing or reusing its completion record.

    Args:
        out: Stage directory.
        stage: Known stage name.

    Returns:
        None.
    """
    missing = [
        file
        for file in EXPECTED[stage]
        if not (out / file).is_file() or (out / file).stat().st_size == 0
    ]
    if missing:
        raise ValueError(f"Incomplete {stage} outputs in {out}: {', '.join(missing)}")


def stage_commands(*, stage: str, out: Path, args: argparse.Namespace, env: dict[str, str]) -> None:
    """Run a study stage with the published input selections and evaluation settings.

    Args:
        stage: Benchmark name.
        out: Stage-specific destination inside a run.
        args: Resolved named CLI settings.
        env: Process environment including thread and GPU visibility settings.

    Returns:
        None.
    """
    py, ref = sys.executable, args.published_python
    data, full, pub = args.data_dir, KIT / "public_full", KIT / "published"
    profiles = data / "plates"
    if stage in {"public", "public-full", "way", "kalinin"}:
        scope = "public" if stage == "public-full" else stage
        fetch(data_dir=data, scope=scope, offline=args.offline)
    if stage in {"latent", "public-full", "bbbc021", "lincs"}:
        from cpatk.contrastive import resolve_torch_device

        resolve_torch_device(requested=args.device)
    if stage == "tests":
        out.mkdir()
        if (profiles / "SQ00014610").is_dir() and "CPATK_TEST_PROFILES" not in env:
            env = {**env, "CPATK_TEST_PROFILES": str(profiles)}
        suites = [
            (py, REPO, "core"),
            (py, KIT, "runner"),
            (py, full, "public_full"),
            (ref, pub, "published"),
            (py, KIT / "figures", "figures"),
        ]
        for interpreter, folder, label in suites:
            execute(
                command=[
                    interpreter,
                    "-m",
                    "pytest",
                    "-q",
                    "tests",
                    f"--junitxml={out / (label + '.xml')}",
                ],
                cwd=folder,
                env=env,
            )
    elif stage in {"bbbc021", "lincs"}:
        command = [
            py,
            "-m",
            "benchmarks.compounds.run",
            "--study",
            stage,
            "--data-dir",
            data,
            "--output-dir",
            out,
            "--threads",
            args.threads,
            "--device",
            args.device,
        ]
        if args.offline:
            command.append("--offline")
        execute(command=command, cwd=REPO, env=env)
    elif stage == "raw":
        execute(
            command=[
                py,
                "-m",
                "cpatk.assay_validation",
                "--output-dir",
                out,
                "--seeds",
                "42",
                "101",
                "202",
                "303",
                "404",
            ],
            cwd=REPO,
            env=env,
        )
    elif stage == "latent":
        execute(
            command=[
                py,
                "-m",
                "cpatk.cli.synthetic_latent_benchmark",
                "--output_dir",
                out,
                *LATENT_ARGS,
                "--threads",
                args.threads,
            ],
            cwd=REPO,
            env=env,
        )
    elif stage == "public":
        execute(
            command=[py, "-m", "cpatk.cell_health", "--data-dir", profiles, "--output-dir", out],
            cwd=REPO,
            env=env,
        )
    elif stage == "public-full":
        out.mkdir()
        commands = [
            [
                full / "model_stage.py",
                "--profiles",
                profiles,
                "--output-dir",
                out / "models",
                "--device",
                args.device,
                "--threads",
                args.threads,
                "--seed",
                42,
            ],
            [full / "verify_public_results.py", "--models-dir", out / "models"],
            [
                full / "profile_stage.py",
                "--profiles",
                profiles,
                "--output-dir",
                out / "profiles",
                "--seed",
                42,
                "--repeats",
                20,
            ],
            [full / "report_public.py", "--run-dir", out, "--output", out / "index.html"],
        ]
        if args.device == "cuda" and env.get("SLURM_JOB_ID"):
            commands.append(
                [full / "check_collection.py", "--run-dir", out, "--job-id", env["SLURM_JOB_ID"]]
            )
        for command in commands:
            execute(command=[py, *command], cwd=full, env=env)
    elif stage == "way":
        execute(
            command=[
                ref,
                pub / "compare_way.py",
                "--profiles",
                data / "way_profiles.tsv.gz",
                "--published-notebook",
                data / "way_reference.ipynb",
                "--output-dir",
                out,
            ],
            cwd=pub,
            env=env,
        )
    elif stage == "kalinin":
        out.mkdir()
        # The archived preprocessing script writes private temporary files relative to its cwd.
        with tempfile.TemporaryDirectory(prefix="preprocess-", dir=out) as tmp:
            work = Path(tmp)
            (work / "inputs").mkdir()
            for file in sorted(profiles.glob("*/*_augmented.csv.gz")):
                (work / "inputs" / file.name).symlink_to(file)
            execute(command=[ref, data / "kalinin_preprocess.py"], cwd=work, env=env)
            execute(
                command=[
                    ref,
                    pub / "compare_kalinin.py",
                    "--profiles-dir",
                    work / "outputs",
                    "--output-dir",
                    out,
                    "--cache-dir",
                    work / "null",
                    "--workers",
                    args.threads,
                ],
                cwd=pub,
                env=env,
            )
            execute(
                command=[
                    ref,
                    pub / "compare_archive.py",
                    "--source-dir",
                    data / "kalinin_source",
                    "--output-dir",
                    out,
                    "--workers",
                    args.threads,
                ],
                cwd=work,
                env=env,
            )
    elif stage == "figures":
        execute(
            command=[
                py,
                KIT / "figures" / "prepare_data.py",
                "--run-dir",
                out.parent,
                "--output-dir",
                out / "data",
            ],
            cwd=KIT / "figures",
            env=env,
        )
        execute(
            command=[
                py,
                KIT / "figures" / "make_figures.py",
                "--data-dir",
                out / "data",
                "--output-dir",
                out,
            ],
            cwd=KIT / "figures",
            env=env,
        )


def run_stage(*, stage: str, args: argparse.Namespace) -> None:
    """Protect a stage against concurrent writers and retain failed attempts for diagnosis.

    Args:
        stage: Requested non-aggregate stage.
        args: Parsed run, cache and execution settings.

    Returns:
        None.
    """
    root, out = args.output_dir, args.output_dir / stage
    root.mkdir(parents=True, exist_ok=True)
    locks = root / ".locks"
    locks.mkdir(exist_ok=True)
    lock = locks / stage
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise RuntimeError(f"Stage {stage} already has a lock at {lock}.") from exc
    try:
        settings = {"protocol": 2 if stage in {"bbbc021", "lincs"} else 1, "stage": stage}
        if stage in {"latent", "public-full", "bbbc021", "lincs"}:
            settings.update(device=args.device, threads=args.threads)
        receipt = out / "benchmark_complete.json"
        if receipt.is_file():
            if json.loads(receipt.read_text(encoding="utf-8"))["settings"] != settings:
                raise ValueError(f"Stage {stage} used other settings. Select a fresh --output-dir.")
            check_files(out=out, stage=stage)
            LOG.info("Reusing complete %s", out)
            return
        if out.exists():
            failed = root / "incomplete"
            failed.mkdir(exist_ok=True)
            previous = failed / f"{stage}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
            out.rename(previous)
            LOG.warning("Retained previous incomplete stage at %s", previous)
        env = os.environ.copy()
        env.update(
            {
                key: str(args.threads)
                for key in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                )
            }
        )
        env["MPLBACKEND"] = "Agg"
        if args.device == "cpu" and stage in {"latent", "public-full", "bbbc021", "lincs"}:
            env["CUDA_VISIBLE_DEVICES"] = ""
        stage_commands(stage=stage, out=out, args=args, env=env)
        check_files(out=out, stage=stage)
        interpreter = args.published_python if stage in {"way", "kalinin"} else sys.executable
        with (out / "packages.txt").open("w", encoding="utf-8") as handle:
            subprocess.run([interpreter, "-m", "pip", "freeze"], check=True, stdout=handle, env=env)
        record = {
            "settings": settings,
            "python": str(interpreter),
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        }
        temp = out / ".receipt.tmp"
        temp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        temp.replace(receipt)
    finally:
        lock.rmdir()


def main(*, argv: list[str] | None = None) -> None:
    """Parse options and dispatch independent benchmarks or the complete workflow.

    Args:
        argv: Named command-line arguments or process arguments.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--stage", choices=["all", "fetch", *STAGES, "report"], default="all")
    parser.add_argument("--output-dir", type=Path, default=REPO / "runs" / "benchmarks")
    parser.add_argument("--data-dir", type=Path, default=REPO / "runs" / "benchmark-inputs")
    parser.add_argument(
        "--published-python", default=os.environ.get("CPATK_PUBLISHED_PYTHON", sys.executable)
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    args.output_dir, args.data_dir = args.output_dir.resolve(), args.data_dir.resolve()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.stage == "fetch":
        fetch(data_dir=args.data_dir, scope="all", offline=args.offline)
        return
    if args.stage in {"all", "tests", "way", "kalinin"}:
        executable = shutil.which(args.published_python)
        if executable is None:
            parser.error(
                "Set --published-python to the interpreter in the cpatk-published environment"
            )
        args.published_python = os.path.abspath(executable)
    if args.stage == "all":
        fetch(data_dir=args.data_dir, scope="all", offline=args.offline)
    for stage in STAGES if args.stage == "all" else [args.stage]:
        if stage != "report":
            run_stage(stage=stage, args=args)
    if args.stage in {"all", "report"}:
        from index_report import build_report

        build_report(root=args.output_dir)


if __name__ == "__main__":
    main()
