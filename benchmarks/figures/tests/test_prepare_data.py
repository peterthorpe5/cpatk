"""Check evidence reconstruction and provenance for the publication figure entry point."""

import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import prepare_data as prep
import pytest


def test_raw_evidence(tmp_path):
    """Count excluded controls and reject disagreement with the numerical truth audit.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    pd.DataFrame([dict(design="a", seed=42, scored=1)]).to_csv(
        tmp_path / "assay_runs.tsv", sep="\t", index=False
    )
    folder = tmp_path / "a/seed_42/analysis"
    folder.mkdir(parents=True)
    (folder / "retrieval_queries.tsv").write_text("status\nscored\nexcluded\nunseen_label\n")
    with (
        patch.object(prep, "verify_assay", return_value={"scored": 1}),
        patch.object(
            prep, "recheck_wells", return_value=pd.read_table(folder / "retrieval_queries.tsv")
        ),
    ):
        row = prep.raw_counts(raw=tmp_path).iloc[0]
    assert row.excluded_controls == 1 and row.unseen_labels == 1
    with patch.object(prep, "verify_assay", return_value={"scored": 2}), pytest.raises(ValueError):
        prep.raw_counts(raw=tmp_path)


def test_latent_membership_and_counts(tmp_path):
    """Require each match to come from a training reference with the true compound label.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    folder = tmp_path / "s42"
    folder.mkdir()
    pd.DataFrame(
        [dict(benchmark_run_id="s42", scenario="S", seed=42, device="cpu", epochs_completed=2)]
    ).to_csv(tmp_path / "contrastive_learning_training_summary.tsv", sep="\t", index=False)
    measures = [
        dict(
            scenario="S",
            seed=42,
            method=m,
            metric="validation_to_train_top1_same_compound_rate",
            value=1,
        )
        for m in prep.METHODS
    ]
    pd.DataFrame(measures).to_csv(tmp_path / "synthetic_metric_summary.tsv", sep="\t", index=False)
    part = pd.DataFrame(
        dict(
            Dataset=["D", "D"],
            Sample=["i", "j"],
            input_sample=["x", "y"],
            cpd_id=["A", "A"],
            split=["train", "validation"],
        )
    )
    part.to_csv(folder / "benchmark_partition.tsv", sep="\t", index=False)
    part[["Dataset", "Sample", "split"]].rename(columns={"split": "contrastive_split"}).assign(
        row_index=[0, 1]
    ).to_csv(folder / "contrastive_learning_split_membership.tsv.gz", sep="\t", index=False)
    part[["Dataset", "input_sample", "cpd_id"]].rename(columns={"input_sample": "Sample"}).assign(
        synthetic_batch=["a", "b"]
    ).to_csv(folder / "synthetic_ground_truth.tsv", sep="\t", index=False)
    top = dict(
        rank=1,
        query_index=1,
        neighbour_index=0,
        Query_cpd_id="A",
        Neighbour_cpd_id="A",
        Query_synthetic_batch="b",
        Neighbour_synthetic_batch="a",
        Query_Dataset="D",
        Neighbour_Dataset="D",
    )
    for prefix in prep.METHODS.values():
        pd.DataFrame([top]).to_csv(
            folder / f"{prefix}_validation_to_train_neighbours.tsv.gz", sep="\t", index=False
        )
    scored = prep.latent_counts(latent=tmp_path)
    assert len(scored) == 3 and scored.same_compound.eq(1).all() and scored.same_batch.eq(0).all()
    pd.DataFrame([{**top, "neighbour_index": 1}]).to_csv(
        folder / "pca_validation_to_train_neighbours.tsv.gz", sep="\t", index=False
    )
    with pytest.raises(ValueError, match="Ineligible"):
        prep.latent_counts(latent=tmp_path)


def test_cli_uses_selected_run(tmp_path):
    """The figure sources and reported origins follow the selected benchmark run.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    output = tmp_path / "generated"
    for stage in ("public", "latent", "raw"):
        (tmp_path / stage).mkdir()
        (tmp_path / stage / "benchmark_complete.json").write_text(
            json.dumps({"slurm_job_id": "123"})
        )
    origin = Path(__file__).resolve().parents[1] / "data"
    for relative in (
        "latent/synthetic_validation_decision_summary.tsv",
        "public-full/models/by_line.tsv",
        "public-full/models/by_plate.tsv",
        "public-full/models/run.json",
        "public-full/models/joint/display_coordinates.tsv.gz",
        "public-full/models/joint/display_variance.tsv",
    ):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((origin / target.name).read_bytes())
    with (
        patch.object(prep, "latent_counts", return_value=pd.DataFrame()),
        patch.object(prep, "raw_counts", return_value=pd.DataFrame()),
    ):
        prep.main(argv=["--run-dir", str(tmp_path), "--output-dir", str(output)])
    assert (
        json.loads((output / "benchmark_sources.json").read_text())["latent"]["slurm_job_id"]
        == "123"
    )


def test_recheck_measured_objects_and_wells(tmp_path):
    """Detect corruption after rebuilding one complete raw experiment from object files.

    Args:
        tmp_path: Isolated working directory supplied by pytest.

    Returns:
        None. Assertions check the expected behaviour.
    """
    from cpatk.assay_examples import generate_dataset
    from cpatk.project import analyse_project

    config = generate_dataset(output_dir=tmp_path / "data", design="dose_series", seed=42)
    analyse_project(config_path=config, output_dir=tmp_path / "analysis")
    queries = prep.recheck_wells(folder=tmp_path)
    assert queries.status.eq("scored").sum() == 80
    source = next((tmp_path / "data/raw").glob("*/Nuclei.tsv"))
    objects = pd.read_table(source)
    pd.concat([objects, objects.iloc[:1]]).to_csv(source, sep="\t", index=False)
    with pytest.raises(ValueError, match="Duplicate"):
        prep.recheck_wells(folder=tmp_path)
