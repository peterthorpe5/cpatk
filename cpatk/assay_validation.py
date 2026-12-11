"""Run the raw-assay benchmarks through the installed project workflow and verify truth."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from cpatk.assay_examples import DESIGNS, generate_dataset
from cpatk.io import read_table, write_table
from cpatk.project import analyse_project
from cpatk.reporting import make_html_report


def verify_assay(*, dataset: Path, analysis: Path) -> dict:
    """Compare independently saved generator truth with the constructed profiles.

    Args:
        dataset: Raw generated experiment directory.
        analysis: Corresponding completed CPATK project directory.

    Returns:
        Counts, per-image agreement and well-level retrieval for this experiment.

    Raises:
        ValueError: The project lost or duplicated sites, objects, treatment labels or measurements.
    """
    truth = read_table(path=dataset / "truth" / "images.tsv")
    built = []
    for label in truth["source"].unique():
        stage = analysis / "sources" / label
        path = stage / "merged_profiles.parquet"
        tab = read_table(path=path if path.exists() else stage / "merged_profiles.tsv.gz")
        built.append(tab.assign(source=label))
    sites = pd.concat(built, ignore_index=True)
    keys = ["source", "Metadata_Plate", "Metadata_Well", "ImageNumber", "Metadata_Site", "cpd_id"]
    joined = truth.merge(sites, on=keys, how="outer", validate="one_to_one", indicator=True)
    if (
        not joined["_merge"].eq("both").all()
        or not np.array_equal(joined["n_nuclei"], joined["Nuclei__n_objects"])
        or not np.allclose(
            joined["median_nuclei_area"], joined["Nuclei__AreaShape_Area"], rtol=1e-10, atol=1e-10
        )
    ):
        raise ValueError(
            "Image identity, treatment, nuclear count or nuclear area disagrees with truth."
        )
    reconciled = read_table(path=analysis / "site_profiles.tsv.gz")
    if not np.array_equal(
        reconciled[keys[1:]].sort_values(keys[1:]).to_numpy(),
        truth[keys[1:]].sort_values(keys[1:]).to_numpy(),
    ):
        raise ValueError("Combined sites differ from expected sites.")
    if truth["source"].nunique() == 2 and any(c.startswith("Cytoplasm__") for c in reconciled):
        raise ValueError("A source-specific compartment survived feature intersection.")
    queries = read_table(path=analysis / "retrieval_queries.tsv")
    scored = queries.query("status == 'scored'")
    unique_wells = truth.drop_duplicates(["Metadata_Plate", "Metadata_Well"])
    n_eligible = int(unique_wells["cpd_id"].ne("DMSO").sum())
    shared = unique_wells.groupby("cpd_id")["Metadata_Plate"].transform("nunique").gt(1)
    expected_scored = int((shared & unique_wells["cpd_id"].ne("DMSO")).sum())
    if (
        len(queries) != 96
        or len(scored) != expected_scored
        or int(queries["status"].eq("unseen_label").sum()) != n_eligible - expected_scored
        or not np.allclose(scored["expected"], 0.2)
    ):
        raise ValueError("Well or candidate membership differs from the balanced assay design.")
    return {
        "sites": len(truth),
        "wells": len(queries),
        "nuclei": int(truth["n_nuclei"].sum()),
        "sparse_sites": int(truth["sparse"].sum()),
        "scored": len(scored),
        "eligible": n_eligible,
        "responding_nuclei": int(truth["responding_nuclei"].sum()),
        "top1": scored["top1_credit"].mean(),
        "expected": scored["expected"].mean(),
        "identity_and_aggregation": "pass",
    }


def validate_assays(*, output_dir: Path, seeds: list[int], designs: list[str]) -> Path:
    """Generate and analyse each selected scenario and seed, then write a summary.

    Args:
        output_dir: Fresh directory for generated inputs, reports and benchmark metrics.
        seeds: Distinct non-negative random seeds.
        designs: Distinct keys in DESIGNS.

    Returns:
        Path to the experiment-level summary TSV.
    """
    if (
        not seeds
        or not designs
        or len(set(seeds)) != len(seeds)
        or len(set(designs)) != len(designs)
        or any(type(s) is not int or s < 0 for s in seeds)
        or set(designs) - DESIGNS.keys()
    ):
        raise ValueError("Select distinct valid designs and non-negative seeds.")
    output_dir.mkdir(parents=True, exist_ok=False)
    results, reports = [], []
    for name in designs:
        for seed in seeds:
            experiment = output_dir / name / f"seed_{seed}"
            data, analysis = experiment / "data", experiment / "analysis"
            config = generate_dataset(output_dir=data, design=name, seed=seed)
            reports.append(analyse_project(config_path=config, output_dir=analysis))
            results.append(
                {"design": name, "seed": seed, **verify_assay(dataset=data, analysis=analysis)}
            )
    runs = pd.DataFrame(results)
    summary = (
        runs.groupby("design", sort=False)
        .agg(
            seeds=("seed", "count"),
            top1=("top1", "mean"),
            expected=("expected", "mean"),
            minimum=("top1", "min"),
            maximum=("top1", "max"),
            scored=("scored", "sum"),
        )
        .reset_index()
    )
    out = write_table(data_frame=runs, path=output_dir / "assay_runs.tsv")
    comp = write_table(data_frame=summary, path=output_dir / "assay_designs.tsv")
    make_html_report(
        title="Raw-assay validation",
        output_path=output_dir / "index.html",
        summary_tables={"Retrieval by design": summary, "Run measurements": runs},
        table_paths={"Retrieval by design": comp, "Run measurements": out},
        narrative=(
            f"{len(runs)} experiments passed site identity, treatment, cell-count "
            "and nuclear-area checks. Each retrieval comparison uses wells on other plates."
        ),
        plot_paths=reports,
        copy_assets=False,
    )
    return out


def main() -> None:
    """Run raw-assay validation with repeatable design and seed options.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202, 303, 404])
    parser.add_argument("--designs", choices=DESIGNS, nargs="+", default=list(DESIGNS))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    validate_assays(output_dir=args.output_dir, seeds=args.seeds, designs=args.designs)


if __name__ == "__main__":
    main()
