"""Run a baseline Cell Painting analysis on one or more annotated exports."""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from cpatk import __version__
from cpatk.aggregation import aggregate_profile_table
from cpatk.embedding import run_pca
from cpatk.explorer import profile_explorer
from cpatk.features import split_metadata_and_features
from cpatk.io import write_table
from cpatk.logging_utils import configure_logging
from cpatk.merging import build_profiles_from_folder
from cpatk.metadata_validation import run_metadata_validation_workflow
from cpatk.plate_retrieval import blocked_retrieval
from cpatk.plotting import plot_embedding
from cpatk.preprocessing import preprocess_profiles
from cpatk.profile_combining import combine_profile_tables
from cpatk.reporting import make_html_report
from cpatk.runtime_info import collect_runtime_info

KEYS = ["Metadata_Plate", "Metadata_Well"]


def load_project(*, path: Path) -> dict:
    """Validate a non-executable project configuration and resolve its input paths.

    Args:
        path: JSON configuration. Relative input paths are relative to this file.

    Returns:
        Validated options with absolute input paths.

    Raises:
        ValueError: A key, source label, option or required input is invalid.
    """
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {"title", "metadata", "sources", "image_keys", "block", "label", "exclude_labels"}
    if not isinstance(config, dict) or set(config) != required:
        raise ValueError(f"Expected exactly these project keys: {sorted(required)}")
    for key in ("title", "metadata", "label", "block"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"{key} must be a non-empty string.")
    for key in ("image_keys", "exclude_labels"):
        values = config[key]
        if (
            not isinstance(values, list)
            or not all(isinstance(v, str) and v.strip() for v in values)
            or len(set(values)) != len(values)
        ):
            raise ValueError(f"{key} must be a list of distinct names.")
    if "ImageNumber" not in config["image_keys"] or config["label"] == config["block"]:
        raise ValueError("Include ImageNumber in image_keys and select distinct label and block.")
    sources = config["sources"]
    if not isinstance(sources, dict) or not sources:
        raise ValueError("Provide at least one source.")
    for name, raw in sources.items():
        if (
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name)
            or not isinstance(raw, str)
            or not raw.strip()
        ):
            raise ValueError(f"Invalid source name or directory for {name!r}.")
        sources[name] = (path.parent / raw).resolve()
        if not sources[name].is_dir():
            raise ValueError(f"Missing source directory: {sources[name]}")
    if len(set(sources.values())) != len(sources):
        raise ValueError("Each source must point to a distinct export.")
    config["metadata"] = (path.parent / config["metadata"]).resolve()
    if not config["metadata"].is_file():
        raise ValueError(f"Missing plate map: {config['metadata']}")
    return config


def analyse_project(*, config_path: Path, output_dir: Path) -> Path:
    """Construct site and well profiles, evaluate retrieval and publish a project report.

    Args:
        config_path: Path to a validated design with explicit image and metadata keys.
        output_dir: Fresh directory for audit tables, profiles, figure and HTML.

    Returns:
        Path to the finished HTML report.

    Raises:
        FileExistsError: The output directory already exists.
        ValueError: Input keys, profile membership or features are invalid.
    """
    config = load_project(path=config_path)
    output_dir = output_dir.resolve()
    if any(raw == output_dir or raw in output_dir.parents for raw in config["sources"].values()):
        raise ValueError("Place results outside the raw exports.")
    output_dir.mkdir(parents=True, exist_ok=False)
    logger = configure_logging(
        log_file=output_dir / "project.log", log_level="INFO", logger_name="cpatk.project"
    )
    status = output_dir / "run_status.tsv"
    status.write_text("status\trun_version\nrunning\t" + __version__ + "\n", encoding="utf-8")
    try:
        (output_dir / "run_config.json").write_text(
            json.dumps(config, default=str, indent=2) + "\n", encoding="utf-8"
        )
        report = _analyse_sources(config=config, output_dir=output_dir, logger=logger)
    except Exception:
        logger.exception("Project failed. See completed stage tables for details.")
        status.write_text(f"status\trun_version\nfailed\t{__version__}\n", encoding="utf-8")
        raise
    status.write_text(f"status\trun_version\ncomplete\t{__version__}\n", encoding="utf-8")
    logger.info("Project report: %s", report)
    return report


def _analyse_sources(*, config: dict, output_dir: Path, logger: logging.Logger) -> Path:
    """Build profiles using CPATK's compartment and metadata validation routines.

    Args:
        config: Resolved input paths and experiment design.
        output_dir: Reserved project directory.
        logger: Per-run logger.

    Returns:
        Finished report with links to all supporting tables.
    """
    mapping = run_metadata_validation_workflow(
        metadata_table=config["metadata"],
        output_dir=output_dir / "metadata",
        plate_column=KEYS[0],
        well_column=KEYS[1],
        logger=logger,
    )
    plate_map = mapping["formatted_metadata"]
    if plate_map.duplicated(KEYS).any() or plate_map[KEYS].isna().any().any():
        raise ValueError("The assay plate map requires one complete row per physical well.")
    label, block = config["label"], config["block"]
    raw_tables, source_counts = [], []
    for name, directory in config["sources"].items():
        built = build_profiles_from_folder(
            input_dir=directory,
            output_dir=output_dir / "sources" / name,
            image_merge_keys=config["image_keys"],
            metadata_table=str(output_dir / "metadata" / "formatted_metadata.tsv"),
            logger=logger,
        )
        audit = built.tables["metadata_merge_report"]
        if (
            audit.empty
            or not (audit["status"] == "merged").all()
            or audit["n_unmatched_profiles"].sum()
        ):
            raise ValueError(f"{name} contains sites that cannot be matched to the plate map.")
        raw_tables.append(built.profiles)
        source_counts.append(
            {
                "source": name,
                "sites": len(built.profiles),
                "wells": len(built.profiles[KEYS].drop_duplicates()),
            }
        )
    if len(raw_tables) == 1:
        name = next(iter(config["sources"]))
        combined = raw_tables[0].assign(Metadata_Profile_Source=name)
        _, _, _, present = split_metadata_and_features(
            data_frame=combined, additional_metadata_columns=[label, block]
        )
        presence = pd.DataFrame({"feature": present, name: 1})
    else:
        combined, combination = combine_profile_tables(
            profile_tables=raw_tables,
            source_labels=list(config["sources"]),
            key_columns=["Metadata_Profile_Source", *config["image_keys"]],
            feature_join="intersection",
            duplicate_policy="error",
            logger=logger,
        )
        presence = combination["feature_presence_matrix"].rename(
            columns=dict(enumerate(config["sources"]))
        )
    # The validated plate map is authoritative for project annotations.
    for col in dict.fromkeys([label, block]):
        if col in KEYS:
            continue
        if col not in plate_map:
            raise ValueError(f"Missing required plate-map annotation: {col}")
        mapped = combined[KEYS].merge(
            plate_map[KEYS + [col]], on=KEYS, how="left", validate="many_to_one"
        )[col]
        if (
            col in combined
            and (combined[col].notna() & mapped.notna() & combined[col].ne(mapped)).any()
        ):
            raise ValueError(f"Conflicting image and plate-map annotations for {col}.")
        combined[col] = mapped.to_numpy()
    if combined[KEYS].isna().any().any():
        raise ValueError("An image has an incomplete plate or well key.")
    multi = combined.groupby(KEYS)["Metadata_Profile_Source"].nunique()
    if multi.gt(1).any():
        raise ValueError(
            "A physical well occurs in multiple exports. Resolve repeat acquisitions first."
        )
    for col in {label, block}:
        if col not in combined or combined.groupby(KEYS)[col].nunique(dropna=False).gt(1).any():
            raise ValueError(f"Expected one {col} annotation per physical well.")
    _, _, _, features = split_metadata_and_features(
        data_frame=combined, additional_metadata_columns=[label, block]
    )
    if not features:
        raise ValueError("The exports have no shared numeric morphology features.")
    preserve = [
        col
        for col in plate_map
        if col in combined
        and col not in KEYS
        and col not in features
        and combined.groupby(KEYS)[col].nunique(dropna=False).le(1).all()
    ]
    preserve = list(dict.fromkeys([*preserve, label, block, "Metadata_Profile_Source"]))
    wells, _ = aggregate_profile_table(
        data_frame=combined,
        feature_columns=features,
        group_columns=KEYS,
        preserve_metadata_columns=[c for c in preserve if c not in KEYS],
        metadata_preservation_policy="error",
        statistic="median",
    )
    queries = blocked_retrieval(
        wells=wells,
        features=features,
        label=label,
        block=block,
        exclude_labels=tuple(config["exclude_labels"]),
    )
    qc = preprocess_profiles(
        data_frame=wells,
        feature_columns=features,
        metadata_columns=list(dict.fromkeys([*KEYS, *preserve])),
        logger=logger,
    )
    clean = qc["preprocessed"]
    groups = list(dict.fromkeys([*KEYS, label, block]))
    matrix = clean[[f for f in features if f in clean]].copy()
    plots = []
    if min(matrix.shape) >= 2:
        coords, variance = run_pca(features=matrix, n_components=2)
        write_table(
            data_frame=pd.concat(
                [clean[groups].reset_index(drop=True), coords.reset_index(drop=True)], axis=1
            ),
            path=output_dir / "pca_scores.tsv",
        )
        write_table(data_frame=variance, path=output_dir / "pca_variance.tsv")
        plot_path = output_dir / "well_pca.svg"
        plot_embedding(
            embedding=coords,
            metadata=clean[groups].reset_index(drop=True),
            colour_column=label,
            x_column=coords.columns[0],
            y_column=coords.columns[1],
            output_path_base=plot_path.with_suffix(""),
            title="Well profiles",
        )
        plots.append(plot_path)
    scored = queries["status"].eq("scored")
    eligible = ~queries["status"].isin(["excluded", "missing_label_or_block"])
    summary = pd.DataFrame(
        {
            "item": [
                "Sources",
                "Image sites",
                "Physical wells",
                "Shared features",
                "Wells after QC",
                "Features after QC",
                "Scored queries",
                "Eligible queries",
            ],
            "value": [
                len(raw_tables),
                len(combined),
                len(wells),
                len(features),
                len(clean),
                len(matrix.columns),
                int(scored.sum()),
                int(eligible.sum()),
            ],
        }
    )
    by_block = (
        queries.loc[scored]
        .groupby(block)
        .agg(scored=("status", "size"), top1=("top1_credit", "mean"), expected=("expected", "mean"))
        .reset_index()
    )
    observed = queries.loc[scored, "top1_credit"].mean()
    expected = queries.loc[scored, "expected"].mean()
    narrative = (
        f"Across {int(scored.sum())} scored wells, top-one retrieval was {observed:.1%}. "
        f"A uniform draw from the eligible candidate pools would give {expected:.1%}."
        if scored.any()
        else "No well had a supported cross-block retrieval comparison."
    )
    warnings = []
    if int(scored.sum()) < int(eligible.sum()):
        warnings.append(
            f"{int(eligible.sum() - scored.sum())} eligible wells were unscored. See query status."
        )
    if np.isfinite(observed) and observed <= expected:
        warnings.append("Observed retrieval was at or below the frequency-based expectation.")
    if matrix.shape[1] < 2 or len(clean) < 2:
        warnings.append("The retained matrix has insufficient dimensions for a two-axis PCA.")
    tables = {
        "Run summary": ("run_summary", summary),
        "Retrieval by block": ("retrieval_by_block", by_block),
        "Query status": ("retrieval_queries", queries),
        "Profile counts": ("source_counts", pd.DataFrame(source_counts)),
        "Feature presence": ("feature_presence", presence),
        "Preprocessing summary": ("preprocessing_summary", qc["preprocessing_summary"]),
        "Numerical QC": ("numerical_qc", qc["transformation_value_diagnostics"]),
        "Matrix validation": ("matrix_validation", qc["final_matrix_validation"]),
        "Runtime": ("runtime_info", collect_runtime_info()),
    }
    files = {
        name: write_table(data_frame=df, path=output_dir / f"{stem}.tsv")
        for name, (stem, df) in tables.items()
    }
    for filename, frame in (
        ("site_profiles", combined),
        ("well_profiles", wells),
        ("preprocessed_wells", clean),
    ):
        write_table(data_frame=frame, path=output_dir / f"{filename}.tsv.gz")
    for name, frame in qc.items():
        if isinstance(frame, pd.DataFrame) and name not in {
            "preprocessed",
            "preprocessing_summary",
        }:
            write_table(data_frame=frame, path=output_dir / "qc" / f"{name}.tsv.gz")
    stage_reports = [output_dir / "metadata" / "metadata_validation_report.html"] + [
        output_dir / "sources" / name / "profile_build_report.html" for name in config["sources"]
    ]
    return make_html_report(
        title=config["title"],
        output_path=output_dir / "index.html",
        profile_map=profile_explorer(table=clean, features=list(matrix), labels=groups),
        summary_tables={key: pair[1] for key, pair in tables.items()},
        table_paths=files,
        plot_paths=plots + stage_reports,
        copy_assets=False,
        warnings=warnings,
        narrative=narrative,
        methods_text=(
            "Object medians were aggregated per image. Shared features were aggregated by median"
            " within physical wells. For retrieval, candidates were restricted to different values"
            f" of {block}. Candidate medians and interquartile ranges were fitted for each held-out"
            f" block. The label was {label}. Top-one credit is averaged over ties. PCA describes"
            " the separately quality-filtered and robust-scaled well matrix."
        ),
    )


def main() -> None:
    """Run the baseline project specified on the command line.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    analyse_project(config_path=args.config, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
