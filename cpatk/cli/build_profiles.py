"""Command-line profile builder for folders of Cell Painting exports."""

from __future__ import annotations

import argparse
from pathlib import Path

from cpatk.features import parse_column_list
from cpatk.logging_utils import configure_logging
from cpatk.merging import build_profiles_from_folder


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser.

    Returns:
        Argument parser configured with the command-line options, defaults, validation rules, and
        help text for this command.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Build an analysis-ready profile table from a folder containing "
            "Cell Painting Image/Object/metadata exports."
        )
    )
    parser.add_argument(
        "--input_dir",
        required=True,
        help="Folder containing CSV, TSV, gzipped, Parquet or Excel tables.",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Output directory for merged profiles and audit reports.",
    )
    parser.add_argument(
        "--image_table",
        default=None,
        help="Optional explicit Image/profile backbone table path.",
    )
    parser.add_argument(
        "--object_tables",
        default=None,
        help="Optional comma-separated object table paths. If omitted, object tables are inferred.",
    )
    parser.add_argument(
        "--metadata_table",
        default=None,
        help="Optional external metadata/platemap table path.",
    )
    parser.add_argument("--recursive", action="store_true", help="Search input_dir recursively.")
    parser.add_argument("--aggregate_statistic", default="median", choices=["median", "mean"])
    parser.add_argument("--include_qc_numeric_features", action="store_true")
    parser.add_argument(
        "--duplicate_image_policy",
        default="error",
        choices=["error", "identical", "first"],
        help="Policy for duplicate ImageNumber rows in the backbone table. Default: error.",
    )
    parser.add_argument(
        "--metadata_duplicate_policy",
        default="error",
        choices=["error", "identical", "first"],
        help="Policy for duplicate plate/well rows in external metadata. Default: error.",
    )
    parser.add_argument(
        "--image_merge_keys",
        default=None,
        help=(
            "Optional comma-separated keys for image/object merging. Use Metadata_Plate,ImageNumber"
            " for independent multi-plate exports where ImageNumber restarts."
        ),
    )
    parser.add_argument(
        "--trim_objects",
        action="store_true",
        help=(
            "Optionally trim extreme object rows before object-table aggregation. Disabled by"
            " default."
        ),
    )
    parser.add_argument(
        "--trim_keep_central_fraction",
        type=float,
        default=0.90,
        help=(
            "When --trim_objects is used, fraction of object rows to keep within each trimming"
            " group."
        ),
    )
    parser.add_argument(
        "--trim_scope",
        default="image",
        choices=["image", "plate", "global"],
        help="Object trimming group: image/profile key, Metadata_Plate, or whole object table.",
    )
    parser.add_argument(
        "--trim_metric",
        default="q95",
        choices=["q", "q95", "l2", "max"],
        help="Object-level robust-distance summary used for trimming.",
    )
    parser.add_argument(
        "--trim_quantile",
        type=float,
        default=0.95,
        help="Feature-wise absolute robust-z quantile used when --trim_metric is q/q95.",
    )
    parser.add_argument(
        "--trim_max_feature_missing_fraction",
        type=float,
        default=0.70,
        help=(
            "Drop features from trimming-distance calculation within a group above this missingness"
            " fraction."
        ),
    )
    parser.add_argument(
        "--trim_min_feature_fraction_per_object",
        type=float,
        default=0.25,
        help=(
            "Minimum fraction of usable features required for an object to receive a finite"
            " trimming distance."
        ),
    )
    parser.add_argument(
        "--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    return parser


def main() -> None:
    """Run the command-line profile builder.

    Returns:
        None.
    """
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(log_file=output_dir / "build_profiles.log", log_level=args.log_level)
    object_tables = parse_column_list(value=args.object_tables)
    build_profiles_from_folder(
        input_dir=args.input_dir,
        output_dir=output_dir,
        recursive=args.recursive,
        image_table=args.image_table,
        object_tables=object_tables,
        metadata_table=args.metadata_table,
        aggregate_statistic=args.aggregate_statistic,
        include_qc_numeric_features=args.include_qc_numeric_features,
        duplicate_image_policy=args.duplicate_image_policy,
        metadata_duplicate_policy=args.metadata_duplicate_policy,
        image_merge_keys=args.image_merge_keys,
        trim_objects=args.trim_objects,
        trim_keep_central_fraction=args.trim_keep_central_fraction,
        trim_scope=args.trim_scope,
        trim_metric=args.trim_metric,
        trim_quantile=args.trim_quantile,
        trim_max_feature_missing_fraction=args.trim_max_feature_missing_fraction,
        trim_min_feature_fraction_per_object=args.trim_min_feature_fraction_per_object,
        logger=logger,
    )
    logger.info("CPATK profile building complete")


if __name__ == "__main__":
    main()
