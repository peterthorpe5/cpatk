"""Command-line profile aggregation for CPATK."""

from __future__ import annotations

import argparse
from pathlib import Path

from cpatk.aggregation import aggregate_profile_table, summarise_replicate_structure
from cpatk.features import parse_column_list
from cpatk.io import read_table, write_excel_workbook, write_table
from cpatk.logging_utils import configure_logging


def build_parser() -> argparse.ArgumentParser:
    """Build the aggregation command-line parser.

    Returns
    -------
    argparse.ArgumentParser
        Argument parser configured with the command-line options, defaults, validation rules, and help text for this command.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate CPATK profile tables into classical or "
            "replicate-preserving matrices."
        )
    )
    parser.add_argument("--input_table", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--group_columns", required=True)
    parser.add_argument("--feature_columns", default=None)
    parser.add_argument("--metadata_columns", default=None)
    parser.add_argument("--preserve_metadata_columns", default=None)
    parser.add_argument(
        "--metadata_preservation_policy",
        choices=[
            "drop_nonconstant_columns",
            "preserve_constant_groups",
            "error",
        ],
        default="drop_nonconstant_columns",
        help=(
            "How to handle requested metadata that varies within an aggregation "
            "group. The production default drops the ambiguous column entirely."
        ),
    )
    parser.add_argument("--statistic", default="median", choices=["median", "mean"])
    parser.add_argument("--minimum_rows_per_group", type=int, default=1)
    parser.add_argument("--positive_column", default=None)
    parser.add_argument(
        "--ignored_positive_values",
        default="empty,blank,missing,none,na,nan",
    )
    parser.add_argument(
        "--output_format", default="parquet", choices=["parquet", "tsv.gz", "tsv"]
    )
    parser.add_argument("--log_level", default="INFO")
    return parser


def main() -> None:
    """Run profile aggregation.

    Returns
    -------
    None
        None.
    """
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(
        log_file=output_dir / "aggregation.log",
        log_level=args.log_level,
    )
    data_frame = read_table(path=args.input_table, logger=logger)
    aggregated, audit = aggregate_profile_table(
        data_frame=data_frame,
        group_columns=parse_column_list(value=args.group_columns) or [],
        feature_columns=parse_column_list(value=args.feature_columns),
        metadata_columns=parse_column_list(value=args.metadata_columns),
        preserve_metadata_columns=parse_column_list(
            value=args.preserve_metadata_columns
        ),
        statistic=args.statistic,
        minimum_rows_per_group=args.minimum_rows_per_group,
        metadata_preservation_policy=args.metadata_preservation_policy,
        logger=logger,
    )
    suffix = args.output_format
    output_path = output_dir / f"aggregated_profiles.{suffix}"
    write_table(data_frame=aggregated, path=output_path, logger=logger)
    write_table(
        data_frame=audit, path=output_dir / "aggregation_summary.tsv", logger=logger
    )
    tables = {"aggregation_summary": audit}
    if args.positive_column:
        replicate_report = summarise_replicate_structure(
            data_frame=aggregated,
            positive_column=args.positive_column,
            ignored_values=parse_column_list(value=args.ignored_positive_values),
        )
        write_table(
            data_frame=replicate_report,
            path=output_dir / "replicate_structure_report.tsv",
            logger=logger,
        )
        tables["replicate_structure_report"] = replicate_report
        if not replicate_report.empty:
            n_repeated = int(replicate_report["n_repeated_trainable_labels"].iloc[0])
            fraction = float(
                replicate_report["fraction_profiles_in_repeated_trainable_labels"].iloc[
                    0
                ]
            )
            if n_repeated < 3 or fraction < 0.25:
                logger.warning(
                    "The aggregated matrix may be underpowered for supervised "
                    "contrastive learning: "
                    "n_repeated_trainable_labels=%s fraction_profiles_in_repeated_labels=%.3f",
                    n_repeated,
                    fraction,
                )
    write_excel_workbook(
        tables=tables,
        path=output_dir / "aggregation_summary.xlsx",
        logger=logger,
    )
    logger.info("CPATK aggregation complete: %s", output_path)


if __name__ == "__main__":
    main()
