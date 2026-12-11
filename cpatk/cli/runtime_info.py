"""Command-line runtime provenance for CPATK workflows."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cpatk.io import write_table
from cpatk.logging_utils import configure_logging
from cpatk.runtime_info import collect_runtime_info


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser.

    Returns:
        Parser object.
    """
    parser = argparse.ArgumentParser(
        description="Write CPATK, Python and dependency versions as TSV."
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional .tsv output path. The table is printed when omitted.",
    )
    parser.add_argument(
        "--check-device", action="store_true", help="Query PyTorch for CUDA and the GPU name."
    )
    parser.add_argument("--log_level", default="INFO")
    return parser


def main() -> None:
    """Run the command-line entry point.

    Returns:
        None.
    """
    args = build_parser().parse_args()
    logger = configure_logging(
        log_file=args.output.with_suffix(".log") if args.output else None,
        log_level=args.log_level,
        logger_name="cpatk.runtime_info",
    )
    table = collect_runtime_info(check_device=args.check_device)
    if args.output is None:
        sys.stdout.write(table.to_csv(sep="\t", index=False))
        return
    write_table(data_frame=table, path=args.output, logger=logger)
    logger.info("Wrote CPATK runtime provenance: %s", args.output)


if __name__ == "__main__":
    main()
