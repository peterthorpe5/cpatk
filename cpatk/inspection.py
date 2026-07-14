"""Inspection workflow for generic Cell Painting tables."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

import pandas as pd

from cpatk.features import make_column_inventory
from cpatk.io import list_supported_tables, read_table


def inspect_table_file(
    *,
    path: Union[str, Path],
    max_preview_rows: int = 10,
    logger: Optional[logging.Logger] = None,
) -> dict[str, pd.DataFrame]:
    """Inspect one table file.

    Parameters
    ----------
    path : Union[str, Path]
        Input table path.
    max_preview_rows : int
        Number of preview rows to keep.
    logger : Optional[logging.Logger]
        Optional logger.

    Returns
    -------
    dict[str, pd.DataFrame]
        Inspection tables.
    """
    data_frame = read_table(path=path, logger=logger)
    summary = pd.DataFrame.from_records(
        [
            {
                "path": str(path),
                "n_rows": int(data_frame.shape[0]),
                "n_columns": int(data_frame.shape[1]),
            }
        ]
    )
    return {
        "summary": summary,
        "column_inventory": make_column_inventory(data_frame=data_frame),
        "preview": data_frame.head(n=max_preview_rows),
    }


def inspect_directory(
    *,
    input_dir: Union[str, Path],
    logger: Optional[logging.Logger] = None,
) -> dict[str, pd.DataFrame]:
    """Inspect all recognised tables in a directory.

    Parameters
    ----------
    input_dir : Union[str, Path]
        Directory to inspect.
    logger : Optional[logging.Logger]
        Optional logger.

    Returns
    -------
    dict[str, pd.DataFrame]
        Directory-level inspection tables.
    """
    inventory = list_supported_tables(input_dir=input_dir)
    summaries = []
    columns = []
    failures = []
    for path_string in inventory.get("path", []):
        try:
            result = inspect_table_file(path=path_string, logger=logger)
        except Exception as error:
            if logger is not None:
                logger.warning(
                    "Skipping unreadable table during inspection: %s (%s)",
                    path_string,
                    error,
                )
            failures.append(
                {
                    "path": path_string,
                    "file_name": Path(path_string).name,
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                }
            )
            continue
        summary = result["summary"].copy()
        summaries.append(summary)
        column_inventory = result["column_inventory"].copy()
        column_inventory.insert(loc=0, column="file_name", value=Path(path_string).name)
        columns.append(column_inventory)
    if summaries:
        summary_table = pd.concat(summaries, ignore_index=True)
        column_table = pd.concat(columns, ignore_index=True)
    else:
        summary_table = pd.DataFrame(columns=["path", "n_rows", "n_columns"])
        column_table = pd.DataFrame()
    return {
        "file_inventory": inventory,
        "file_summary": summary_table,
        "column_inventory": column_table,
        "inspection_failure_report": pd.DataFrame.from_records(failures),
    }
