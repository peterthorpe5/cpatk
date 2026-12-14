# cpatk-layout

Run plate-layout diagnostics.

Run `cpatk-layout --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--input_table` | required | Path to the input matrix or metadata table. |
| `--output_dir` | required | Destination directory for this command's outputs. Use a separate directory per run or stage. |
| `--well_column` | `Well_Metadata` | Metadata field identifying a physical well address. |
| `--metric_columns` | required | Numerical fields to summarise or test for acquisition trends. |
| `--grouping_columns` | unset | Metadata fields used to group rows for the selected calculation. |
| `--log_level` | `INFO` | Minimum severity written to the log. DEBUG gives the most detail. |
