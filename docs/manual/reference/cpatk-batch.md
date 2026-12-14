# cpatk-batch

Run CPATK batch/domain diagnostics.

Run `cpatk-batch --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--input_table` | required | Path to the input matrix or metadata table. |
| `--output_dir` | required | Destination directory for this command's outputs. Use a separate directory per run or stage. |
| `--metadata_columns` | unset | Identifier and annotation columns to keep apart from numerical morphology features. |
| `--feature_columns` | unset | Explicit morphology columns to model. Provide a comma-separated list when selecting columns. |
| `--batch_column` | required | Metadata column identifying a technical batch or plate. |
| `--columns_to_test` | unset | Metadata variables to compare with principal components. |
| `--threads` | `1` | Thread count for supported batch-prediction operations. |
| `--log_level` | `INFO` | Minimum severity written to the log. DEBUG gives the most detail. |
