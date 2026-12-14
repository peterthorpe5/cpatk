# cpatk-aggregate

Aggregate CPATK profile tables into classical or replicate-preserving matrices.

Run `cpatk-aggregate --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--input_table` | required | Path to the input matrix or metadata table. |
| `--output_dir` | required | Destination directory for this command's outputs. Use a separate directory per run or stage. |
| `--group_columns` | required | Columns jointly identifying the aggregate or analytical group. |
| `--feature_columns` | unset | Explicit morphology columns to model. Provide a comma-separated list when selecting columns. |
| `--metadata_columns` | unset | Identifier and annotation columns to keep apart from numerical morphology features. |
| `--preserve_metadata_columns` | unset | Additional annotation fields to carry into the aggregated table. |
| `--metadata_preservation_policy` | `drop_nonconstant_columns` | How to handle requested metadata that varies within an aggregation group. The production default drops the ambiguous column entirely. Values: `drop_nonconstant_columns`, `preserve_constant_groups`, `error`. |
| `--statistic` | `median` | Summary statistic used across contributing rows, for example median or mean. Values: `median`, `mean`. |
| `--minimum_rows_per_group` | `1` | Minimum contributing profiles required for an aggregate. |
| `--positive_column` | unset | Metadata label defining which profiles count as positives in contrastive training. |
| `--ignored_positive_values` | `empty,blank,missing,none,na,nan` | Labels excluded from supervised positive-pair learning, for example vehicle or empty controls. |
| `--output_format` | `parquet` | Select the table serialisation format supported by this command. Values: `parquet`, `tsv.gz`, `tsv`. |
| `--log_level` | `INFO` | Minimum severity written to the log. DEBUG gives the most detail. |
