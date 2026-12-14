# cpatk-strategy-summary

Summarise CPATK preprocessing/normalisation strategies.

Run `cpatk-strategy-summary --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--strategy_root` | required | Parent directory containing the preprocessing strategies to compare. |
| `--output_table` | required | Path for the output table. Use a TSV, compressed TSV or supported Parquet suffix. |
| `--batch_column` | `Metadata_Plate` | Metadata column identifying a technical batch or plate. |
| `--compound_column` | `Metadata_Compound` | Field containing compound identity. Use the same identifier across doses and replicates. |
| `--log_level` | `INFO` | Minimum severity written to the log. DEBUG gives the most detail. |
