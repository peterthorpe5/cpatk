# cpatk-inspect

Inspect Cell Painting tables.

Run `cpatk-inspect --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--input_dir` | required | Directory containing the stage input files. |
| `--output_dir` | required | Destination directory for this command's outputs. Use a separate directory per run or stage. |
| `--log_level` | `INFO` | Minimum severity written to the log. DEBUG gives the most detail. |
