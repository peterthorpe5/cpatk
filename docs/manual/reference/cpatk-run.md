# cpatk-run

Run a baseline Cell Painting analysis on one or more annotated exports.

Run `cpatk-run --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--config` | required | Path to the project JSON describing sources, plate map, identity, blocking and exclusions. |
| `--output-dir` | required | Destination directory for this command's outputs. Use a separate directory per run or stage. |
