# cpatk-runtime-info

Write CPATK, Python and dependency versions as TSV.

Run `cpatk-runtime-info --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--output` | unset | Optional .tsv output path. The table is printed when omitted. |
| `--check-device` | `False` | Query PyTorch for CUDA and the GPU name. |
| `--log_level` | `INFO` | Minimum severity written to the log. DEBUG gives the most detail. |
