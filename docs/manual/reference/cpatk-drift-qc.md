# cpatk-drift-qc

Run per-compartment object-level acquisition drift QC.

Run `cpatk-drift-qc --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--input_dir` | required | Directory containing the stage input files. |
| `--output_dir` | required | Destination directory for this command's outputs. Use a separate directory per run or stage. |
| `--image_col` | `ImageNumber` | Column identifying image acquisition index in the input. |
| `--include_glob` | `[]` | Filename glob restricting which inputs are discovered. Repeat this option for each entry. |
| `--feature_columns` | `` | Explicit morphology columns to model. Provide a comma-separated list when selecting columns. |
| `--max_features` | `200` | Upper limit on features considered in this stage. |
| `--plot_top_n` | `8` | Maximum number of top-ranked items displayed in plots. |
| `--min_points` | `50` | Minimum number of usable observations needed to estimate an acquisition trend. |
| `--log_level` | `INFO` | Minimum severity written to the log. DEBUG gives the most detail. |
