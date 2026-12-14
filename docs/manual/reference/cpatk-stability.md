# cpatk-stability

Run CPATK reproducibility and stability checks.

Run `cpatk-stability --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--input_table` | required | Path to the input matrix or metadata table. |
| `--output_dir` | required | Destination directory for this command's outputs. Use a separate directory per run or stage. |
| `--metadata_columns` | unset | Identifier and annotation columns to keep apart from numerical morphology features. |
| `--feature_columns` | unset | Explicit morphology columns to model. Provide a comma-separated list when selecting columns. |
| `--replicate_group_columns` | unset | Fields that together define a biological replicate group. Include dose when doses are distinct. |
| `--replicate_excluded_group_values` | `empty,blank,missing,none,na,nan` | Control or missing labels to omit when assembling replicate groups. |
| `--replicate_max_pairs_per_group` | `10000` | Upper limit on replicate pairs sampled from each group. |
| `--replicate_random_state` | `42` | Seed used when only a subset of replicate pairs can be examined. |
| `--n_clusters` | `8` | Requested number of clusters. |
| `--k_values` | unset | Optional comma-separated K values, e.g. 2,3,4,5,6. |
| `--n_bootstraps` | `50` | Number of resampling repetitions used to estimate stability or construct pseudo-anchors. |
| `--n_permutations` | `100` | Number of randomised datasets or label permutations used to construct the selected null distribution. |
| `--n_neighbours` | `10` | Number of nearest profiles retained or compared. |
| `--sample_fraction` | `0.8` | Fraction of profiles sampled in each cluster stability repeat. |
| `--feature_fraction` | `0.8` | Fraction of morphology features sampled in each neighbourhood stability repeat. |
| `--disable_html_report` | `False` | Skip HTML generation for this stage. Numerical results are still written. |
| `--log_level` | `INFO` | Minimum severity written to the log. DEBUG gives the most detail. |
