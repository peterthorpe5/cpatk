# cpatk-classical

Run non-AI classical Cell Painting analysis.

Run `cpatk-classical --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--input_table` | required | Path to the input matrix or metadata table. |
| `--output_dir` | required | Destination directory for this command's outputs. Use a separate directory per run or stage. |
| `--metadata_columns` | unset | Identifier and annotation columns to keep apart from numerical morphology features. |
| `--feature_columns` | unset | Explicit morphology columns to model. Provide a comma-separated list when selecting columns. |
| `--id_column` | unset | Column identifying the profile or perturbation in outputs and joins. |
| `--colour_column` | unset | Metadata field supplying a colour category or numerical gradient in the plot. |
| `--cluster_group_columns` | unset | Metadata keys used to identify groups for cluster summaries. |
| `--distance_metric` | `cosine` | Distance used when comparing two profile vectors. |
| `--n_neighbours` | `10` | Number of nearest profiles retained or compared. |
| `--n_clusters` | `8` | Requested number of clusters. |
| `--run_tsne` | `False` | Add a t-SNE visualisation of the profiles. |
| `--threads` | `1` | Thread count for supported distance/native-library operations. |
| `--pca_dominance_warning_threshold` | `0.9` | Warn if a principal component accounts for an unusually large fraction of variance. |
| `--numerical_warning_abs_value` | `100.0` | Flag transformed values whose absolute magnitude exceeds this threshold. |
| `--numerical_warning_profile_norm_ratio` | `100.0` | Flag excessive differences in the lengths of transformed profile vectors. |
| `--log_level` | `INFO` | Minimum severity written to the log. DEBUG gives the most detail. |
