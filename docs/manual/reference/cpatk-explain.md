# cpatk-explain

Run CPATK feature attribution and neighbourhood explanation.

Run `cpatk-explain --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--input_table` | required | Path to the input matrix or metadata table. |
| `--output_dir` | required | Destination directory for this command's outputs. Use a separate directory per run or stage. |
| `--class_column` | unset | Known class/MOA column for global supervised feature attribution. |
| `--metadata_columns` | unset | Identifier and annotation columns to keep apart from numerical morphology features. |
| `--feature_columns` | unset | Explicit morphology columns to model. Provide a comma-separated list when selecting columns. |
| `--model_name` | `random_forest` | Estimator used for fitting, validation or feature attribution. |
| `--n_repeats` | `10` | Number of repeated randomisations or fits for this stage. |
| `--include_shap` | `False` | Compute SHAP model attributions using the optional SHAP dependency. |
| `--max_shap_background` | `200` | Upper limit on background profiles used in SHAP calculations. |
| `--max_shap_explain` | `200` | Upper limit on profiles for which SHAP values are calculated. |
| `--id_column` | `cpd_id` | Profile identifier column for query/neighbour analysis. |
| `--query_ids` | unset | One or more query IDs; comma-separated values are also accepted. Accepts one or more separate values. |
| `--query_file` | unset | Optional text/CSV/TSV file containing query IDs. |
| `--nn_file` | unset | Nearest-neighbour table with cpd_id/query_id and neighbour_id columns. |
| `--n_neighbours` | `5` | Number of nearest profiles retained or compared. |
| `--run_neighbourhood_shap` | `False` | Compute SHAP explanations for the selected query neighbourhoods. |
| `--run_query_background_shap` | `False` | Run a local SHAP-style binary explanation for each query ID versus the configured background/control values, for example compound vs DMSO. |
| `--run_feature_tests` | `False` | Test individual features across the query and comparison groups. |
| `--background_column` | `cpd_type` | Metadata field used to select comparison profiles for a query. |
| `--background_values` | `DMSO,control,negative_control` | Values of the background field eligible for the comparison. |
| `--test` | `mw` | Statistical test used for feature contrasts between the query and comparison group. Values: `mw`, `ks`. |
| `--n_top_features` | `20` | Number of top-ranked features to retain in the explanation output. |
| `--n_dependence_plots` | `5` | Number of top-ranked features to show in SHAP dependence plots. |
| `--threads` | `1` | Thread count for supported permutation, tree and SHAP operations. |
| `--disable_html_report` | `False` | Skip HTML generation for this stage. Numerical results are still written. |
| `--log_level` | `INFO` | Minimum severity written to the log. DEBUG gives the most detail. |
