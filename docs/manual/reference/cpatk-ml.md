# cpatk-ml

Run CPATK supervised ML classification.

Run `cpatk-ml --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--input_table` | required | Path to the input matrix or metadata table. |
| `--output_dir` | required | Destination directory for this command's outputs. Use a separate directory per run or stage. |
| `--class_column` | required | Metadata column containing the known class used for supervised fitting and scoring. |
| `--metadata_columns` | unset | Identifier and annotation columns to keep apart from numerical morphology features. |
| `--feature_columns` | unset | Explicit morphology columns to model. Provide a comma-separated list when selecting columns. |
| `--model_name` | `random_forest` | Estimator used for fitting, validation or feature attribution. |
| `--compare_models` | `False` | Evaluate all estimators named in models on the classification task. |
| `--models` | `knn,random_forest,extra_trees,gradient_boosting,logistic_regression,linear_svm` | Comma-separated estimators to include in the model comparison. |
| `--n_splits` | `5` | Number of cross-validation folds. Check that the smallest class has enough observations. |
| `--threads` | `1` | Thread count for supported estimators and cross-validation. |
| `--disable_html_report` | `False` | Skip HTML generation for this stage. Numerical results are still written. |
| `--log_level` | `INFO` | Minimum severity written to the log. DEBUG gives the most detail. |
