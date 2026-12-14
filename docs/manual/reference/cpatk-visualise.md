# cpatk-visualise

Create PCA/UMAP/heatmap/topology visualisations from CPATK tables.

Run `cpatk-visualise --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--input_table` | required | Path to the input matrix or metadata table. |
| `--output_dir` | required | Destination directory for this command's outputs. Use a separate directory per run or stage. |
| `--metadata_columns` | `` | Identifier and annotation columns to keep apart from numerical morphology features. |
| `--id_column` | `` | Column identifying the profile or perturbation in outputs and joins. |
| `--colour_columns` | `` | Metadata fields to use for separate colourings of the same coordinates. |
| `--latent_prefix` | unset | Prefix used to identify latent dimension columns. |
| `--digit_named_latents` | `False` | Allow latent dimensions with numerical column names. |
| `--aggregate_by_id` | `False` | Collapse repeated rows for each identifier before computing the selected analysis. |
| `--aggregate_method` | `median` | Statistic used when combining repeated profiles. Values: `median`, `mean`. |
| `--no_pca` | `False` | Skip PCA visualisation. |
| `--no_umap` | `False` | Skip the optional UMAP projection. |
| `--phate` | `False` | Add the PHATE projection when the optional dependency is installed. |
| `--no_heatmap` | `False` | Skip the clustered heatmap. |
| `--no_topology` | `False` | Skip neighbourhood topology visualisation. |
| `--no_interactive` | `False` | Skip interactive plot variants. |
| `--log_level` | `INFO` | Minimum severity written to the log. DEBUG gives the most detail. |
