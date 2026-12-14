# cpatk-moa

Run MOA classification, pseudo-anchor generation and centroid scoring for generic Cell Painting features or CLIPn embeddings.

Run `cpatk-moa --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--input_table` | required | Path to the input matrix or metadata table. |
| `--output_dir` | required | Destination directory for this command's outputs. Use a separate directory per run or stage. |
| `--class_column` | unset | Known MOA/class column. If provided, CPATK runs supervised centroid/KNN validation and can use this as the anchor MOA column. |
| `--id_column` | `cpd_id` | Column identifying the profile or perturbation in outputs and joins. |
| `--metadata_columns` | unset | Identifier and annotation columns to keep apart from numerical morphology features. |
| `--feature_columns` | unset | Explicit morphology columns to model. Provide a comma-separated list when selecting columns. |
| `--min_class_size` | `2` | Minimum class support for inclusion in the supervised or attribution calculation. |
| `--metric` | `cosine` | Similarity or distance convention used in the selected analysis. |
| `--top_n` | `5` | Maximum number of ranked items retained by this step. |
| `--run_knn` | `False` | Run the nearest-neighbour mechanism classifier. |
| `--n_neighbors` | `5` | Number of nearest profiles used by this implementation. |
| `--anchor_table` | unset | Optional TSV/CSV/Parquet/Excel table containing id_column and an MOA/anchor column. If omitted, --class_column or --make_pseudo_anchors can supply anchors. |
| `--anchor_moa_column` | `pseudo_moa` | Reference-table column giving the mechanism label to predict. |
| `--make_pseudo_anchors` | `False` | Construct reference groups by clustering when curated mechanism anchors are unavailable. |
| `--pseudo_anchor_method` | `bootstrap` | Clustering or resampling procedure used to define pseudo-reference groups. Values: `simple`, `bootstrap`. |
| `--n_clusters` | `30` | Requested number of clusters. |
| `--auto_k` | `False` | Compare the requested candidate cluster counts before choosing a value. |
| `--k_values` | `8,12,16,24,32` | Candidate cluster counts or neighbourhood cut-offs evaluated by this command. |
| `--n_bootstraps` | `50` | Number of resampling repetitions used to estimate stability or construct pseudo-anchors. |
| `--subsample_fraction` | `0.8` | Fraction of available profiles selected in each pseudo-anchor resample. |
| `--pseudo_anchor_label_table` | unset | Optional compound-to-phenotype table used to annotate pseudo-anchor clusters and create a conservative final MOA label column. |
| `--pseudo_anchor_label_id_column` | `cpd_id` | Identifier joining profiles to the optional pseudo-anchor label table. |
| `--pseudo_anchor_label_column` | `label` | Column carrying any curated mechanism labels used to interpret pseudo-anchors. |
| `--pseudo_anchor_label_split_regex` | unset | Optional regular expression for splitting multi-label phenotype cells. Omit to preserve each cell as one curated label. |
| `--pseudo_anchor_final_moa_column` | `moa_final` | Name of the output field for the assigned pseudo-anchor mechanism. |
| `--pseudo_anchor_label_min_labelled_fraction` | `0.2` | Minimum share of members with external labels before naming a pseudo-anchor. |
| `--pseudo_anchor_label_min_dominant_fraction` | `0.5` | Minimum share of annotated members supporting the dominant label. |
| `--pseudo_anchor_label_top_n` | `3` | Maximum number of candidate class labels listed for a pseudo-anchor. |
| `--annotate_pseudo_anchors_only` | `False` | Annotate pseudo-anchor clusters with phenotype labels but keep pseudo_moa as the centroid-scoring label. |
| `--aggregate_method` | `median` | Statistic used when combining repeated profiles. Values: `median`, `mean`. |
| `--centroid_method` | `median` | Method for estimating the representative feature vector of a class. Values: `median`, `mean`. |
| `--n_subcentroids` | `1` | Number of representative centres allowed within each mechanism class. |
| `--shrinkage` | `0.0` | Weight used to pull class representatives towards the common reference centre. |
| `--adaptive_shrinkage` | `False` | Use class support to set centroid shrinkage separately for each class. |
| `--adaptive_c` | `0.5` | Constant controlling how strongly small classes are pulled towards the shared reference centroid. |
| `--adaptive_max` | `0.3` | Upper limit on the adaptive centroid shrinkage weight. |
| `--score_method` | `cosine` | Rule for scoring query-to-reference similarity, including any local neighbourhood correction. Values: `cosine`, `csls`. |
| `--csls_k` | `10` | Neighbourhood size used by cross-domain similarity local scaling to penalise hubs. |
| `--score_collapse` | `max` | Rule for combining multiple subcentroid scores into one score per mechanism. Values: `max`, `mean`, `median`. |
| `--n_permutations` | `100` | Number of randomised datasets or label permutations used to construct the selected null distribution. |
| `--distance_metrics` | `cosine,spearman` | Distance metrics to compute and compare. |
| `--make_projection_plots` | `False` | Write low-dimensional plots of the fitted or selected representation. |
| `--projection` | `both` | Projection method or coordinate convention used in the requested plot. Values: `pca`, `umap`, `both`. |
| `--umap_n_neighbors` | `15` | Local neighbourhood size used by UMAP. |
| `--umap_min_dist` | `0.1` | Minimum-distance parameter controlling how tightly points may group in the UMAP display. |
| `--interactive` | `False` | Request interactive figures where supported by the installed plotting dependencies. |
| `--random_state` | `0` | Seed for stochastic fitting, sampling or projections. |
| `--disable_html_report` | `False` | Skip HTML generation for this stage. Numerical results are still written. |
| `--log_level` | `INFO` | Minimum severity written to the log. DEBUG gives the most detail. |
