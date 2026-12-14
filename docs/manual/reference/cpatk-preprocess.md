# cpatk-preprocess

Preprocess generic Cell Painting profiles or build profiles from a folder first.

Run `cpatk-preprocess --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--input_table` | unset | Analysis-ready profile table to preprocess. |
| `--input_dir` | unset | Folder of Cell Painting Image/Object/metadata files to merge then preprocess. |
| `--output_dir` | required | Destination directory for this command's outputs. Use a separate directory per run or stage. |
| `--metadata_columns` | unset | Identifier and annotation columns to keep apart from numerical morphology features. |
| `--feature_columns` | unset | Explicit morphology columns to model. Provide a comma-separated list when selecting columns. |
| `--protected_features` | unset | Comma-separated feature names to protect from ordinary feature filters when they are present, numeric and not entirely missing. |
| `--protected_features_file` | unset | Optional text file with one feature name per line to protect from ordinary feature filters. Blank lines and lines beginning with # are ignored. |
| `--additional_metadata_columns` | unset | Additional identifier or annotation columns to exclude from the numerical feature matrix. |
| `--aggregate_by` | unset | Column or columns defining which input profiles contribute to one aggregate. |
| `--image_table` | unset | When --input_dir is used, optional explicit Image/profile backbone table path. |
| `--object_tables` | unset | When --input_dir is used, optional comma-separated object table paths. |
| `--metadata_table` | unset | When --input_dir is used, optional external metadata/platemap table path. |
| `--recursive` | `False` | When --input_dir is used, search recursively for input tables. |
| `--aggregate_statistic` | `median` | Summary statistic across rows within each aggregation group. Values: `median`, `mean`. |
| `--duplicate_image_policy` | `error` | When --input_dir is used, policy for duplicate ImageNumber rows. Default: error. Values: `error`, `identical`, `first`. |
| `--metadata_duplicate_policy` | `error` | When --input_dir is used, policy for duplicate metadata keys. Default: error. Values: `error`, `identical`, `first`. |
| `--image_merge_keys` | unset | When --input_dir is used, optional comma-separated image/object merge keys. Use Metadata_Plate,ImageNumber for independent multi-plate CellProfiler exports. |
| `--trim_objects` | `False` | When --input_dir is used, optionally trim extreme object rows before object-table aggregation. Disabled by default. |
| `--trim_keep_central_fraction` | `0.9` | When --trim_objects is used, fraction of object rows to keep within each trimming group. |
| `--trim_scope` | `image` | Object trimming group: image/profile key, Metadata_Plate, or whole object table. Values: `image`, `plate`, `global`. |
| `--trim_metric` | `q95` | Object-level robust-distance summary used for trimming. Values: `q`, `q95`, `l2`, `max`. |
| `--trim_quantile` | `0.95` | Feature-wise absolute robust-z quantile used when --trim_metric is q/q95. |
| `--trim_max_feature_missing_fraction` | `0.7` | Drop features from trimming-distance calculation within a group above this missingness fraction. |
| `--trim_min_feature_fraction_per_object` | `0.25` | Minimum fraction of usable features required for an object to receive a finite trimming distance. |
| `--imputation_method` | `median` | Rule for estimating a missing numerical measurement from available values. Values: `median`, `mean`, `zero`, `knn`, `group_median`, `group_mean`. |
| `--imputation_group_columns` | unset | Metadata columns defining local groups for missing-value replacement. |
| `--add_missing_indicators` | `False` | Append binary features recording which retained measurements were missing before imputation. |
| `--include_missing_indicators_in_correlation_filter` | `False` | Include missingness indicators in correlation filtering. Default: retain indicators separately. |
| `--minimum_missing_indicator_fraction` | `0.0` | Minimum fraction of missing values that qualifies a feature for a missingness indicator. |
| `--include_qc_numeric_features` | `False` | Permit numeric QC fields in feature selection. Review them for acquisition or identity information. |
| `--winsorise_lower_quantile` | unset | Lower quantile used to clip extreme values when winsorisation is enabled. |
| `--winsorise_upper_quantile` | unset | Upper quantile used to clip extreme values when winsorisation is enabled. |
| `--reference_normalisation_method` | `none` | Reference transformation applied before downstream analysis, for example centring or a robust z-score. Values: `none`, `robust_z`, `median_center`, `zscore`. |
| `--reference_column` | unset | Column identifying the control or reference population. |
| `--reference_values` | unset | Values identifying reference profiles in the reference column. |
| `--reference_group_columns` | unset | Fields defining strata within which reference normalisation is calculated. |
| `--reference_minimum_scale_absolute` | `1e-06` | Absolute lower bound for reference scale estimates. |
| `--reference_minimum_scale_fraction` | `0.001` | Reference scale floor as a fraction of full-group dispersion. |
| `--reference_scale_floor_policy` | `clip` | Rule for handling very small reference dispersions when dividing by a scale. Values: `clip`, `replace_one`, `error`. |
| `--reference_normalised_value_clip` | `50.0` | Clip robust-z/z-score values after reference normalisation; use 0 to disable. |
| `--numerical_warning_abs_value` | `100.0` | Flag transformed values whose absolute magnitude exceeds this threshold. |
| `--numerical_warning_profile_norm_ratio` | `100.0` | Flag excessive differences in the lengths of transformed profile vectors. |
| `--batch_centering_method` | `none` | Location statistic or disabled setting for batch centring. Values: `none`, `median_center`, `mean_center`. |
| `--batch_centering_columns` | unset | Metadata fields identifying the group whose location is removed during batch centring. |
| `--batch_correction_method` | `none` | Optional ComBat-style location/scale batch correction. Disabled by default. Values: `none`, `combat_location_scale`. |
| `--batch_column` | unset | Batch column for ComBat-style correction, for example Metadata_Plate. |
| `--batch_protect_columns` | unset | Comma-separated biological/protected columns for batch-confounding checks, for example Metadata_Compound,Metadata_MOA. |
| `--batch_correction_min_batch_size` | `3` | Minimum group size for fitting the requested adjustment. |
| `--replicate_group_columns` | unset | Comma-separated columns defining replicate groups for before/after QC, for example Metadata_Compound,Metadata_Dose. |
| `--batch_report_columns` | unset | Comma-separated metadata columns for before/after PC association checks, for example Metadata_Plate,Metadata_Batch. |
| `--replicate_excluded_group_values` | `empty,blank,missing,none,na,nan` | Comma-separated replicate-group values excluded from pairwise replicate QC. |
| `--replicate_max_pairs_per_group` | `10000` | Maximum reproducibly sampled replicate pairs per group. |
| `--replicate_random_state` | `42` | Seed used when only a subset of replicate pairs can be examined. |
| `--max_missing_indicators` | `500` | Cap on the number of missingness indicators created. |
| `--scaling_method` | `robust` | Rule for rescaling numerical features prior to downstream analysis. Values: `robust`, `standard`, `minmax`, `none`. |
| `--max_feature_missing_fraction` | `0.2` | Largest permitted fraction of profiles missing a given feature before that feature is discarded. |
| `--max_sample_missing_fraction` | `0.5` | Largest permitted fraction of missing features for a profile before it is excluded. |
| `--min_feature_variance` | `1e-12` | Minimum feature variance before imputation/scaling. Protected usable features can be rescued from this ordinary filter. |
| `--max_absolute_correlation` | `0.95` | Remove redundant features beyond this absolute correlation threshold when filtering is enabled. |
| `--correlation_method` | `spearman` | Correlation method for redundant-feature filtering. Default: spearman, which is usually safer for non-normal Cell Painting features. Values: `pearson`, `spearman`, `kendall`. |
| `--correlation_filter_strategy` | `variance` | Which feature to prioritise within highly correlated sets. Default: variance, retaining the highest-variance feature first. Values: `variance`, `min_redundancy`, `table_order`. |
| `--max_features_for_correlation` | `5000` | Maximum feature count for full pairwise correlation filtering. Larger matrices skip this step with an audit row. |
| `--max_zero_fraction` | `1.0` | Maximum allowed fraction of exact zero values per feature; 1.0 disables this filter. |
| `--disable_all_zero_row_filter` | `False` | Disable removal of rows whose observed retained feature values are all zero. By default this filter runs after all input files have been merged and before imputation. |
| `--all_zero_row_tolerance` | `0.0` | Absolute tolerance for treating a feature value as zero in the all-zero row filter. |
| `--disable_correlation_filter` | `False` | Keep redundant features that the configured correlation threshold would otherwise remove. |
| `--disable_metadata_standardisation` | `False` | Keep the original metadata column naming during profile construction. |
| `--keep_unnamed_index_columns` | `False` | Retain imported unnamed index fields. Check whether these are identifiers before modelling. |
| `--disable_plots` | `False` | Skip figure generation for this stage. |
| `--disable_html_report` | `False` | Skip HTML generation for this stage. Numerical results are still written. |
| `--log_level` | `INFO` | Minimum severity written to the log. DEBUG gives the most detail. |
