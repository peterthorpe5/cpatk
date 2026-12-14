# cpatk-build-profiles

Build an analysis-ready profile table from a folder containing Cell Painting Image/Object/metadata exports.

Run `cpatk-build-profiles --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--input_dir` | required | Folder containing CSV, TSV, gzipped, Parquet or Excel tables. |
| `--output_dir` | required | Output directory for merged profiles and audit reports. |
| `--image_table` | unset | Optional explicit Image/profile backbone table path. |
| `--object_tables` | unset | Optional comma-separated object table paths. If omitted, object tables are inferred. |
| `--metadata_table` | unset | Optional external metadata/platemap table path. |
| `--recursive` | `False` | Search input_dir recursively. |
| `--aggregate_statistic` | `median` | Summary statistic across rows within each aggregation group. Values: `median`, `mean`. |
| `--include_qc_numeric_features` | `False` | Permit numeric QC fields in feature selection. Review them for acquisition or identity information. |
| `--duplicate_image_policy` | `error` | Policy for duplicate ImageNumber rows in the backbone table. Default: error. Values: `error`, `identical`, `first`. |
| `--metadata_duplicate_policy` | `error` | Policy for duplicate plate/well rows in external metadata. Default: error. Values: `error`, `identical`, `first`. |
| `--image_merge_keys` | unset | Optional comma-separated keys for image/object merging. Use Metadata_Plate,ImageNumber for independent multi-plate exports where ImageNumber restarts. |
| `--trim_objects` | `False` | Optionally trim extreme object rows before object-table aggregation. Disabled by default. |
| `--trim_keep_central_fraction` | `0.9` | When --trim_objects is used, fraction of object rows to keep within each trimming group. |
| `--trim_scope` | `image` | Object trimming group: image/profile key, Metadata_Plate, or whole object table. Values: `image`, `plate`, `global`. |
| `--trim_metric` | `q95` | Object-level robust-distance summary used for trimming. Values: `q`, `q95`, `l2`, `max`. |
| `--trim_quantile` | `0.95` | Feature-wise absolute robust-z quantile used when --trim_metric is q/q95. |
| `--trim_max_feature_missing_fraction` | `0.7` | Drop features from trimming-distance calculation within a group above this missingness fraction. |
| `--trim_min_feature_fraction_per_object` | `0.25` | Minimum fraction of usable features required for an object to receive a finite trimming distance. |
| `--log_level` | `INFO` | Minimum severity written to the log. DEBUG gives the most detail. Values: `DEBUG`, `INFO`, `WARNING`, `ERROR`. |
