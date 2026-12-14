# cpatk-metadata

Step 1 metadata validation and formatting for Cell Painting projects. Writes formatted_metadata.tsv plus audit reports before profile building.

Run `cpatk-metadata --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--metadata_table` | required | Raw metadata or plate-map table. |
| `--output_dir` | required | Output directory for formatted metadata and reports. |
| `--annotation_tables` | unset | Optional comma-separated annotation tables to merge into the metadata. |
| `--merge_keys` | unset | Optional comma-separated merge keys, for example Metadata_Source_Plate,Metadata_Source_Well. |
| `--duplicate_policy` | `error` | How to handle duplicate annotation keys. Default: error. Values: `error`, `identical`, `first`. |
| `--allow_well_only` | `False` | Allow unsafe well-only merges when no plate/source-plate key is available. |
| `--plate_column` | unset | Explicit assay plate column in the main metadata table. Use this when the file also contains source/robot plate columns. |
| `--well_column` | unset | Explicit assay well column in the main metadata table. This is the well column expected to match CellProfiler output. |
| `--source_plate_column` | unset | Explicit source-library/robot plate column in the main metadata table. |
| `--source_well_column` | unset | Explicit source-library/robot well column in the main metadata table. |
| `--annotation_plate_column` | unset | Explicit assay plate column in annotation tables, if different from the main metadata table. |
| `--annotation_well_column` | unset | Explicit assay well column in annotation tables, if different from the main metadata table. |
| `--annotation_source_plate_column` | unset | Explicit source-library/robot plate column in annotation tables. |
| `--annotation_source_well_column` | unset | Explicit source-library/robot well column in annotation tables. |
| `--no_require_assay_keys` | `False` | Do not require the main metadata table to contain assay plate/well keys. Mainly for annotation-only audits. |
| `--log_level` | `INFO` | Minimum severity written to the log. DEBUG gives the most detail. Values: `DEBUG`, `INFO`, `WARNING`, `ERROR`. |
