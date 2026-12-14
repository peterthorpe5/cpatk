# cpatk-combine-profiles

Combine multiple already-built CPATK profile tables into one joint table. This is the recommended route for independent multi-plate CellProfiler exports.

Run `cpatk-combine-profiles --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--profile_tables` | required | Comma-separated profile tables to combine. |
| `--output_dir` | required | Output directory for combined profiles and reports. |
| `--source_labels` | unset | Optional comma-separated source labels, one per table. |
| `--key_columns` | unset | Optional comma-separated unique profile keys. For image-level profiles, use a key that includes image identity, for example Metadata_Profile_Source,Metadata_Plate,ImageNumber. If omitted, CPATK prefers source, plate and image identity where available. |
| `--feature_join` | `union` | Use the shared feature intersection or the requested combined feature set. Values: `union`, `intersection`. |
| `--duplicate_policy` | `error` | Action when the same key occurs more than once. Values: `error`, `allow`. |
| `--log_level` | `INFO` | Minimum severity written to the log. DEBUG gives the most detail. Values: `DEBUG`, `INFO`, `WARNING`, `ERROR`. |
