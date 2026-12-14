# cpatk-validate-assays

Run the raw-assay benchmarks through the installed project workflow and verify truth.

Run `cpatk-validate-assays --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--output-dir` | required | Destination directory for this command's outputs. Use a separate directory per run or stage. |
| `--seeds` | `[42, 101, 202, 303, 404]` | Seeds to repeat independently. Pass the values in the syntax shown in the command help. Accepts one or more separate values. |
| `--designs` | `['dose_series', 'donor_response', 'sparse_cells', 'acquisition_null', 'time_course', 'rare_phenotype', 'plate_confounded', 'missing_sites', 'control_plate', 'paired_exports']` | Raw experiment designs to validate. Use the listed names as separate values where shown. Values: `dose_series`, `donor_response`, `sparse_cells`, `acquisition_null`, `time_course`, `rare_phenotype`, `plate_confounded`, `missing_sites`, `control_plate`, `paired_exports`. Accepts one or more separate values. |
