# cpatk-generate-assay

Generate reproducible CellProfiler-style exports with independent plate maps and truth.

Run `cpatk-generate-assay --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--design` | required | Name of the simulated raw experiment to generate. Values: `dose_series`, `donor_response`, `sparse_cells`, `acquisition_null`, `time_course`, `rare_phenotype`, `plate_confounded`, `missing_sites`, `control_plate`, `paired_exports`. |
| `--seed` | `42` | Random seed for generating the example or sampling within this run. |
| `--output-dir` | required | Destination directory for this command's outputs. Use a separate directory per run or stage. |
