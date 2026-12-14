# cpatk-report

Create a CPATK HTML summary report.

Run `cpatk-report --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--output_html` | required | Path for the generated HTML report. |
| `--embed_tables` | `False` | Embed full input tables as downloadable gzip TSVs. |
| `--title` | `CPATK Cell Painting analysis report` | Title shown at the top of the generated report. |
| `--table` | `[]` | Named input table for the HTML report. Supply a label and path in the documented format. Repeat this option for each entry. |
| `--disable_auto_discover_tables` | `False` | Only show explicitly named evidence tables. |
| `--plot` | `[]` | Request the plots provided by this command. Repeat this option for each entry. |
| `--narrative` | unset | Text to include in the report's interpretation section. |
| `--warning` | `[]` | Warning text to include with the report's numerical results. Repeat this option for each entry. |
| `--disable_auto_discover_plots` | `False` | Do not automatically add SVG/PDF/PNG/HTML outputs below the report directory. |
| `--auto_plot_root` | unset | Directory to scan for plots. Defaults to the output HTML parent directory. |
| `--max_auto_plots` | `200` | Maximum number of auto-discovered plot/output files to include. |
| `--max_table_rows` | `50` | Maximum preview rows to show for each table in the HTML report. |
| `--strategy_root` | unset | Optional preprocessing strategy-comparison root to summarise in the report. |
| `--strategy_batch_column` | `Metadata_Plate` | Batch column used for strategy-comparison scoring. |
| `--strategy_compound_column` | `Metadata_Compound` | Compound/treatment column used for strategy-comparison scoring. |
| `--export_method_guide` | `False` | Write the bundled ML/NN method guide beside the report. |
| `--log_level` | `INFO` | Minimum severity written to the log. DEBUG gives the most detail. |
