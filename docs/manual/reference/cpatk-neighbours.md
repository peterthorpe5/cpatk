# cpatk-neighbours

Create nearest-neighbour plots and overlap summaries.

Run `cpatk-neighbours --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--output_dir` | required | Destination directory for this command's outputs. Use a separate directory per run or stage. |
| `--input_neighbours` | unset | Path to a ranked-neighbour table to inspect or compare. |
| `--compounds` | `` | Comma-separated compounds to plot; first two are compared. |
| `--baseline_neighbours` | unset | Path to the reference ranked-neighbour table against which to compare the input ranking. |
| `--run_neighbours` | `[]` | Write the requested nearest-neighbour analysis. Repeat this option for each entry. |
| `--top_n` | `10` | Maximum number of ranked items retained by this step. |
| `--k` | `auto` | Number of neighbours retained or compared in this stage. |
| `--include_ties_at_k` | `False` | Include equal-scoring candidates tied with the last retained neighbour. |
| `--no_rbo` | `False` | Skip rank-biased overlap when comparing neighbour lists. |
| `--log_level` | `INFO` | Minimum severity written to the log. DEBUG gives the most detail. |
