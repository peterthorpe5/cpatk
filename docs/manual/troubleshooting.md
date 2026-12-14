# Troubleshooting and reproducible reporting

| Observation | First check | Action |
|---|---|---|
| Command absent after installation | Compare `command -v python`, `command -v cpatk-run` and `python -m pip show cpatk`. | Activate the intended conda environment and reinstall from the correct checkout with `python -m pip install -e .`. |
| Unknown flag | Read that command’s reference or its live `--help`. | Match spelling exactly. The project uses `--output-dir`; many standalone tools use `--output_dir`. |
| Output directory already exists | Check for a previous run, an incomplete stage or a lock. | Choose a fresh path or use the benchmark runner’s documented recovery. Keep evidence from the original run. |
| Row count changed after attaching metadata | Inspect the assay plate and well keys, transfer-source keys and duplicate metadata. | Resolve conflicting records or prepare a one-to-one map. A well address such as A01 is usually present on many plates. |
| Most wells became ineligible | Inspect the label, block, controls and raw query statuses. | Tabulate labels by block. Add genuinely independent data when a class occurs in only one block. |
| Missing source or missing compartment | Inspect `feature_presence.tsv` and the per-source profiles. | Fix an input path or use a justified shared feature set. Record the overlap and losses. |
| Strong plot with weak retrieval | Compare the colourings by plate and condition, independent query counts and candidate rule. | Lead with the held-out endpoint, then use the plot to investigate the discrepancy. |
| No encoder or unavailable CUDA | Check `cpatk-runtime-info --check-device` on the allocated node. | Use the verified CPU environment or request an appropriate GPU. The compound runner fails if explicit CUDA is unavailable. |
| Input checksum mismatch | Check file path, size and the pinned URL. | Rerun the fetch stage online. A verified download replaces the bad cache file atomically. An offline stage stops on a mismatch. |
| CI failure or missing optional suite | Read the first failing pytest test or build command, its versions and the optional dependency involved. | Run the same suite and interpreter using the [Dundee and workstation commands](dundee.md). The [named catalogue](software-tests.md) identifies the intended contract. |
| `squeue` is empty | Inspect `sacct`, the exit code, Slurm logs and the completion receipt. | Collect only after both jobs succeeded. A job leaving the active queue does not give its final state. |

## Sharing a result

For a raw project retain the HTML, its relative assets and tables, `run_config.json`, runtime information and map/source audits. For a compound benchmark share the whole collector archive. It includes the input identity, population exclusions, methods, denominators and exact query-level scores required for an independent check. Avoid attaching a plot alone when the scientific claim depends on which queries could be scored.
