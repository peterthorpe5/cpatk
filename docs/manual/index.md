# CPATK user guide

CPATK follows a CellProfiler measurement from the segmented object to the image field and physical well. The default project asks whether a well’s treatment can be recovered from an independently acquired block. The other commands let you examine acquisition artefacts, explore morphology, compare representations and test mechanism prediction.

[Choose a comparison for your experimental design and explore the interactive map](experimental-design.md)

## Start with your input

| What you have | Where to begin | First result to open |
|---|---|---|
| No data yet | [Install CPATK and run the four-plate tutorial](quick-start.md) | `analysis/index.html` and its per-block retrieval table |
| An Image table, compartment exports and a plate map | [Configure a raw experiment](inputs.md) | Map and source audits, then site and well counts |
| One profile per well, compound or sample | [Work with an existing matrix](analyses.md) | Numerical QC and a classical or batch report |
| A question about the meaning of a statistic | [Interpret each analysis](interpretation.md) | The row for the appropriate unit, comparison and reference |
| A dataset to validate or a model to benchmark | [Validation designs](validation.md) and [public study protocols](public-studies.md) | Per-query matches, per-class support and corresponding baselines |
| A failing command or CI job | [Troubleshooting](troubleshooting.md) and [named software tests](software-tests.md) | Stage log, exit status and first failing test |

The [command reference](commands.md) lists the flags, defaults, permitted choices and effects for all installed commands. It distinguishes options that belong in a project JSON from those passed to standalone commands. Run the [Dundee workflow](dundee.md) to repeat the public compound experiments and bring the reports back to a Mac.
