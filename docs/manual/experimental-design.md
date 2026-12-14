# Choose an analysis for your experiment

Start by writing one sentence about what the next sample will be. A new plate of familiar guides, a new patient and an unseen compound call for different comparisons. Decide which identity may repeat in the reference set, which one must stay out, and what counts as a match. Record that decision before looking at an embedding.

![Two fields with medians 4 and 8 become one well with value 6. The diagram follows that well through feature alignment, evaluation and reporting.](images/Scheme_1_workflow.png)

## Identify your starting table

| Input and aim | Start here | Check before you proceed |
|---|---|---|
| Microscopy images only | Segment and extract features in an image-analysis application such as CellProfiler. Keep its pipeline, image IDs and plate map. | CPATK starts from measurements. Compare segmentation overlays across control, treated, sparse and crowded fields. |
| Image and object tables | Configure the [raw project](inputs.md). Keep the acquisition identifier if image numbers restart. | Join to the **destination** plate and well. Reconcile expected and observed fields, counts and treatment labels. An extra field contributes to a better estimate of its well. |
| A field per row | Review acquisition order and missing sites. Aggregate fields by plate and well using [cpatk-aggregate](reference/cpatk-aggregate.md). | Pooling all objects gives a crowded field more weight than taking the median of site medians. Record the rule and inspect sensitivity to field loss. |
| A well per row | Use the [matrix route](analyses.md). Keep plate, address, intervention, dose, exposure, donor and source as metadata. | Exclude even numeric identifiers from the features. Confirm how the input was normalised. A whole-screen transformation may leak information into a later split. |
| One consensus per compound or gene | Explore neighbours or compare with annotated references. Recover well-level data for replicate QC. | Once replicate identities have been collapsed you cannot estimate agreement between them. |
| Several sources with different panels | Inspect compartment coverage by source. Compare shared, consistently defined measurements. | A measurement never collected in one source has a different meaning from an occasional missing value. If overlap is poor, analyse sources separately. |

## Choose the comparison

![A held-out guide must find the same guide on another plate at a different address. A held-out drug must find a different drug with the same annotated mechanism.](images/Scheme_2_holdouts.png)

| Intended use | First analysis | Stronger test or reason to stop |
|---|---|---|
| Repeat a treatment on another plate | Scaled-feature retrieval with the plate held out. Compare observed credit with the eligible-candidate expectation for the same queries. | Also exclude repeated addresses. Show each line and plate. If no other plate carries the label, report how many queries are unscoreable. |
| Measure activity against negative controls | Check control counts and plate distributions. Compare replicate similarities or rank true replicates against matched controls. | Keep the control definition and candidate ratio fixed. Average precision and a top-one choice among all treatments answer different questions. |
| Transfer to an unseen donor, day or laboratory | Keep every observation from the held-out unit together. Summarise effects across independent units. | Technical wells do not increase the number of donors. If treatments and donors coincide exactly, the design cannot distinguish them. Seek a balanced repeat. |
| Assign an unfamiliar drug to a known mechanism | Hold out all doses and replicates of a compound. Use annotations from other compounds and compare scaled features, PCA and a supervised fit on identical folds. | Report single-compound classes separately. For a new chemical series, group by scaffold. For an unknown mechanism allow abstention and validate independently. These require a separate evaluation. |
| Characterise dose or time | Plot per-well responses against matched vehicle by concentration, time and line. Examine counts and morphology together. | A compound match may bridge doses. To test dose specificity, require the dose to match. To extrapolate to later times, fit on earlier observations only. |
| Detect rare cells or toxicity | Inspect cell counts, single-cell distributions and image quality before aggregation. Define a responder rule using independent controls and report its fraction per well. | A shift in a small subpopulation can disappear in a median. Account for loss of cells and assess replication across wells or donors. |
| Explore an unlabelled panel | Begin with PCA, neighbours and [cluster stability](reference/cpatk-stability.md). Recolour by acquisition and biology. | Check recurring neighbours across blocks. Treat inferred labels as hypotheses until tested against independent annotations. |

Ordinary row-stratified cross-validation in `cpatk-ml` does not implement these grouped holdouts. The raw project uses its configured block for scaled-feature retrieval. The [public benchmark scripts](public-studies.md) implement the specific plate and compound fits. Adapt the grouping explicitly for another design.

## Decide whether to use the encoder

1. **Keep a baseline.** Fit feature filtering, imputation and scaling inside each reference fold. Freeze the candidate rule, distance and query list for every representation under comparison.
2. **Try PCA for compression.** Fit it on the same references. Inspect its loadings and correlations with plate or count. A large variance fraction can come from a technical effect.
3. **Try the supervised encoder when training labels recur independently.** Use a distinct stopping split inside the training data. Repeat seeds. If tuning is needed, reserve outer blocks for the final comparison. The pooled map cannot estimate transfer.
4. **Look for a benefit that matters to the experiment.** Compare paired credit on the same queries. Report gains and losses by biological unit, including negative results. Select a simpler representation when extra training gives an uncertain or highly localised advantage.

On the Dundee Cell Health run, excluding the same address gave the encoder 21 extra correct matches over 2,952 wells. ES2 contributed 19 of the 21. The guide-resampling interval for the overall difference spanned zero. Permitting the same addresses favoured scaled features. A sensible first result is therefore the scaled baseline under both rules.

![At three seeds, most compounds tied. The BBBC021 difference changed sign while the LINCS point estimates stayed positive.](images/Figure_5_compounds.png)

In each bar the unit is a **compound**. First average the credit over its doses, then subtract the baseline. The figure gives each compound equal weight. A treatment-weighted score gives more weight to compounds with more doses. The intervals resample compounds within mechanism while holding the predictions fixed. Different seeds reuse the same chemicals. In LINCS the encoder improved on the baseline at all three seeds, yet recovered only 21 of 75 treatments at seed 42. Report the absolute performance alongside the change.

## Explore a report offline

1. Open the raw project's `analysis/index.html` or the native [latent report](reference/cpatk-latent.md) named `contrastive_learning_report.html` in a browser. The former shows processed well measurements. The latter uses numbered latent coordinates. Check the actual backend and any fallback warning.
2. In **Colour by**, choose a technical variable first. In **Show**, select a plate or line. Search a well ID or guide. Select a group bar to isolate it and select it again to restore the view. Hover for details, click or tap a point, or focus the plot and use the arrow keys. **Reset** restores the full view.
3. Compare the pattern with cluster and biological labels. In the joint Cell Health map, select `cell_line`, choose `A549`, then search for `EMPTY`. You should see 168 of 3,456 wells. Clear the search before comparing lines. The map includes unlabelled controls. The held-out guide endpoint uses 2,952 eligible wells.
4. **Download TSV** saves the visible input row numbers, projected coordinates, cluster IDs and available annotations. It does not export the complete feature matrix. Keep the numerical tables for analysis. Filtering holds the axes and clustering fixed and never changes the reported retrieval denominator.

The explorer runs locally without a plotting service. It drops non-finite rows for display, then samples at most 5,000 complete profiles uniformly without replacement (seed 42). The caption reports sampling and exclusions. Smaller groups can be absent from a sample. The map needs at least three usable rows, two distinct profiles and two dimensions. Missing metadata limits the available filters.

K-means runs on the displayed profiles **before** projection, using ten initialisations and seed 42. The default number of groups is the smallest of eight, the number of distinct profiles and the integer square root of the displayed count with a floor of two. The two principal components show only the stated fraction of variation. The joint Cell Health fit uses 16 coordinates and the plot retains 46.9% of their variation. The separate consensus stability analysis uses a different input. Never concatenate coordinates from separately fitted folds or compare cluster numbers between runs.

## Before sharing a result

- Reconcile `run_status.tsv`, `source_counts.tsv` and `feature_presence.tsv` with the plate map. A failed join needs resolving before interpretation.
- Read `retrieval_queries.tsv` alongside `retrieval_by_block.tsv`. A scored miss has zero credit. A missing positive has status `unseen_label`. Preserve both counts and check the [status guide](interpretation.md).
- Save the command, configuration, input checksums, software revision, seeds, comparison rule and all output folders. Check local report links after copying.
- The HTML includes display metadata even for points hidden by a filter. Remove sensitive identifiers upstream before distributing the file. Use a web browser with JavaScript enabled for interactions. Static tables and linked files remain available separately.
