# Interpret the analyses

## What result answers my question?

| Scientific question | First result to use | What a strong, weak or unsupported result means |
|---|---|---|
| Was each object assigned to the correct image and well? | Source merge audits, site and well counts, and `feature_presence.tsv` | Agreement with known counts and keys supports reconstruction. Duplicate keys or unexplained missing wells invalidate downstream identities. |
| Does a treatment reproduce on another plate? | `retrieval_by_block.tsv` and `retrieval_queries.tsv` | Recovery above the eligible-candidate expectation supports a repeatable phenotype for this design. Near-chance performance can reflect weak biology, poor measurement or inconsistent treatment response. An absent positive makes a query unscoreable. |
| Are replicate profiles similar across features? | `cpatk-stability` replicate correlations and group audit | High within-group correlation means the profile shapes agree. Related treatments, common plate shifts and a stable background can also correlate. Examine independent plates and compare with unrelated pairs. |
| Which perturbations differ from vehicle? | Matched-control average precision in the published Kalinin benchmark | A high rank for independent replicates relative to controls supports phenotypic activity under that rule. It may coexist with a wrong top-one guide among many active perturbations. |
| Does plate, acquisition order or address explain structure? | `cpatk-layout`, `cpatk-drift-qc`, `cpatk-batch` | An edge pattern, acquisition trend or predictable batch is a technical lead. Check vehicle wells and the randomisation map. A biological effect can coincide with a plate when the design is confounded. |
| Are neighbours and clusters reproducible? | Neighbour stability, cluster subsampling, consensus and the shuffled-feature silhouette null | Persistent neighbours or groups under resampling support structure. Agreement about a cluster across refits still requires independent labels for a biological interpretation. |
| Are mechanisms recoverable in new chemicals? | Compound-held-out top-one accuracy, compound-weighted difference and per-mechanism support | Compare all three representations on identical unseen compounds. A scaled-feature win is informative. A mechanism represented by only one compound cannot be recovered from a different compound of that class. |
| Which features drive an association? | `cpatk-explain` global permutation importance, optional SHAP and query–background contrasts | Consistent features across independent samples suggest follow-up measurements. Correlated descriptors can exchange rank. High importance or a small p-value cannot establish a molecular target. |

## Read a retrieval result correctly

A query is the held-out profile. The candidate pool is the set of references considered for it. A positive is a candidate with the required identity. For guide retrieval the identity is a guide. For unseen-compound prediction it is a mechanism shared by different chemicals.

If 4 of 20 eligible references match the query, the expected random top-one match is 4/20 = 20%. If the closest two references tie and only one matches, the query earns 0.5 credit. Report total credit divided by scored queries, then give the average random expectation from **those same queries**. For pooled rates use the sum of credits divided by the sum of scored queries across blocks. A simple average of block rates gives small and large blocks equal weight.

The raw project computes squared Euclidean distance after median/IQR scaling fitted on the other blocks. It requires at least half of candidate rows, and at least two rows, to have a finite value for a feature and requires positive IQR. Missing entries in retained features take the corresponding reference median. The new compound benchmark uses cosine distance for all three representations and holds out the full compound. Distance type, preprocessing and the permitted references are part of the reported result.

| Project query status | Interpretation and next check |
|---|---|
| `scored` | Eligible reference and positive exist. A zero credit is a genuine incorrect retrieval. |
| `excluded` | The label matches a declared control or exclusion. Check the control count against the map. |
| `missing_label_or_block` | Identity or blocking information is missing. Trace to the plate-map join. |
| `no_candidates` | No eligible reference remains under the selected block/address rule. Check the number of independent blocks. |
| `unseen_label` | Other-block candidates exist but none share this label. Report the unscoreable count. |
| `no_usable_features` | No feature meets training-pool coverage and positive-dispersion requirements. Inspect compartment overlap and numerical QC. |
| `no_query_measurements` | The query lacks observed measurements on all retained features. Check imaging and segmentation for that well. |

The compound study uses its own status names. `no_eligible_positive` is possible in the address sensitivity and `undefined_cosine` means a vector has no defined cosine direction. Its summary uses the same scoreable treatments for all methods in a given rule and seed. The query table preserves every attempted unit.

## Read the other tests

| Test or diagnostic | What the calculation changes or compares | How to interpret the output |
|---|---|---|
| Feature and sample QC | Coverage, unique values, scale, extremes and redundant morphology columns. | Check which biological groups lose rows or whole compartments. An entirely finite matrix can still be dominated by one feature or plate. |
| Per-compartment drift | Feature trends against the supplied image index. | Confirm that index follows acquisition time within each source. A monotonic change also follows biology if treatment order and imaging order coincide. |
| PCA scores and explained variance | Orthogonal axes ordered by the variance they explain. | Recolour by treatment, plate and well. A dominant PC suggests a common source of variation. Neither a large PC nor a visually separated group supplies an independent prediction test. |
| UMAP, t-SNE and PHATE | Lower-dimensional layouts that change with neighbourhood settings or seed. | Use the high-dimensional neighbours for numerical claims. Distances between remote islands depend on the projection. |
| Batch centroid distance | Distance between typical profiles from technical groups. | Compare within a balanced treatment design or matched controls. Different compound composition can move a centroid. |
| PC–metadata association | Fraction of variation on a PC associated with one categorical variable at a time (eta squared). | A large value locates a covariate associated with that axis. Related covariates can each score highly. |
| Cross-validated batch prediction | A classifier tries to recover batch from morphology in held-out rows. | Compare balanced accuracy with 1/number of represented batches under class-balanced guessing. Good batch prediction and poor biological recovery warrant inspecting acquisition. |
| Replicate pair correlation | Default Spearman correlation across features within the groups you define. | Audit excluded groups, pair counts and singletons. A large group creates many dependent pairs. |
| Neighbour stability | Subsample features and measure recovery of the original neighbourhood. | High values support robustness to feature selection. `cpatk-neighbours` compares entire alternative rankings and can emphasise top ranks with rank-biased overlap. |
| Cluster stability and consensus | Refit clusters on subsampled profiles, compare assignments and tally co-clustering. | Stable consensus blocks support repeatable grouping. Interpret the number of co-observations and the requested cluster count. |
| Cluster permutation | Compare observed silhouette with repeated independently shuffled feature columns. Empirical p = (1 + null scores at least as high)/(1 + number of permutations). | A small value supports multivariate structure relative to this null. Technical batches can also produce structure. It does not identify a true number of mechanisms. |
| Centroid/k-nearest-neighbour MoA | Compare queries to labelled reference centres or neighbours. | Report per-class support, competing scores and validation unit. An internally generated pseudo-anchor is an exploratory phenotype class. |
| Supervised classification | Predict known labels with cross-validation. Balanced accuracy averages recall over represented classes. | Inspect confusion and class size alongside accuracy. The default row-based `cpatk-ml` split answers a new-row question. Use a grouped benchmark for an unseen-drug claim. |
| Native encoder validation | Optimise supervised contrastive loss so samples sharing a positive label are closer. Examine held-out queries against training candidates. | Loss is a fitting diagnostic. Lead with external retrieval on the same candidates as baselines. Check labels in each partition, cross-domain positives and chance. |
| Feature tests and attribution | Mann–Whitney compares ranks, KS compares distributions, and SHAP allocates a model prediction among input features. | Inspect effect sizes, direction, the number of independent wells and the multiplicity of features tested. Correlation and technical structure can drive any of these. |

## The two published checks on Cell Health

The Way reproduction asks whether replicate correlations are unusually high. It calculates the median Pearson correlation within a target group and compares it with the cell-line-specific 95th percentile of negative-group medians from the authors’ notebook. One positive definition uses wells sharing a guide. Another requires different guides targeting the same annotation. They have 59 and 53 assessable target groups per line, respectively. Read the fraction of groups exceeding the threshold with its denominator. Six published fractions were reproduced to their displayed precision. [Way et al., Cell Health](https://doi.org/10.1091/mbc.E20-12-0784)

The Kalinin reproduction ranks guide replicates against eligible negative controls. Average precision rewards a ranking that places positives early. The analysis combines plate-pair evidence and counts guide groups passing the published significance rule under specified plate/address and normalisation choices. The denominator is 100 guide groups per cell line. Eighteen published percentages were reproduced. A guide can rank well against controls even when a different active guide is its single closest neighbour among all treatments. [Kalinin et al., Figure 3A](https://doi.org/10.1038/s41467-025-60306-2)

## What to report in a paper

State the independent unit, eligible population, treatment identity, candidates, excluded labels, fold construction and where each transformation was fitted. Give correct credit, scored and attempted denominators, and chance. For compounds give both per-dose and equal-compound summaries. For a repeated plate map, show the address-restricted comparison. For learned representations, report the prespecified primary seed and sensitivity across seeds. Name the cell line, dose or dose index, exposure time and any restrictions on annotations. Keep the per-query table so readers can recalculate a different weighting.
