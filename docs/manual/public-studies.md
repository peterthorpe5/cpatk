# The three public studies

## What can each study establish?

| Study | Biological question and independent unit | Primary readout |
|---|---|---|
| Cell Health | Does a **known guide** reproduce in a well on a previously unseen plate of the same cell line? | Correct guide retrieval among wells on other plates, with the same well address removed. Also inspect the permissive address rule. |
| BBBC021 | Does morphology in MCF-7 cells recover the annotated mechanism of a **different drug**? | Top-one same-mechanism recovery for the 103 annotated compound–concentration treatments of 38 compounds in 12 classes. |
| Broad LINCS CPG0004 | Does the same unseen-drug procedure transfer to independently acquired Cell Painting profiles? | Top-one same-mechanism recovery for the eligible single-mechanism compounds on all 15 Batch 2 U2OS 24-hour plates. |

The Way and Kalinin reproductions use the same Cell Health experiment. They check two published endpoints and contribute one public biological dataset. The LINCS work uses different chemical-perturbation plates. BBBC021 uses a three-channel DNA, actin and tubulin assay. Each dataset has its own score and expected chance.

## Reproduce the chemical studies

Run from the checkout using the CPATK environment with PyTorch. Cache the original data once, then fit on offline compute nodes if needed.

```bash
CACHE="$PWD/runs/compound-inputs"
OUT="$PWD/runs/compound-benchmarks"
python benchmarks/fetch_data.py --scope compounds --data-dir "$CACHE"
bash benchmarks/run.sh --stage bbbc021 --data-dir "$CACHE" --output-dir "$OUT" --device cpu --threads 2 --offline
bash benchmarks/run.sh --stage lincs --data-dir "$CACHE" --output-dir "$OUT" --device cpu --threads 2 --offline
CPATK_BENCH_OUT="$OUT" bash benchmarks/collect_compounds.sh
```

For a custom training-seed sensitivity use `python -m benchmarks.compounds.run --help`. That lower-level command writes one fresh study directory. The stage runner additionally verifies expected outputs, locks the stage and writes a completion receipt and environment inventory for collection. Use the stage runner for the published protocol.

## Input selection

**BBBC021.** The Cell Painting Gallery supplies the deposited Ljosa well profiles. Join the Image annotation to each physical plate/well and join the gold-standard MoA by **both compound and concentration**. The published annotation file includes a DMSO row. The 632 profile rows comprise 330 vehicle wells and 302 annotated treated wells across 55 plates. They represent all 103 non-vehicle annotated treatments. These are MCF-7 profiles from a three-channel assay. Ljosa et al. reported 83% treatment accuracy for their mean-feature pipeline and 94% for single-cell factor analysis followed by averaging, under a different-compound nearest-neighbour rule. Our feature preparation and fitting differ. The published percentage provides context, while the controlled comparison here uses identical inputs across the three methods. [BBBC021](https://bbbc.broadinstitute.org/BBBC021) · [Ljosa et al.](https://doi.org/10.1177/1087057113503553)

**LINCS.** The barcode map identifies 15 U2OS plates from the 24-hour stratum of the second acquisition batch. All 15 original augmented, unnormalised well profiles enter the audit. Use the deposited `Metadata_InChIKey14` connectivity block to keep chemical identities together, `Metadata_moa` as the reference label, and `Metadata_dose_recode` as a **dose index**. This key groups stereoisomers sharing connectivity. Index values are not molar concentrations. Missing identity or dose, conflicting parent labels, multi-mechanism annotations, unannotated records and classes with only one independent compound are excluded from retrieval. Controls remain in the plate audit. Of 5,759 input wells, 405 qualify as treated reference/query wells and 330 are vehicle controls. The selection yields 75 dose profiles, 25 parent compounds and 11 mechanisms. The dominant exclusion is missing identity or dose (4,334 wells). Results describe this annotated subset. Way et al. provide the LINCS study and processing context. The calculation here is a new CPATK endpoint on the specified stratum. [LINCS data and processing](https://github.com/broadinstitute/lincs-cell-painting) · [Way et al.](https://doi.org/10.1016/j.cels.2022.10.001)

## Outer folds, representations and scoring

1. Select compartment measurements and exclude image locations, object identifiers, parent/child links and similar technical fields. Subtract the per-feature median of the available DMSO wells on that plate. At least two vehicle wells are required. This step uses controls available in the test assay and does not use treated query measurements to fit a transformation.
2. Average vehicle-centred replicate well profiles within each compound–dose treatment. Every query compound is held out in turn. Its **entire set of doses** is absent from the fitted transformations, encoder fit and neighbour candidate pool. No compound appears on both sides in any fold.
3. Using the training treatments alone, retain finite coverage of at least half the training rows (minimum two) and positive IQR. Subtract the training median, divide by the training IQR and replace missing entries with the training-feature median on that scale. All three methods start from these same features.
4. Compare the full scaled matrix, training-fitted PCA and CPATK's native supervised contrastive encoder. PCA and the encoder use up to 16 dimensions, capped by training size and feature count. The encoder has hidden widths 128 and 64, a minibatch of 64, four optimisation steps per epoch and 40 epochs. The checkpoint with the lowest training monitor loss is restored. MoA defines positives and different training compounds are preferred where possible. There is no inner holdout for model selection. The query compound is never supplied to the fit.
5. For each held-out treatment find the nearest training treatment by cosine distance. Uniformly split credit among ties within absolute distance tolerance 1e−10. The primary pool permits every training treatment. The sensitivity pool also discards a treatment if any of its constituent wells share an address with any query well. An independently held-out plate, chemical scaffold or new MoA is a different design.
6. After seeing extreme LINCS values we also ran a post hoc numerical sensitivity at the primary seed. Each reference-scaled coordinate was clipped to ±10 training IQRs before fitting and scoring **all three** representations. The primary results remain the uncapped estimates.
7. The primary seed is 42. Seeds 101 and 202 repeat the encoder on the same folds. The two deterministic baselines are repeated in the tables for matched comparisons. Report the best-performing method by the prespecified endpoint, with seed spread and per-mechanism coverage.

## Read the numerical evidence

| File in each study directory | Contents and interpretation |
|---|---|
| `index.html` | Standalone primary results, seed and address sensitivity, paired comparisons and embedded downloads. |
| `inputs.tsv`, `settings.json`, `packages.txt` | Sources and SHA-256 digests, settings, device, code identity and installed versions. Same data and same seed can still give different results across numerical backends. |
| `well_inclusion.tsv.gz`, `plate_controls.tsv` | Row-level eligibility reason and vehicle count by plate. Use these to see which population the results cover. |
| `treatments.tsv`, `folds.tsv` | Compound, dose, class, contributing wells, outer-fold identity, fold sizes and retained dimensions. In leave-one-compound-out all other compounds are the training set. |
| `feature_fits.tsv.gz`, `encoder_fits.tsv` | Training-only feature coverage, median, IQR and retention, plus optimisation summaries for each seed and fold. |
| `queries.tsv.gz` | Query identities, pool size, number of positive candidates, chance, distance, tie size and fractional correct credit. A named first tied reference is illustrative; credit includes all ties. |
| `metrics.tsv`, `by_mechanism.tsv` | Per-dose, equal-compound and compound-then-class-weighted performance. Small classes can dominate a class-balanced change. |
| `paired_differences.tsv` | Mean encoder-minus-baseline difference in equal-compound accuracy, improved/tied/worsened counts, and percentile interval from 2,000 resamples of compounds within mechanism. Intervals condition on the fitted predictions and represented classes. |
| `sensitivity_metrics.tsv`, `sensitivity_queries.tsv.gz`, `sensitivity_folds.tsv`, `sensitivity_paired.tsv` | Repeat of the primary-seed comparison with common clipping. Fold outputs record maxima before and after the transform. |

## What happened on CPU?

| Study and transformation | Scaled features | PCA | Encoder | Eligible treatments |
|---|---:|---:|---:|---:|
| BBBC021, primary | 85 | 83 | 90 | 103 |
| BBBC021, capped | 85 | 84 | 88 | 103 |
| LINCS, primary | 17 | 15 | 21 | 75 |
| LINCS, capped | 20 | 20 | 27 | 75 |

At seed 42 the equal-compound encoder advantage over scaled features was 6.02 percentage points on BBBC021 (95% conditional interval −3.33 to +14.66) and 5.33 points on LINCS (+1.33 to +9.33). Across the two additional seeds the encoder recovered 89 and 86 BBBC021 treatments and 20 and 22 LINCS treatments. The cap changed absolute LINCS performance from 28% to 36% for the encoder. The uncapped 16-component PCA captured at least 99.84% of the training variance in each LINCS fold, and some brightfield granularity measurements were extreme after scaling. A low IQR can amplify modest raw differences. Inspect fold diagnostics before applying the primary settings to another assay.

The [interpretation guide](interpretation.md) explains the distinctions between retrieval, phenotypic activity, class-balanced accuracy and an experimental mechanism claim. The [Dundee runbook](dundee.md) covers submission, monitoring and returning all evidence to the Mac.
