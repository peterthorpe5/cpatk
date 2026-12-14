# Synthetic validation and software checks

The two synthetic suites start at different stages. The raw suite can catch a broken join even when the final classifier score looks plausible. The profile suite compares representations against known simulated signal and technical confounding. Both are distinct from measured public performance.

## Ten raw assay designs

Generate one design with `cpatk-generate-assay --design rare_phenotype --seed 42 --output-dir runs/rare-input`. Run all ten using `bash benchmarks/run.sh --stage raw --output-dir runs/validation`. The latter uses seeds 42, 101, 202, 303 and 404. Inspect `raw/assay_runs.tsv` before summarising `raw/assay_designs.tsv`.

| Design | Dataset it emulates | What the test checks and how to interpret it |
|---|---|---|
| `dose_series` | Compounds at two doses on independently laid-out plates | Baseline reconstruction and cross-plate compound recovery. The positive class pools doses. |
| `donor_response` | Four plates from two donors with attenuated responses for selected drugs | Recovery can vary with donor. Blocking by plate answers a new-plate question. Block by donor to test transfer across donors. |
| `sparse_cells` | A treatment leaves very few segmented cells and missing texture | Check object counts and missingness. Strong retrieval from three cells gives little precision about the population. |
| `acquisition_null` | Technical drift and plate shifts with no biological perturbation response | Recovery should be read against the 20% candidate-frequency baseline. Large, reproducible excess warrants a leakage or layout audit. |
| `time_course` | Early and late exposures with a delayed phenotype | Pooling over time can dilute a real response. Inspect the same compound at each exposure. |
| `rare_phenotype` | A minority of cells responds within a treated well | Weak well-median retrieval is compatible with a real minority response. Inspect generator truth and cell-level distributions. |
| `plate_confounded` | Each treatment identity occurs on a single plate | A correct pipeline records unscoreable queries. Reporting zero accuracy would imply a comparison that never occurred. |
| `missing_sites` | Incomplete field acquisition within intact wells | Check site count and the distribution of fields per well. Preserve wells with partial imaging. |
| `control_plate` | One complete vehicle plate beside three treatment plates | The plate is retained for QC. Its vehicle wells do not enter the treatment numerator. |
| `paired_exports` | Numbering restarts and compartment availability differs across two exports | Check composite IDs, morphology shared across sources and reconciliation with the known site truth. |

## Thirteen latent scenarios

`bash benchmarks/run.sh --stage latent --output-dir runs/validation --device cpu --threads 2` generates the comprehensive 13-scenario suite across five seeds. GPU execution uses `--device cuda`. The principal statistic queries held-out rows against training profiles under the same split for scaled features, PCA and the encoder. Identity can recur across that split. This is different from holding out a whole compound and predicting its MoA.

| Scenario | What challenges the model | Readout |
|---|---|---|
| `clean_biology` | Well-defined compound structure | Recovery should exceed chance in held-out rows. Compare the encoder and both baselines. |
| `medium_biology` | A smaller shared biological effect | Check whether a gain persists across seeds. |
| `weak_biology` | Low signal relative to nuisance variation | Look for an all-row versus held-out gap and seed instability even with a reasonable mean. |
| `batch_confounded_biology` | Batch and biological labels correlate | Examine same-batch neighbourhoods and biological recovery together. |
| `strong_batch_confounding` | Greater batch-associated structure | A good label score may partly reflect acquisition membership. |
| `compound_plate_confounding` | Plate and compound identities are linked | Examine plate predictability and which cross-domain positives actually exist. |
| `label_noise_10pct` | Mislabelled training examples | Compare the held-out effect and variation with the clean case. |
| `label_noise_25pct` | Heavier mislabelling | Quantify the reduction in recovery and compare models on the same split. |
| `high_missingness` | Many individual measurements are missing | Check feature coverage, imputation and loss of biological neighbours. |
| `missing_compartment` | One source lacks a whole feature block | Read source agreement together with recovery. Missing features may identify the dataset. |
| `segmentation_outliers` | Extreme values emulate poor segmentation | Inspect scaling, numerical extremes and stability across seeds. |
| `no_biology_negative_control` | No true biological structure | Held-out recovery should stay near chance even if all-row neighbours look convincing. |
| `no_biology_high_batch_negative_control` | No biology and a strong batch effect | High same-batch agreement can coexist with apparent label recovery. |

The `synthetic_pass_fail_summary.tsv` contains seed-level checks. The `synthetic_validation_decision_summary.tsv` gives the threshold, warning, mean, spread, baselines and technical associations. A pass refers to the programmed expectation for that scenario. A warning identifies a measured limitation worth investigating. These thresholds are specific to these generators.

## Unit tests and CI

Run the package tests from the repository root with `python -m pytest -q tests`. The [named test catalogue](software-tests.md) lists individual tests and their assertions. To reproduce the benchmark suites, run the separate pytest commands in [Dundee and workstation commands](dundee.md). A pytest failure identifies a software contract. A real experiment with a lower encoder score than PCA can still be a successful run. Archive the run status, fold memberships, software environment and measurements in both cases.
