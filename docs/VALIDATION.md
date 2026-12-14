# Validation and reproducibility

The benchmark suite includes two synthetic suites, three measured public studies and two matched checks against published Cell Health analyses. See the [full benchmark runbook](../benchmarks/README.md) for downloads, all shell commands, the public encoder, editable figures and the combined HTML. The three designs use different units of evidence. The first suite begins with raw segmented objects and known identities. The second starts with simulated profile matrices and compares three representations. The third uses measured profiles from a public study. Numerical tables in `validation/` report this release's CPU runs. The full per-run directories can be regenerated outside the checkout.

The independent chemical studies test BBBC021 and Broad LINCS on unseen compounds. [Protocol and evidence](manual/public-studies.md) · [Dundee commands](manual/dundee.md)

## Ten raw-assay designs

Each seed generates four 24-well plates. The usual layout has four vehicle wells, five treatments, two doses (0.3 and 3 µM), two wells per treatment/dose and two imaged fields per well. Plate layouts are independently permuted. Correlated positive-valued features share plate, well, site and cell variation. Each design uses Cells and Nuclei, with eight area, perimeter, intensity, texture, granularity and radial-distribution measurements per compartment. These small plates emulate experimental structure. They do not reproduce a particular instrument's noise distribution or fluorescence images.

| Design key | What the experiment emulates | What to check |
|---|---|---|
| `dose_series` | A randomised compound screen repeated across plates at two doses | Compound identity is recoverable across plates and doses. |
| `donor_response` | Two donors on two plates each, with attenuated responses to two treatments in one donor | Plate-blocked retrieval includes donor heterogeneity. Set the block to `Metadata_Donor` for a different, donor-held-out question. |
| `sparse_cells` | Two high-dose treatments leave 1–3 objects per site and no usable texture contrast | The counts and missing measurement survive merging. A high retrieval score cannot establish the reliability of a three-cell estimate. |
| `acquisition_null` | Position-related acquisition drift and plate shifts without a treatment response | Recovery should be interpreted against the 20% candidate expectation across independent layouts. |
| `time_course` | Two time points (6 and 24 h) with a delayed signature | Pooling over time weakens compound recovery. The plate map retains exposure time. |
| `rare_phenotype` | A responding minority in treated wells (12% probability per cell) | Median summaries can obscure a reproducible subpopulation. Generator truth records the actual number of responding nuclei. |
| `plate_confounded` | Each treatment identity occurs on one plate only | All 80 non-vehicle queries per seed have status `unseen_label`. The rate is undefined. |
| `missing_sites` | Incomplete imaging leaves eight wells per plate with one field | The project reconstructs 160 sites and 96 physical wells without filling in unobserved fields. |
| `control_plate` | One all-vehicle calibration plate alongside three treatment plates | All 96 wells are present. The 60 treated wells contribute to retrieval. |
| `paired_exports` | Two exports restart image numbering, differ in feature level/scale and have unequal compartment coverage | Keys remain separate within source. The extra Cytoplasm block is excluded from the shared measurement space. |

Generate one reusable input or run the full suite from an activated CPATK installation. Use new output directories.

```bash
cpatk-generate-assay --design paired_exports --seed 42 --output-dir runs/paired_input
cpatk-run --config runs/paired_input/project.json --output-dir runs/paired_analysis
cpatk-validate-assays --output-dir runs/raw_all --seeds 42 101 202 303 404
```

The generator also writes `design.json`, a plate map and `truth/images.tsv` directly from the simulated objects. The validator compares each source/plate/well/image/site/treatment key, nuclear count and median nuclear area with independently reconstructed output. It checks the combined site keys, expected candidate membership and the absent compartment. Each of the 50 experiments has its own inspectable `index.html`. The suite-level `runs/raw_all/index.html` links to all of them. Results comprise 9,440 sites, 171,175 nuclei, 4,800 physical wells and 3,500 scored queries. Rates are descriptive over five fixed seeds.

## Thirteen profile-level scenarios

The native supervised contrastive encoder, robust-scaled input features and PCA use the same training and validation membership. Median imputation and scaling are fitted to training rows, as are PCA axes. Training-only all-missing columns contribute zero. Raw and PCA use cosine nearest neighbours in their respective spaces. Native neighbour searches use the encoder's saved representation. Simulated true compound identity defines success, including when training labels are corrupted. Validation loss selects the native checkpoint. This tests recovery of represented compounds in withheld profiles. It is a different task from predicting unseen compounds or mechanisms.

The comprehensive preset covers clean, medium and weak signal, two batch-confounding strengths, 10% and 25% label noise, high missingness, missing compartments, segmentation outliers, compound–plate confounding and two no-biology controls. Warning or pass labels summarise implementation-defined criteria. Inspect the measured size of each effect and its technical associations. Higher neighbour agreement on source, batch or plate can reflect design as well as image artefacts.

```bash
cpatk-synthetic-latent-benchmark --benchmark_mode comprehensive \
  --output_dir runs/latent_all --seed_values 42,101,202,303,404 \
  --n_compounds 48 --n_moa_classes 8 --n_batches 4 --n_datasets 2 \
  --replicates_per_compound_dataset 4 --n_features 240 --n_informative_features 80 \
  --latent_dim 16 --hidden_dims 512,256 --epochs 80 --batch_size 256 --steps_per_epoch 0 \
  --validation_fraction 0.15 --learning_rate 0.001 --temperature 0.10 --dropout 0.10 \
  --cross_domain_positive_fraction 1 --feature_dropout_fraction 0 --gaussian_noise_std 0 \
  --random_state 42 --n_neighbours 5 --threads 1
```

Open `runs/latent_all/index.html`. The decision table gives five-seed means. The metric and pass/fail tables retain each seed. Every scenario directory includes the generated input, truth labels, split membership, nearest neighbours and training-loss history. Source-level sample numbers in `benchmark_partition.tsv` match native split membership on `Dataset` and `Sample`. The input sample ID is also retained. Platform, BLAS and PyTorch changes can affect optimisation and nearest-neighbour ties.

## Public measured data

Way and colleagues measured Cell Painting profiles and complementary cell-health phenotypes after genetic perturbation. CPATK uses their published well-level Cell Painting profiles and guide labels. Reproduce the nine plates at the pinned revision below. Git 2.25 or later supports this sparse checkout. The download requires network access.

```bash
mkdir -p runs
git clone --filter=blob:none --sparse https://github.com/broadinstitute/cell-health.git runs/cell-health
git -C runs/cell-health sparse-checkout set 1.generate-profiles/data/profiles
git -C runs/cell-health checkout --detach 30ea5de393eb9cfc10b575582aa9f0f857b44c59
cpatk-cell-health-example --data-dir runs/cell-health/1.generate-profiles/data/profiles \
  --output-dir runs/public_cell_health
```

There are three plates of 384 wells per cell line (A549, ES2 and HCC44). Each comparison scores 984 of 1,152 wells per line and excludes 168 EMPTY wells. The scorer retains shared numeric compartment morphology and excludes location/centre and object-relationship fields. Cross-plate top-one guide retrieval is 6.20%, 22.46% and 22.36% respectively. Requiring a different well address gives 2.74%, 12.60% and 11.48%. Candidate-frequency expectations are 1.27% and 0.96%. Each row's denominator and status and the SHA-256 digest for each input are available. This is a guide-replicate test within a cell line. It does not evaluate prediction of the original study's cell-health endpoints.

[Study and DOI](https://doi.org/10.1091/mbc.E20-12-0784) · [Upstream data at the analysed revision](https://github.com/broadinstitute/cell-health/tree/30ea5de393eb9cfc10b575582aa9f0f857b44c59/1.generate-profiles/data/profiles)

## Rebuild the portable HTML summary

```bash
python scripts/build_validation_report.py --evidence-dir validation --output runs/validation.html
```

The report embeds its charts and all displayed evidence tables, including full compressed downloads behind the previews. For detailed files and stage figures from a new experiment, retain the original analysis directory.

## Software verification

The release includes a [function-by-function named test audit](../validation/function_coverage.tsv.gz), [software verification results](../validation/software_verification.tsv), the [CPU environment](../validation/runtime_versions.tsv), the [analysed feature list](../validation/public_features.tsv) and a [manifest of all model runs](../validation/synthetic_benchmark_manifest.tsv).

The full unit/regression suite runs with PyTorch (CPU is sufficient), PyArrow and Plotly. Use the README development commands or the Dundee unit-test job. The audit records test execution inside package functions. Statement coverage is a separate measure, and neither establishes that every possible branch or external dependency has been exercised.
