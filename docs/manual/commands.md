# Command and option reference

All 27 installed commands are grouped below. Each page gives the exact option spelling, choices, default and effect. Use the project JSON with cpatk-run. Interactive and external-model features require their optional dependencies.

## Project and reproducibility

| Command | Intended use |
|---|---|
| [cpatk-run](reference/cpatk-run.md) | Build a complete raw project, evaluate independent wells and write HTML. |
| [cpatk-runtime-info](reference/cpatk-runtime-info.md) | Record the interpreter, optional backends and actual device. |

## Input and preparation

| Command | Intended use |
|---|---|
| [cpatk-inspect](reference/cpatk-inspect.md) | Inventory raw tables and their roles. |
| [cpatk-metadata](reference/cpatk-metadata.md) | Validate the plate map and audit annotation joins. |
| [cpatk-build-profiles](reference/cpatk-build-profiles.md) | Aggregate compartment measurements onto the image backbone. |
| [cpatk-combine-profiles](reference/cpatk-combine-profiles.md) | Reconcile keys and feature presence across separately built matrices. |
| [cpatk-aggregate](reference/cpatk-aggregate.md) | Choose a biological unit and track metadata consistency. |
| [cpatk-preprocess](reference/cpatk-preprocess.md) | Filter, impute, normalise, scale and report numeric diagnostics. |
| [cpatk-strategy-summary](reference/cpatk-strategy-summary.md) | Compare preprocessing strategies under common diagnostics. |

## Quality and exploratory structure

| Command | Intended use |
|---|---|
| [cpatk-layout](reference/cpatk-layout.md) | Locate address and plate-layout patterns. |
| [cpatk-drift-qc](reference/cpatk-drift-qc.md) | Check compartment measurements against acquisition index. |
| [cpatk-batch](reference/cpatk-batch.md) | Quantify batch separation and predictability. |
| [cpatk-classical](reference/cpatk-classical.md) | Compute PCA, distances, clusters and nearest profiles. |
| [cpatk-visualise](reference/cpatk-visualise.md) | Display matrices, annotations and low-dimensional projections. |
| [cpatk-stability](reference/cpatk-stability.md) | Measure replicate agreement and resampling or permutation stability. |
| [cpatk-neighbours](reference/cpatk-neighbours.md) | Compare ranked neighbours and their overlap. |

## Mechanisms and learned representations

| Command | Intended use |
|---|---|
| [cpatk-moa](reference/cpatk-moa.md) | Assign mechanisms from curated or pseudo-reference profiles. |
| [cpatk-ml](reference/cpatk-ml.md) | Cross-validate supervised classifiers with known classes. |
| [cpatk-explain](reference/cpatk-explain.md) | Contrast features locally or explain supervised predictions. |
| [cpatk-contrastive](reference/cpatk-contrastive.md) | Fit the native supervised contrastive encoder. |
| [cpatk-latent](reference/cpatk-latent.md) | Select a latent representation backend and inspect its diagnostics. |
| [cpatk-clipn](reference/cpatk-clipn.md) | Use a compatible external CLIPn backend. |

## Validation and reporting

| Command | Intended use |
|---|---|
| [cpatk-generate-assay](reference/cpatk-generate-assay.md) | Generate a single raw simulated assay and its truth. |
| [cpatk-validate-assays](reference/cpatk-validate-assays.md) | Reconcile generated identities and numerical results over designs and seeds. |
| [cpatk-synthetic-latent-benchmark](reference/cpatk-synthetic-latent-benchmark.md) | Compare scaled, PCA and learned representations under simulated stresses. |
| [cpatk-cell-health-example](reference/cpatk-cell-health-example.md) | Run the measured scaled-feature guide retrieval benchmark. |
| [cpatk-report](reference/cpatk-report.md) | Build an HTML index from named tables, figures and narratives. |
