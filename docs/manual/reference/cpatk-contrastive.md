# cpatk-contrastive

Run the optional CPATK latent embedding workflow. Inputs should usually be preprocessed CPATK profile tables, one per dataset/reference/query.

Run `cpatk-contrastive --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--datasets_csv` | unset | CSV/TSV/CSV.GZ/TSV.GZ manifest with columns dataset and path. |
| `--dataset` | unset | Named dataset as name=path. Can be repeated. Repeat this option for each entry. |
| `--output_dir` | required | Destination directory for this command's outputs. Use a separate directory per run or stage. |
| `--experiment` | `cpatk_contrastive_learning` | Experiment name passed to the latent workflow or external adapter. |
| `--mode` | `integrate_all` | Train on all datasets or train on references and project all datasets. Values: `integrate_all`, `reference_only`. |
| `--reference_names` | unset | Comma-separated reference dataset names for --mode reference_only. |
| `--backend_module` | `cpatk_contrastive` | Latent backend module. cpatk_contrastive is the CPATK-native default. Use clipn only for the published external implementation. |
| `--model_class` | unset | Importable class to construct when using the external model adapter. |
| `--fit_method` | `fit` | Method name invoked to fit the optional external model. |
| `--predict_method` | `predict` | Method name invoked to project new profiles with an external model. |
| `--latent_dim` | `20` | Number of output coordinates in the learned representation. |
| `--lr` | `1e-05` | Learning rate for external latent backends such as published CLIPn. |
| `--native_learning_rate` | `0.001` | Learning rate for CPATK-native contrastive learning. |
| `--epochs` | `300` | Maximum latent-backend training epochs. |
| `--early_stopping`, `--clipn_early_stopping` | `False` | Train in chunks and stop when reported training loss has plateaued. This monitors training loss, not validation loss, because common CLIPn backends do not expose a validation callback. |
| `--patience`, `--clipn_patience` | `20` | Reported loss rows without improvement before stopping when --clipn_early_stopping is enabled. |
| `--min_delta`, `--clipn_min_delta` | `0.0001` | Minimum loss improvement required to reset CLIPn early-stopping patience. |
| `--epoch_chunk_size`, `--clipn_epoch_chunk_size` | `10` | Epochs per backend fit call when --clipn_early_stopping is enabled. |
| `--validation_fraction`, `--clipn_validation_fraction` | `0.15` | Validation fraction for native contrastive learning; retained as provenance for external CLIPn. |
| `--native_positive_column` | unset | Positive-pair column for --backend_module cpatk_contrastive. Defaults to --id_column, usually cpd_id. |
| `--native_hidden_dims` | `512,256` | Comma-separated hidden layer sizes for the CPATK-native contrastive encoder. |
| `--native_activation` | `gelu` | Activation function used between the native encoder's linear layers. Values: `gelu`, `relu`, `elu`, `leaky_relu`. |
| `--native_normalisation` | `layernorm` | Type of normalisation applied to the native encoder's hidden layers. Values: `none`, `layernorm`, `batchnorm`. |
| `--native_dropout` | `0.1` | Hidden-layer dropout probability during native encoder fitting. |
| `--native_batch_size` | `256` | Number of profiles sampled per native training minibatch. |
| `--native_positives_per_label` | `2` | Number of profiles sampled per repeated positive label in a minibatch. |
| `--native_temperature` | `0.1` | Temperature controlling concentration of the supervised contrastive similarity scores. |
| `--native_weight_decay` | `0.0001` | Weight decay used by the native optimiser. |
| `--native_eval_batches` | `4` | Number of sampled minibatches used to estimate the model monitoring loss. |
| `--native_steps_per_epoch` | `0` | Sampled training mini-batches per epoch for cpatk_contrastive. Use 0 for automatic sizing from training rows and batch size. |
| `--native_device` | `auto` | auto, cpu, cuda, or a specific torch device such as cuda:0. |
| `--threads` | `1` | Thread count for supported CPU/native-library operations. GPU training still uses the selected CUDA device. |
| `--native_encode_chunk_size` | `32768` | Number of rows projected at once after fitting. Reduce this to lower peak memory use. |
| `--native_domain_column` | `Dataset` | Metadata column used for cross-domain positive sampling and leakage diagnostics. |
| `--native_cross_domain_positive_fraction` | `1.0` | Fraction of eligible positive groups sampled across domains when possible. |
| `--native_feature_dropout_fraction` | `0.0` | Optional training-only random feature dropout. Default 0 disables augmentation. |
| `--native_gaussian_noise_std` | `0.0` | Optional training-only Gaussian jitter after preprocessing. Default 0 disables augmentation. |
| `--disable_native_domain_aware_validation` | `False` | Use an ordinary label-stratified validation split rather than preserving dataset/domain diversity within repeated labels. |
| `--native_ignore_positive_values` | `empty,blank,missing,none,na,nan` | Comma-separated positive labels to encode but exclude from supervised contrastive training and whole-compound holdout selection. The default protects mitotox-style empty wells from dominating training. |
| `--native_ignore_positive_values_file` | unset | Optional one-label-per-line file appended to --native_ignore_positive_values. |
| `--native_train_on_all_positive_values` | `False` | Disable the native ignore-positive-values filter and train on every repeated positive label. |
| `--run_compound_holdout_validation` | `False` | Run repeated CPATK-native contrastive validation where whole compounds/positive groups are excluded from training, then encoded and evaluated for held-out replicate cohesion. This is stricter than ordinary row-level validation and only applies to cpatk_contrastive. |
| `--compound_holdout_column` | unset | Positive/group column to hold out. Defaults to --native_positive_column or --id_column. |
| `--compound_holdout_fraction` | `0.2` | Fraction of eligible compound identities reserved for an internal held-compound evaluation. |
| `--compound_holdout_repeats` | `5` | Number of random complete-compound holdouts to evaluate. |
| `--compound_holdout_seed` | `42` | Random seed for selecting held-out compounds. |
| `--compound_holdout_min_profiles` | `4` | Minimum profiles required for a compound/group to be eligible for whole-group holdout. |
| `--compound_holdout_max_profiles_per_group` | `250` | Exclude very large groups from holdout selection so controls cannot dominate a repeat. Use 0 to disable. |
| `--compound_holdout_excluded_values` | `DMSO,empty,blank,missing,none,na,nan,control,negative_control,vehicle` | Values excluded from whole-group holdout selection. |
| `--imputation_method` | `median` | Rule for estimating a missing numerical measurement from available values. Values: `none`, `median`, `mean`, `knn`. |
| `--imputation_group_columns` | `Dataset,Plate_Metadata` | Comma-separated group columns for grouped median/mean imputation. |
| `--max_feature_missing_fraction` | `0.3` | Largest permitted fraction of profiles missing a given feature before that feature is discarded. |
| `--max_sample_missing_fraction` | `0.8` | Largest permitted fraction of missing features for a profile before it is excluded. |
| `--scaling_method` | `robust` | Rule for rescaling numerical features prior to downstream analysis. Values: `none`, `robust`, `standard`. |
| `--feature_columns` | unset | Explicit morphology columns to model. Provide a comma-separated list when selecting columns. |
| `--metadata_columns` | unset | Identifier and annotation columns to keep apart from numerical morphology features. |
| `--id_column` | `cpd_id` | Column identifying the profile or perturbation in outputs and joins. |
| `--label_column` | `cpd_type` | Field containing the reference label or annotation used in the analysis. |
| `--n_neighbours` | `15` | Number of nearest profiles retained or compared. |
| `--distance_metric` | `cosine` | Distance used when comparing two profile vectors. Values: `cosine`, `euclidean`. |
| `--disable_latent_l2_normalisation` | `False` | Do not row-wise L2-normalise latent vectors before diagnostics. |
| `--allow_pca_fallback` | `False` | If CLIPn is unavailable or fails, produce PCA fallback latent output for debugging only. This is clearly labelled and is not CLIPn. |
| `--save_model` | unset | Optional pickle path for fitted backend model. |
| `--split_single_dataset_by_column` | unset | If exactly one dataset is supplied, split it into two CLIPn datasets by this grouping column, usually cpd_id or Metadata_Compound. Compound groups are not split. |
| `--single_dataset_split_names` | `split_a,split_b` | Comma-separated names for --split_single_dataset_by_column output datasets. |
| `--single_dataset_split_seed` | `42` | Random seed for reproducible single-dataset splitting. |
| `--drop_rows_with_any_zero` | `False` | Strict legacy/debug option: drop any row containing at least one literal zero after imputation/scaling. This is usually too aggressive for Cell Painting; Latent backends can accept literal zeros, so the default is to keep them. |
| `--zero_policy`, `--clipn_zero_policy` | `keep` | How to handle literal zeros after imputation/scaling before latent learning. keep leaves real zeros untouched and records an audit; this is the default. drop_rows/error are mainly for legacy/debugging checks. Values: `drop_rows`, `keep`, `error`. |
| `--clipn_zero_epsilon` | `1e-08` | Deprecated compatibility argument retained for old scripts; CPATK does not epsilon-replace zeros. |
| `--keep_all_zero_rows` | `False` | Do not remove all-zero latent-input rows. Not recommended. |
| `--keep_all_zero_features` | `False` | Do not remove all-zero latent-input features. Not recommended. |
| `--log_level` | `INFO` | Minimum severity written to the log. DEBUG gives the most detail. |
