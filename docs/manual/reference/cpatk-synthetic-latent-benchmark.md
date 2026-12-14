# cpatk-synthetic-latent-benchmark

Generate controlled synthetic Cell Painting-like profiles and benchmark CPATK-native contrastive latent learning against PCA/raw features.

Run `cpatk-synthetic-latent-benchmark --help` to see the invocation syntax in your own environment.
The table uses the parser defaults before any input-dependent decisions.

| Option | Value or default | Effect |
|---|---|---|
| `-h`, `--help` | switch | Show the command help and exit. |
| `--output_dir` | required | Output directory for benchmark tables. |
| `--benchmark_mode` | `standard` | Benchmark size. quick uses the four core scenarios and one seed; standard uses the core scenarios and comprehensive uses the expanded stress grid and repeated seeds. Values: `quick`, `standard`, `comprehensive`. |
| `--scenarios` | `` | Optional comma-separated scenarios to run. If empty, scenarios are chosen from --benchmark_mode. Known values: batch_confounded_biology,clean_biology,compound_plate_confounding,high_missingness,label_noise_10pct,label_noise_25pct,medium_biology,missing_compartment,no_biology_high_batch_negative_control,no_biology_negative_control,segmentation_outliers,strong_batch_confounding,weak_biology |
| `--seed_values` | `` | Optional comma-separated random seeds. If empty, quick/standard use --random_state only; comprehensive uses 42,101,202,303,404. |
| `--n_compounds` | `36` | Number of compound identities in the simulated assay. |
| `--n_moa_classes` | `6` | Number of mechanism classes used in the simulation. |
| `--n_batches` | `4` | Number of technical batches in the generated profile simulation. |
| `--n_datasets` | `2` | Number of distinct simulated profile sources. |
| `--replicates_per_compound_dataset` | `3` | Number of simulated profiles per compound within each source. |
| `--n_features` | `160` | Total number of generated numerical features. |
| `--n_informative_features` | `60` | Number of generated features carrying simulated biological information. |
| `--latent_dim` | `12` | Number of output coordinates in the learned representation. |
| `--epochs` | `60` | Maximum number of training passes for the native encoder. |
| `--batch_size` | `128` | Number of sampled profiles in a model training minibatch. |
| `--steps_per_epoch` | `4` | Sampled contrastive mini-batches per epoch. Use 0 for automatic sizing. |
| `--validation_fraction` | `0.15` | Fraction of eligible training data reserved for internal validation and monitoring. |
| `--learning_rate` | `0.001` | Step size for the model optimiser. |
| `--temperature` | `0.1` | Temperature in the supervised contrastive loss. Smaller values concentrate weight on closer pairs. |
| `--hidden_dims` | `256,128` | Comma-separated widths of successive hidden layers in the native encoder. |
| `--dropout` | `0.1` | Fraction of hidden units dropped during training. |
| `--cross_domain_positive_fraction` | `1.0` | Fraction of positive-pair sampling attempts that prefer different domains within a label. |
| `--feature_dropout_fraction` | `0.0` | Fraction of input features masked during training augmentation. |
| `--gaussian_noise_std` | `0.0` | Standard deviation of Gaussian noise added to training features. Zero disables this augmentation. |
| `--random_state` | `42` | Seed for stochastic fitting, sampling or projections. |
| `--n_neighbours` | `5` | Number of nearest profiles retained or compared. |
| `--threads` | `1` | Number of CPU threads requested for supported numerical operations. |
| `--skip_native_contrastive` | `False` | Omit native encoder training from the synthetic model comparison. |
| `--skip_pca` | `False` | Omit the PCA comparator from the synthetic model comparison. |
| `--log_level` | `INFO` | Minimum severity written to the log. DEBUG gives the most detail. |
