# Software test catalogue

Use this catalogue when a CI or local test fails. Each row gives the test name and the behaviour asserted. Parametrisation can produce several cases from one definition. The scientific endpoints are explained in [Interpreting results](interpretation.md).

From the checkout, run `python -m pytest -q tests` for the core suite. To isolate a failure, run `python -m pytest -q path/to/test_file.py -k test_name -vv`. The benchmark runbook gives each suite its required working directory and environment.

## tests/test_all_zero_profiles.py

| Named test | What it checks |
|---|---|
| `test_calculate_all_zero_row_report_flags_observed_zero_rows` | Rows with only zero observed feature values should be flagged. |
| `test_preprocess_removes_all_zero_rows_before_imputation` | All-zero rows should be removed before missing-value imputation. |
| `test_all_zero_filter_can_be_disabled` | Users should be able to disable all-zero row removal for unusual assays. |
| `test_folder_build_then_preprocess_removes_only_fully_merged_zero_profiles` | Filter fully merged zero profiles after the compartment join. |

## tests/test_assay_projects.py

| Named test | What it checks |
|---|---|
| `test_simulated_assay_contract` | Check each experimental design through its normal raw-to-report entry point. |
| `test_generator_reproducibility_and_cli` | Independent runs under one seed reproduce every raw value and leave existing data intact. |
| `test_query_denominators_ties_and_unavailable_data` | Tied neighbours get fractional credit, absent labels remain explicitly unscored. |
| `test_project_configuration_and_failed_run` | Validate source paths, mandatory keys and incomplete well annotation before publishing. |
| `test_suite_cli_and_corrupted_truth` | Check summary denominators and verify that altered expected data fails the benchmark. |
| `test_public_example_cli` | Score a local three-plate fixture through the same reader used for the published study. |
| `test_workflow_file_operations` | Check bounded previews, label ambiguity, source manifests and review collection. |

## tests/test_assay_well_safety.py

| Named test | What it checks |
|---|---|
| `test_source_columns_are_not_promoted_to_primary_assay_keys` | Source wells must remain source keys, not CellProfiler assay keys. |
| `test_explicit_assay_and_source_keys_are_kept_separate` | Users can explicitly identify assay and source key columns. |
| `test_workflow_requires_assay_keys_by_default` | The step-one workflow should fail if only robot/source keys exist. |
| `test_annotation_source_merge_requires_explicit_ambiguous_well` | Annotation tables using generic Well need explicit source-well mapping. |
| `test_single_dataset_can_be_split_by_compound` | Single tables can be split into two datasets without splitting compounds. |
| `test_clipn_alignment_requires_two_datasets` | CLIPn feature alignment should reject a single unsplit dataset. |
| `test_clipn_preprocessing_removes_all_zero_rows_and_features` | Zero-only rows/features are removed before CLIPn fitting. |

## tests/test_batch_heatmaps.py

| Named test | What it checks |
|---|---|
| `test_plot_heatmap_accepts_n_jobs_argument` | Heatmap plotting should accept n_jobs for CLI compatibility. |
| `test_batch_cli_threads_complete_heatmap_plotting` | cpatk-batch --threads should complete through heatmap plotting. |

## tests/test_benchmark_decisions.py

| Named test | What it checks |
|---|---|
| `test_comprehensive_scenarios_are_registered` | Comprehensive mode should include the hard stress scenarios. |
| `test_perturbation_flags_and_training_labels_are_created` | Synthetic generator should expose noisy-label and artefact flags. |
| `test_summarise_comprehensive_validation_negative_control` | Decision summary should fail high held-out signal in a negative control. |
| `test_quick_multiseed_benchmark_without_native` | Benchmark runner should support repeated seeds and decision outputs. |

## tests/test_combined_keys.py

| Named test | What it checks |
|---|---|
| `test_default_combined_key_uses_image_identity` | Default combining should not treat repeated image rows per well as duplicates. |
| `test_explicit_image_level_combined_key_passes` | A source, plate and image key should uniquely identify image-level rows. |
| `test_coarse_well_level_key_fails_with_image_number_suggestion` | Well-level keys should fail helpfully for image-level profiles. |
| `test_key_candidate_report_marks_image_number_extension_unique` | The key candidate report should expose a usable image-level key. |

## tests/test_command_tools.py

| Named test | What it checks |
|---|---|
| `test_installed_commands_offer_help` | Every installed tool accepts --help without inputs or side effects. |
| `test_analysis_commands_write_results` | Run each parser and workflow on measured columns and inspect its expected result. |
| `test_file_stage_commands` | Build, inspect and combine exported profiles with locally restarted image numbers. |
| `test_neighbour_command` | Exercise numeric ordering of wide-format neighbour columns in the CLI. |
| `test_fit_on_training_rows_only` | Held-out-only values cannot influence training imputation, scaling or PCA. |

## tests/test_composite_keys.py

| Named test | What it checks |
|---|---|
| `test_build_profiles_uses_plate_image_composite_key` | Repeated ImageNumber values across plates should merge safely by composite key. |
| `test_repeated_image_number_without_plate_fails` | Repeated ImageNumber without a shared plate key should fail rather than mis-merge. |
| `test_combine_profiles_union_adds_source_and_keeps_features` | Combining two plates should add source labels and preserve feature union. |
| `test_combine_profiles_duplicate_keys_fail` | Duplicate combined profile keys should fail by default. |
| `test_reference_control_qc_reports_zero_mad_features` | Control QC should report weak DMSO/reference features before normalisation. |
| `test_combat_style_location_scale_reduces_batch_mean_shift` | Batch correction should reduce a simple feature-wise batch mean shift. |
| `test_preprocess_writes_before_after_qc_tables` | Preprocessing should return control, batch and replicate QC audit tables. |

## tests/test_compound_holdout.py

| Named test | What it checks |
|---|---|
| `test_holdout_internal_retrieval_is_reported` | Held-out replicate cohesion metrics are calculated from latent rows. |
| `test_missing_holdout_column_reports_status` | A missing holdout column produces a status table rather than crashing. |
| `test_low_shared_feature_fraction_warns` | A small shared intersection relative to the union is warned. |
| `test_complete_alignment_is_info` | Complete shared-feature alignment does not trigger warnings. |
| `test_no_biology_high_batch_message_is_not_biology_present` | Negative-control wording should not call the scenario biology-present. |

## tests/test_correlated_features.py

| Named test | What it checks |
|---|---|
| `test_spearman_correlation_filters_monotonic_nonlinear_features` | Spearman should catch monotonic redundancy missed by strict Pearson. |
| `test_variance_strategy_keeps_highest_variance_representative` | The default strategy should keep the most variable correlated feature. |
| `test_preprocess_records_correlation_method_and_strategy` | Preprocessing outputs should audit the correlation method and strategy. |

## tests/test_cpatk_core.py

| Named test | What it checks |
|---|---|
| `test_infer_metadata_columns_detects_metadata` | Identify metadata before selecting numeric measurements. |
| `test_infer_feature_columns_detects_numeric_features` | Select numeric morphology features from a mixed input. |
| `test_split_metadata_and_features_returns_expected_shapes` | Reconcile the metadata and feature dimensions with the original table. |
| `test_column_inventory_has_all_columns` | Include every input field in the role inventory. |
| `test_validate_columns_present_raises_for_missing` | Reject requested columns missing from the input. |
| `test_parse_column_list_handles_multiple_separators` | Parse column names using the supported separators. |
| `test_feature_matrix_summary` | Verify the dimensions reported for the feature matrix. |
| `test_feature_qc_identifies_constant_feature` | Identify the constant measurement in the QC table. |
| `test_select_features_by_qc_removes_missing_and_constant` | Remove unsupported and invariant measurements after QC. |
| `test_sample_qc_and_flags` | Check per-sample quality flags. |
| `test_robust_z_score_centres_values` | Verify the centre of a robustly standardised feature. |
| `test_flag_profile_outliers_adds_columns` | Check the annotation fields returned by profile outlier detection. |
| `test_qc_summary` | Check the combined QC summary. |
| `test_impute_features_median` | Replace missing measurements with the feature median. |
| `test_impute_features_knn` | Check nearest-neighbour imputation on a partially observed matrix. |
| `test_scale_features_robust` | Check robust scaling of continuous measurements. |
| `test_remove_correlated_features` | Verify removal of redundant measurements. |
| `test_aggregate_profiles` | Check aggregation over replicate observations. |
| `test_preprocess_profiles_returns_expected_outputs` | Verify that preprocessing returns all required output tables. |
| `test_pairwise_distance_matrix` | Check the dimensions of the pairwise distance matrix. |
| `test_nearest_neighbours` | Verify nearest-neighbour output for each query. |
| `test_neighbour_class_summary` | Check the class composition of the retrieved neighbours. |
| `test_kmeans_clustering` | Verify the assignments returned by k-means. |
| `test_agglomerative_clustering` | Verify hierarchical cluster assignments. |
| `test_dbscan_clustering` | Check the profile assignments produced by DBSCAN. |
| `test_silhouette_summary` | Check the silhouette statistic for a known partition. |
| `test_cluster_summary` | Reconcile the cluster summary with the input assignments. |
| `test_pca` | Verify principal component coordinates and explained variance. |
| `test_umap_or_pca_returns_two_columns` | Require a two-dimensional projection with either supported backend. |
| `test_centroid_moa` | Compute class centroids for annotated mechanisms. |
| `test_centroid_scores` | Verify query scores against the reference centroids. |
| `test_knn_moa` | Check neighbour-based mechanism classification. |
| `test_moa_prediction_summary` | Check the summary of mechanism assignments. |
| `test_io_tsv_parquet_excel` | Check tabular exchange with the available file formats. |
| `test_sanitise_sheet_name` | Make worksheet names compatible with Excel. |
| `test_html_table` | Verify HTML table generation. |
| `test_list_supported_tables` | Identify supported tables in the example directory. |
| `test_inspection_file_and_directory` | Inspect an individual input and its containing directory. |
| `test_static_plotting_functions` | Check the written static plots. |
| `test_interactive_plotting_function` | Verify the interactive plotting result. |
| `test_html_report` | Check the generated HTML report on disk. |
| `test_ai_status` | Check the reported availability of optional learning backends. |

## tests/test_diagnostic_contracts.py

| Named test | What it checks |
|---|---|
| `test_malformed_project_never_starts` | Reject ambiguous key lists and invalid source paths before creating results. |
| `test_named_file_options_and_supervision_exclusions` | Preserve the order of explicit exclusions, de-duplicate values and reject name collisions. |
| `test_adapter_alignment_requires_shared_measurements` | Keep absent features separate from zeros and preserve missing-label information. |
| `test_adapter_cleaning_thresholds_and_failed_sources` | Do not silently proceed when one or all sources lose every usable profile. |
| `test_missing_training_evidence_and_model_alerts` | Distinguish poor retrieval, technical structure and a small enriched effect. |
| `test_legacy_output_links_never_overwrite_results` | Cover missing files, cross-device linking and a filesystem without link support. |
| `test_optional_backend_resolution_and_chunking` | Resolve explicitly named classes and preserve empty batches during batched inference. |
| `test_failed_gpu_inspection_does_not_block_cpu` | Treat device enumeration errors as unavailable GPU metadata. |
| `test_replicate_boundaries_and_sampling` | Validate pair indices, pair budgets and the denominator of sampled correlations. |
| `test_invalid_stability_and_scale_arguments` | Prevent unstable resampling and misleading scale summaries from incomplete inputs. |

## tests/test_documentation_contract.py

| Named test | What it checks |
|---|---|
| `test_function_documentation` | Check actual function signatures against their documented inputs and return sections. |

## tests/test_encoder_boundaries.py

| Named test | What it checks |
|---|---|
| `test_invalid_encoder_option` | Reject each invalid setting by name before the model allocates memory. |
| `test_encoder_dependencies_and_configuration` | Provide actionable errors on invalid config types and missing tensor support. |
| `test_split_boundaries` | Reject invalid split proportions and inconsistent row dimensions. |
| `test_split_keeps_rare_positives_in_training` | Retain rare groups and assign each available profile to exactly one split. |
| `test_batch_sampling_rejects_impossible_pairs` | Keep inconsistent indices and undersized batches out of paired sampling. |
| `test_per_label_sampling_validates_domain_inputs` | Require two positives and known domain assignments for the requested sample. |
| `test_no_retrieval_on_leaking_or_invalid_folds` | Disallow a query in its own reference bank and check alignment before scoring. |
| `test_singletons_and_impossible_cross_domain_retrieval` | Express undefined retrieval and chance as missing measurements. |
| `test_invalid_minibatch_loss` | Never assign an apparently excellent loss to a batch without a valid positive. |
| `test_encoder_layers_augmented_input_and_empty_predictions` | Check activation choice, augmentation, empty chunks and explicit device selection. |
| `test_alignment_and_positive_label_failures` | Distinguish missing labels, incompatible matrices and invalid input measurements. |
| `test_full_holdout_retrains_at_each_repeat` | Train on repeated measurements and verify complete compound exclusion in each repeat. |

## tests/test_end_to_end.py

| Named test | What it checks |
|---|---|
| `test_cli_from_raw_files_to_html` | Run two installed commands in isolation and reconcile their report with the well table. |
| `test_profile_to_mechanism_report` | Check separate annotation and in-table label routes through classification and plotting. |
| `test_query_explanation_and_control_reports` | Explain one query, exclude its self-match and report controls separately. |

## tests/test_external_backend.py

| Named test | What it checks |
|---|---|
| `test_standardise_clipn_metadata_from_aliases` | Alias metadata should be copied into canonical CLIPn fields. |
| `test_align_dataset_features_excludes_metadata_and_uses_intersection` | Feature alignment should keep shared biological numeric features only. |
| `test_clean_impute_and_scale_aligned_removes_nonfinite_and_imputes` | CLIPn preprocessing should clean infinity, impute and scale shared features. |
| `test_run_clipn_workflow_without_backend_writes_audit_report` | Unavailable CLIPn backends should not crash the audit workflow. |
| `test_run_clipn_workflow_with_fake_backend` | A compatible backend should be fitted and projected into a latent table. |

## tests/test_file_discovery.py

| Named test | What it checks |
|---|---|
| `test_ignored_sidecar_path_detects_hidden_files` | Hidden and AppleDouble files should be ignored during discovery. |
| `test_list_supported_tables_skips_appledouble_files` | Supported-table discovery should not include macOS sidecars. |
| `test_inspect_directory_ignores_appledouble_files` | Inspection should skip AppleDouble files rather than crashing. |
| `test_profile_discovery_skips_appledouble_files` | Profile-building discovery should skip sidecar files too. |
| `test_safe_spearmanr_falls_back_without_scipy` | A pandas/numpy Spearman fallback should be available. |

## tests/test_imputation_and_controls.py

| Named test | What it checks |
|---|---|
| `test_normalise_column_names_removes_bom_and_spaces` | Column-name cleanup should remove BOM characters and spaces. |
| `test_canonicalise_well_value` | Well names should be normalised where possible. |
| `test_metadata_aliases_are_created` | Common metadata aliases should be standardised. |
| `test_drop_unnamed_index_columns` | Likely accidental index columns should be removable. |
| `test_group_median_imputation` | Group-median imputation should use metadata groups. |
| `test_missingness_indicators` | Missingness indicators should be generated for missing features. |
| `test_summarise_imputation` | Imputation reporting should compare before and after matrices. |
| `test_preprocess_profiles_v021_outputs` | Preprocessing should return the expanded report tables. |
| `test_feature_family_summary` | Feature family summaries should classify common CP features. |
| `test_preprocessing_plots_and_report` | Preprocessing plots and HTML report should be writable. |

## tests/test_imputation_scaling.py

| Named test | What it checks |
|---|---|
| `test_fast_median_preserves_shape_index_and_columns` | Median imputation should preserve table layout and remove missing values. |
| `test_fast_mean_and_zero_imputation` | Mean and zero imputation should use the same safe numeric path. |
| `test_knn_single_row_falls_back_to_fast_median` | A one-row KNN request should use the safe median fallback. |

## tests/test_inference_safeguards.py

| Named test | What it checks |
|---|---|
| `test_bootstrap_requires_a_valid_population` | Reject single-axis data, tiny samples and impossible resampling fractions. |
| `test_oversized_clusters_and_invalid_shapes` | Report unsupported cluster counts and retain valid stability measurements. |
| `test_identity_aggregation_and_missing_measurements` | Require a valid aggregation unit and impute missing values before normalisation. |
| `test_annotations_and_unlabelled_clusters` | Reject incomplete mappings, split multiple labels and bound purity thresholds. |
| `test_multiple_centroids_and_invalid_anchors` | Check aggregation over multiple centroids and exclude unsupported annotation choices. |
| `test_classification_rejects_misaligned_and_unobserved_classes` | Distinguish missing overlapping features from a class with too few training examples. |
| `test_local_query_selection_audit` | Verify query files, empty neighbourhoods, self-only hits and invalid feature tables. |
| `test_empty_feature_contrast_and_ks` | Verify simulation-free two-sample tests including a comparison with no controls. |
| `test_shap_axis_and_label_identity` | Verify class-specific explanations for both standard three-dimensional output orders. |
| `test_real_shap_with_bounded_sample` | Fit both linear and tree explainers on a bounded, reproducible example. |
| `test_missing_optional_shap_is_reported` | Return an explicit status and empty feature evidence when the explainer cannot import. |
| `test_projection_interfaces_without_manifold_dependencies` | Use fixed coordinates to isolate input order, plotting and small-sample guardrails. |
| `test_small_plotting_and_clustering_inputs` | Check single-row matrices, cosine zeros, invalid modes and feature restrictions. |

## tests/test_integration_diagnostics.py

| Named test | What it checks |
|---|---|
| `test_batch_module_does_not_expose_test_prefixed_helpers` | Production helpers should not be discovered as unittest test cases. |

## tests/test_interactive_explorer.py

| Named test | What it checks |
|---|---|
| `test_clusters_use_full_space_and_selection_is_deterministic` | Keep distinct row IDs, omit incomplete inputs and encode hostile metadata safely. |
| `test_well_map_and_unusable_profiles` | Return no graph for degenerate input and distinguish measured wells from latent values. |

## tests/test_internal_validation.py

| Named test | What it checks |
|---|---|
| `test_contrastive_module_imports_without_torch` | Import should succeed and defer a clear error until model use. |
| `test_ground_truth_metrics_use_native_internal_neighbours` | Ground-truth retrieval must be calculated from native split indices. |
| `test_invalid_native_indices_fail_defensively` | Out-of-range native neighbour indices must raise a clear error. |
| `test_top_level_native_metric_matches_training_split` | Scenario decisions must use the genuine internal held-out metric. |
| `test_all_validation_shells_call_matching_collectors` | Synthetic, malaria, and mitotox scripts must auto-run collectors. |

## tests/test_latent_scenarios.py

| Named test | What it checks |
|---|---|
| `test_generate_synthetic_profiles_has_expected_shape_and_metadata` | Synthetic generator should create feature and metadata columns. |
| `test_retrieval_metrics_report_expected_columns` | Embedding retrieval metrics should include compound and batch rates. |
| `test_small_synthetic_benchmark_runs_native_contrastive` | A small synthetic benchmark should run the native backend and write outputs. |

## tests/test_logging_and_labels.py

| Named test | What it checks |
|---|---|
| `test_default_clipn_zero_policy_keeps_real_zeros` | The reviewed default keeps real zeros and records an audit. |
| `test_configure_logging_closes_previous_file_handlers` | Reconfiguring the CPATK logger should close old file handlers. |
| `test_query_background_summary_records_requested_contrast` | The explanation summary should state that query-vs-background was requested. |

## tests/test_matrix_diagnostics.py

| Named test | What it checks |
|---|---|
| `test_matrix_extremes_flags_large_profile_norm_ratio` | Extreme profiles should be visible in the diagnostics table. |
| `test_matrix_extremes_validates_thresholds` | Invalid diagnostic thresholds should fail early. |
| `test_pca_dominance_warning` | A PC1 ratio above the threshold should produce a warning. |
| `test_reference_scale_floor_and_clipping` | Tiny control dispersion should be floored and transformed values clipped. |
| `test_reference_logging_handles_groups_without_controls` | Logging should remain safe when every group lacks controls. |
| `test_reference_scale_error_policy` | Strict mode should reject unusably small control scales. |
| `test_normalise_group_value` | Exclusion matching should be case and separator robust. |
| `test_linear_pair_mapping_matches_combinations` | Linear upper-triangle mapping should match itertools ordering. |
| `test_pair_sampling_is_reproducible_and_capped` | Large groups should yield a deterministic capped pair set. |
| `test_replicate_group_audit_excludes_empty_and_caps_pairs` | Audit should show excluded controls and sampled compound pairs. |
| `test_replicate_correlations_respect_exclusions_and_cap` | Pair output should not contain excluded groups or exceed the cap. |
| `test_aggregate_profile_table_preserves_replicates` | Plate/well aggregation should retain several rows per compound. |
| `test_aggregate_profile_table_rejects_missing_group` | Missing grouping metadata should fail clearly. |
| `test_replicate_structure_report` | Report should count repeated trainable labels and ignored controls. |
| `test_unique_holdout_selection_changes_between_repeats` | Holdout repeats should use distinct group sets when possible. |
| `test_backend_run_succeeded` | Status parsing should work on the table written by cpatk-latent. |
| `test_audit_reports_missing_query` | A query absent from the neighbour table should be explicit. |
| `test_audit_reports_schema_problem` | Missing neighbour columns should be visible rather than silent. |
| `test_preprocess_function_end_to_end_outputs_new_audits` | The Python workflow should expose all new production audit tables. |
| `test_cli_preprocess_aggregate_and_classical` | A small real-file pipeline should run across three command-line modes. |

## tests/test_measurement_contracts.py

| Named test | What it checks |
|---|---|
| `test_scientific_identifier_contract` | Check exact identifiers and permitted keys against hand-specified values. |
| `test_count_duplicate_physical_keys` | Two duplicated rows on one plate are a single ambiguous well. |
| `test_unit_vectors_and_empty_rows` | A 3–4 vector is divided by five and an all-zero vector remains finite. |
| `test_centroid_similarities_and_local_scaling` | Orthogonal unit centroids have exact cosine and neighbourhood-corrected scores. |
| `test_neighbour_cutoff_ties` | Only the tie-inclusive mode includes a second compound at the same distance. |
| `test_drift_effect_direction` | The sign of Cliff's delta represents early minus late and is zero for ties. |
| `test_drift_medians_follow_image_order` | Repeated objects within an image contribute one central value to the drift series. |
| `test_seed_matched_advantage` | Choose the better unsupervised score separately for each matched random seed. |

## tests/test_mechanism_scoring.py

| Named test | What it checks |
|---|---|
| `test_prepare_embedding_matrix_aggregates_replicates` | Replicate rows should aggregate to one row per compound. |
| `test_bootstrap_kmeans_stability_returns_k_selection` | Bootstrap stability should evaluate valid k values. |
| `test_make_pseudo_anchors_outputs_anchor_tables` | Pseudo-anchor generation should return assignments and summaries. |
| `test_centroid_scoring_with_subcentroids` | Centroid scoring should produce top predictions and a score matrix. |
| `test_csls_and_anchor_permutation` | CSLS scoring and anchor permutation should be finite on small data. |
| `test_pairwise_distance_outputs` | Pairwise distance helper should return matrices and neighbours. |
| `test_cli_generates_advanced_outputs` | The CLI should run pseudo-anchor and advanced MOA scoring. |

## tests/test_metadata_audits.py

| Named test | What it checks |
|---|---|
| `test_html_report_links_copied_html_assets_under_report_assets` | Interactive HTML assets copied into report_assets should have valid links. |
| `test_visualisation_workflow_returns_output_manifest` | Visualisation workflow should return paths it wrote. |
| `test_duplicate_image_rows_fail_by_default` | Duplicate ImageNumber rows should no longer be silently kept first. |
| `test_duplicate_metadata_keys_fail_by_default` | Duplicate external metadata keys should fail unless a policy allows them. |
| `test_knn_imputation_caps_neighbours_for_small_tables` | KNN imputation should cap n_neighbors to the available sample count. |
| `test_reference_normalisation_uses_pre_imputation_controls` | Reference/control statistics should be calculated before imputation. |
| `test_prepare_metadata_canonicalises_wells_and_legacy_aliases` | A1-style wells should become A01 and legacy columns should be added. |
| `test_annotation_merge_uses_source_plate_and_source_well` | Messy source plate/well annotations should merge after canonicalisation. |
| `test_metadata_validation_workflow_writes_formatted_metadata` | The step-one workflow should write formatted_metadata.tsv and reports. |

## tests/test_metadata_merges.py

| Named test | What it checks |
|---|---|
| `test_well_derivation_from_row_and_column` | Metadata_Well should be derived from row/column metadata. |
| `test_derive_well_preserves_existing_values` | Existing well values should not be overwritten by row/column derivation. |
| `test_replace_nonfinite_with_nan` | Infinite values should be converted to missing values before QC. |
| `test_zero_fraction_filter` | High-zero features should be removable when requested. |
| `test_preprocess_reports_nonfinite_and_zero_filter` | Preprocessing should report non-finite values and honour zero filtering. |
| `test_folder_build_merges_multiple_metadata_tables` | Profile building should support more than one external metadata table. |
| `test_read_table_uses_utf8_sig_for_csv` | CSV input with BOM should be read cleanly. |
| `test_detailed_cluster_permutation_returns_null_table` | Detailed permutation testing should expose the null distribution. |
| `test_k_range_evaluation` | K-range evaluation should combine silhouette, permutation and bootstrap diagnostics. |
| `test_moa_separability` | MOA separability should compare within- and between-class distances. |
| `test_prediction_confidence_summary` | Prediction confidence summaries should work for probability and margin tables. |

## tests/test_method_guidance.py

| Named test | What it checks |
|---|---|
| `test_bundled_method_guide_loads_and_mentions_core_methods` | The package should always ship a reusable method guide. |
| `test_strategy_summary_ranks_candidate_strategy` | A compact strategy summary should be created from run outputs. |
| `test_single_group_batch_column_is_not_reported_as_tested` | Single-level metadata cannot be meaningfully tested for PC association. |
| `test_pairwise_replicate_correlations_are_written_compressed` | The full pairwise replicate table should not be written as a huge plain TSV. |
| `test_clipn_backend_provenance_has_required_fields` | CLIPn reports should record whether output is backend or fallback-derived. |
| `test_generic_backend_loss_remains_training_loss_fallback` | A backend exposing only loss should retain compatible provenance. |
| `test_query_background_shap_skips_query_that_is_background` | A background/control query should be skipped rather than compared with itself. |
| `test_report_exports_method_guide_and_strategy_summary` | cpatk-report should be able to pull in strategy comparison and guide files. |

## tests/test_native_encoder.py

| Named test | What it checks |
|---|---|
| `test_default_backend_is_cpatk_contrastive` | Default latent backend should be CPATK-native, not published CLIPn. |
| `test_supervised_contrastive_loss_is_positive` | Loss should be finite and positive for a valid positive-pair batch. |
| `test_positive_batch_contains_repeated_labels` | The sampler should construct batches with repeated labels. |
| `test_native_backend_returns_latent_and_training_tables` | Native backend should return latent, training and audit tables. |
| `test_run_clipn_workflow_can_use_native_backend` | The existing latent CLI workflow should support cpatk_contrastive. |

## tests/test_neighbourhood_explanations.py

| Named test | What it checks |
|---|---|
| `test_benjamini_hochberg_monotonic_adjustment` | BH adjustment should preserve shape and bound q-values. |
| `test_clean_numeric_feature_matrix_excludes_qc_columns` | Feature cleaning should exclude ImageNumber and Count columns. |
| `test_select_neighbour_ids_sorts_and_excludes_query` | Neighbour selection should respect distances and avoid self-neighbours. |
| `test_query_background_statistics` | Query-background tests should return per-feature statistics and q-values. |
| `test_two_sample_stats_rejects_bad_masks` | Mismatched masks should fail clearly. |
| `test_make_binary_neighbourhood_dataset` | Binary query-vs-neighbour setup should produce target labels. |
| `test_neighbourhood_shap_outputs_tables` | Neighbourhood SHAP should return auditable tables when SHAP is available. |
| `test_plot_outputs_for_stats_and_shap` | Plot helpers should write files for feature stats and SHAP outputs. |
| `test_parse_query_ids_from_inline_and_file` | Query parsing should accept inline IDs and files. |
| `test_group_importance_by_family` | Feature-family grouping should summarise SHAP/importance scores. |

## tests/test_object_key_propagation.py

| Named test | What it checks |
|---|---|
| `test_requested_plate_image_key_is_propagated_to_object_table` | Object tables without plate columns should use the Image table mapping when safe. |
| `test_ambiguous_image_number_mapping_fails_for_explicit_composite_key` | A repeated ImageNumber with multiple plates must not be guessed for object rows. |

## tests/test_object_trimming.py

| Named test | What it checks |
|---|---|
| `test_trim_object_table_removes_extreme_object` | Robust-distance trimming should remove the most extreme object row. |
| `test_build_profiles_reports_object_trimming` | Profile building should expose trimming summary tables when enabled. |

## tests/test_output_integrity.py

| Named test | What it checks |
|---|---|
| `test_plot_contracts_without_measurements` | Distinguish invalid mandatory plot columns from unavailable optional figures. |
| `test_output_discovery_and_report_command` | Discover figures once, exclude hidden assets and preserve the source table link. |
| `test_excel_export_and_unknown_format` | Read back a tabular workbook and surface a specific error on unsupported file types. |
| `test_malformed_and_duplicate_metadata_fields` | Keep colliding headings distinct and preserve unknown well components. |
| `test_profile_combination_ambiguity` | Reject ambiguous source labels, empty inputs and a non-existent join policy. |
| `test_reject_unsupported_supervised_models` | Check classifier dispatch, minimum label support and common feature requirements. |
| `test_control_status_is_conservative` | Summarise ambiguous controls independently of a measured failure. |
| `test_shell_workflow_outputs_and_unsafe_source_names` | Validate preview boundaries and require a one-to-one mapping to output names. |
| `test_processing_command_aggregates_fields_before_qc` | Read a field-level table and verify the physical unit written by the CLI. |

## tests/test_package_contracts.py

| Named test | What it checks |
|---|---|
| `test_all_functions_have_google_docstrings` | Every function must document purpose, parameters, and return values. |
| `test_public_contrastive_functions_have_specific_docstrings` | Core contrastive APIs must explain their scientific purpose clearly. |
| `test_config_validation_rejects_inconsistent_values` | Invalid training settings should fail before model allocation. |
| `test_domain_aware_sampler_uses_cross_domain_pairs` | Eligible positive groups should span domains when requested. |
| `test_domain_aware_validation_preserves_domain_diversity` | Repeated labels should retain multiple domains in training where possible. |
| `test_augmentation_validates_parameters` | Training augmentations should reject unsafe parameter values. |
| `test_random_expectation_and_chance_correction` | Chance metrics should use the observed label-frequency distribution. |
| `test_validation_to_train_retrieval_is_strict` | Validation queries should retrieve only from the training partition. |
| `test_nonconstant_metadata_is_dropped_and_audited` | Ambiguous metadata must not be silently copied into aggregated rows. |
| `test_holdout_excludes_controls_and_large_groups` | Control-like and oversized groups must be ineligible for holdout. |
| `test_public_latent_adapter_facade` | The current adapter facade should expose status parsing safely. |
| `test_backend_namespace_is_unambiguous` | Native and external latent backends must use distinct namespaces. |
| `test_native_cli_writes_only_native_namespace` | The native CLI should complete and avoid CLIPn-named output files. |

## tests/test_phenotype_anchors.py

| Named test | What it checks |
|---|---|
| `test_normalise_phenotype_label_table_audits_duplicates` | Duplicate label rows should be removed and audited. |
| `test_label_pseudo_anchor_clusters_adds_moa_final` | Phenotype labels should annotate confident pseudo-anchor clusters. |
| `test_moa_cli_uses_phenotype_labelled_pseudo_anchors` | The MOA CLI should write phenotype-labelled pseudo-anchor outputs. |

## tests/test_processing_safeguards.py

| Named test | What it checks |
|---|---|
| `test_processing_thresholds` | Reject nonsensical cut-offs before they discard measured profiles. |
| `test_reference_parameters` | Require controls, a valid scale floor and positive clipping bounds. |
| `test_controls_and_scale_floor_are_traceable` | Verify hand-computed centring, constant controls and a plate with no vehicles. |
| `test_imputation_fallbacks_and_unsupported_options` | Use plate means when available and safe neighbours on very small tables. |
| `test_plate_correction_preserves_small_groups_and_flags_confounding` | Leave undersized plates unchanged and avoid division by zero on flat features. |
| `test_correlation_choices_are_reproducible` | Retain a protected feature when two scaled copies compete for retention. |
| `test_filter_limits_and_non_numeric_metadata` | Audit a skipped quadratic calculation separately from an empty feature set. |
| `test_aggregate_and_feature_families` | Check mean aggregation counts and distinct summaries for missingness and spatial features. |
| `test_preprocess_preserves_ids_after_zero_filter_and_indicator_selection` | Follow a missing value and an empty well through combined preprocessing operations. |
| `test_synthetic_dimensions` | Enforce the design requirements of a simulated retrieval experiment. |
| `test_synthetic_damage_is_recorded_against_individual_wells` | Check the simulated missing measurements and outliers against their recorded truth. |
| `test_synthetic_status_and_membership` | Record unusable embeddings without reporting spurious zero retrieval. |
| `test_trimming_guardrails` | Validate thresholds, the distance name and the group identity before trimming. |
| `test_trimming_keeps_uninformative_groups_and_rejects_extremes` | Preserve groups without spread while discarding a clear outlier in a valid group. |

## tests/test_profile_methods.py

| Named test | What it checks |
|---|---|
| `test_normalise_well_name` | Check canonical row letters and zero-padded well numbers. |
| `test_add_plate_position_columns` | Check the row and column annotations derived from a well identifier. |
| `test_summarise_plate_metric` | Verify the per-plate metric summary for the example wells. |
| `test_summarise_layout_axis` | Verify the summary of measurements across a plate axis. |
| `test_run_plate_layout_diagnostics` | Check the files produced by the plate layout workflow. |
| `test_replicate_correlations` | Calculate within-group correlations for the known replicate structure. |
| `test_neighbour_sets` | Check the number of neighbours returned per profile. |
| `test_bootstrap_neighbour_stability` | Test whether bootstrap neighbour stability yields per-profile evidence. |
| `test_consensus_clustering` | Check consensus assignments over resampled profiles. |
| `test_permutation_test_cluster_structure` | Compare observed clustering with the permutation reference. |
| `test_bootstrap_cluster_stability` | Verify the stability summaries across bootstrap samples. |
| `test_batch_centroid_distances` | Check pairwise distances between technical batches. |
| `test_pc_metadata_association` | Measure the association between metadata and principal components. |
| `test_batch_prediction` | Check the output of batch prediction on labelled examples. |
| `test_build_classifier_supported_models` | Construct each supported classifier with the test configuration. |
| `test_cross_validate_classifier` | Check out-of-fold predictions and classification summaries. |
| `test_train_predict_classifier` | Fit a classifier and predict labels for a separate query table. |
| `test_compare_moa_models` | Compare the selected models on the same mechanism labels. |
| `test_permutation_feature_importance` | Check the ranking returned by feature permutation. |
| `test_group_feature_importance_by_family` | Aggregate constituent feature scores by measurement family. |
| `test_shap_importance_status` | Verify that attribution reports its availability to the caller. |
| `test_clipn_backend_missing` | Report the absence of the optional integration backend. |
| `test_align_dataset_features` | Check the shared feature set across two independent sources. |
| `test_clipn_config_roundtrip` | Read back adapter settings after serialisation. |
| `test_run_clipn_adapter_without_backend` | Check the in-memory diagnostic when fitting is unavailable. |
| `test_publication_plot_helpers` | Verify that the publication plots are written. |
| `test_interactive_heatmap` | Verify the optional interactive heatmap output. |
| `test_richer_html_report` | Read back multiple evidence sections from a generated report. |

## tests/test_protected_features.py

| Named test | What it checks |
|---|---|
| `test_protected_feature_survives_variance_qc_when_usable` | A usable requested feature should be retained despite low variance. |
| `test_protected_feature_survives_correlation_filter` | Protected features should not be removed as redundant correlation hits. |
| `test_protected_feature_loader_combines_inline_and_file` | Protected feature names can come from CLI text and a one-per-line file. |
| `test_clipn_early_stopping_policy_is_reported` | Chunked training-loss early stopping should write a summary table. |

## tests/test_quality_and_reporting.py

| Named test | What it checks |
|---|---|
| `test_feature_inference_excludes_qc_and_provenance_by_default` | Exclude counts and execution time from default morphology features. |
| `test_column_role_report_is_auditable` | Column-role report should explain selected and excluded columns. |
| `test_winsorisation_clips_extreme_values` | Winsorisation should clip extreme feature values and report it. |
| `test_reference_normalisation_within_plate` | Reference normalisation should use DMSO controls within each plate. |
| `test_batch_centering` | Batch centering should centre each batch independently. |
| `test_preprocess_returns_v022_audit_tables` | Preprocessing should include the new audit and normalisation tables. |
| `test_moa_centroid_scores_include_confidence_margin` | Centroid scores should include confidence and margin columns. |
| `test_knn_can_return_neighbour_table` | KNN classification should optionally return neighbour details. |
| `test_leave_one_out_centroid_validation` | Leave-one-out centroid validation should produce a summary. |
| `test_shap_value_conversion_for_multiclass_arrays` | SHAP array conversion should support sample-feature-class arrays. |
| `test_html_report_contains_cards_and_assets` | The richer HTML report should contain key summary cards. |

## tests/test_raw_profile_build.py

| Named test | What it checks |
|---|---|
| `test_infer_table_roles` | Table role inference should identify image, object and metadata tables. |
| `test_inspect_folder_supports_csv_tsv_and_gz` | Folder inspection should handle CSV, TSV and gzipped CSV input. |
| `test_build_profiles_from_folder_aggregates_objects_and_merges_metadata` | Profile builder should aggregate object tables to ImageNumber and merge metadata. |
| `test_built_profiles_can_be_preprocessed_and_imputed` | Merged profiles should flow into preprocessing and impute remaining missing values. |
| `test_read_table_handles_gzipped_tsv_and_csv` | Generic table reader should support compressed CSV and TSV inputs. |

## tests/test_report_discovery.py

| Named test | What it checks |
|---|---|
| `test_discover_summary_tables` | Find only recognised, bounded summary tables and keep nested stage labels distinct. |
| `test_padded_identifiers_survive_loading` | Keep prefixes of numeric plate, well and treatment identifiers in a raw input. |

## tests/test_reporting_paths.py

| Named test | What it checks |
|---|---|
| `test_projection_and_matrix_status` | Identify missing PCA results, non-finite data and degenerate profile norms. |
| `test_report_detects_native_and_unknown_table_formats` | Discover column headers without treating unsupported formats as delimited tables. |
| `test_manifest_and_duplicate_paths_are_resolved_relative_to_input` | Resolve a manifest beside its files and keep empty or missing queries out of controls. |
| `test_neighbour_distance_and_rank_audits` | Preserve unordered distances, self-removal, numerical rank order and absent-query status. |
| `test_scatter_projection_is_editable_as_data` | Retain compound and centroid rows in the same coordinate frame and write static output. |
| `test_failed_explainer_and_plotting_do_not_fabricate_results` | Isolate optional library errors and retain their diagnostic messages. |

## tests/test_retrieval_baselines.py

| Named test | What it checks |
|---|---|
| `test_validation_to_train_metrics_are_reported` | Validation-to-train retrieval should avoid all-row self-neighbour bias. |
| `test_negative_control_uses_validation_to_train_pass_fail` | The synthetic score table should include held-out pass/fail checks. |

## tests/test_runtime_and_assets.py

| Named test | What it checks |
|---|---|
| `test_package_version` | The installed package should expose the maintenance release version. |
| `test_runtime_provenance_is_tabular_and_complete` | Runtime provenance should expose the resolved interpreter and version. |
| `test_latent_plots_do_not_append_missing_interactive_path` | Static plots should survive an unavailable interactive writer. |
| `test_metadata_example_validates_without_key_warnings` | The documented example should produce clean assay and source keys. |
| `test_batch_cli_writes_html_report` | Batch diagnostics should be reviewable without opening a workbook. |

## tests/test_runtime_device.py

| Named test | What it checks |
|---|---|
| `test_device_provenance` | Record the device reported by the selected PyTorch installation. |
| `test_device_without_torch` | Record an unavailable optional runtime while retaining all other provenance. |

## tests/test_table_contracts.py

| Named test | What it checks |
|---|---|
| `test_aggregation_rejects_unusable_groups` | Reject invalid aggregation units, unknown measurements and empty groups. |
| `test_forbid_inconsistent_metadata_in_aggregates` | Preserve a constant identifier only where that group supports it. |
| `test_duplicate_key_policies` | Distinguish a repeated assignment from contradictory annotations for one well. |
| `test_metadata_key_selection_and_duplicate_audit` | Opt in to single-key merges and expose duplicate and missing key status explicitly. |
| `test_metadata_workflow_joins_across_repeated_well_addresses` | Use the physical plate to distinguish the same address in two annotation tables. |
| `test_image_backbone_conflicts_and_missing_keys` | Stop explicit image propagation when local image numbers have ambiguous mappings. |
| `test_object_feature_identity_and_mean` | Require a numeric morphology measurement alongside the complete image key. |
| `test_neighbour_list_round_trip_and_overlaps` | Sort by rank or distance, remove self and verify the overlap report on identical runs. |
| `test_no_neighbours_and_invalid_formats` | Handle absent neighbours and reject tables without identifiable query columns. |
| `test_undefined_acquisition_statistics` | Represent missing or constant time series by missing estimates. |
| `test_drift_inventory_distinguishes_unreadable_and_unindexed_tables` | Retain the inventory of readable tables and log why unusable files were omitted. |

## tests/test_thread_controls.py

| Named test | What it checks |
|---|---|
| `test_thread_count_is_normalised` | Invalid or small thread counts should resolve to a positive value. |
| `test_configure_threading_sets_environment` | Thread configuration should set common native-library variables. |
| `test_pairwise_distances_accept_threads` | Pairwise distance calculation should accept an n_jobs argument. |
| `test_estimators_accept_n_jobs` | Supported tree estimators should receive the requested n_jobs. |
| `test_cli_and_configs_include_threads` | Latent CLI and config objects should expose thread settings. |
| `test_cross_validation_thread_arguments_run` | ML and batch diagnostic functions should run with n_jobs > 1. |
| `test_native_contrastive_records_threads` | Native contrastive training should record the configured thread count. |

## tests/test_tool_contracts.py

| Named test | What it checks |
|---|---|
| `test_backend_paths_and_manifest` | A relative-path manifest resolves from its directory and loads both matrices. |
| `test_column_lists_and_conflicts` | Read a feature list and locate conflicting annotations within a key. |
| `test_explainability_sampling_and_models` | SHAP axes and feature rankings preserve measured feature identity. |
| `test_projections_and_neighbour_statistics` | Verify coordinate alignment and the hypergeometric expectation on small known data. |
| `test_optional_coordinate_backends_report_missing_dependency` | Each optional coordinate method clearly identifies its missing package. |
| `test_report_asset_collisions_and_review_priority` | Identically named figures remain distinct and warnings take priority over passes. |
| `test_benchmark_cli_minimum` | Exercise the installed synthetic benchmark API and verify its shared partition. |
| `test_execution_audit_distinguishes_import_from_test` | A function passes the coverage audit only with a test context on its body. |

## tests/test_training_labels.py

| Named test | What it checks |
|---|---|
| `test_normalise_positive_value_is_case_and_separator_robust` | Control-label matching should be robust to common spelling variants. |
| `test_positive_label_report_marks_empty_as_excluded` | The audit table should show that empty labels are not trainable positives. |
| `test_native_training_summary_counts_ignored_profiles` | Fitting should exclude ignored labels from supervised training. |
| `test_compound_holdout_does_not_select_ignored_groups` | Whole-compound holdout should not choose empty wells as held-out groups. |
| `test_cli_parses_ignore_values_and_disable_flag` | CLI should expose native ignore-positive-value controls. |

## tests/test_validation_release.py

| Named test | What it checks |
|---|---|
| `test_validation_report_entrypoint` | Render the measured and simulated comparisons with portable embedded downloads. |

## tests/test_visual_diagnostics.py

| Named test | What it checks |
|---|---|
| `test_select_feature_columns_excludes_metadata` | Feature selection should exclude known metadata and provenance. |
| `test_l2_norm_summary_counts_zero_norms` | Latent norm summary should report zero vectors. |
| `test_pca_and_heatmap_outputs` | PCA and heatmap utilities should produce expected tables and plots. |
| `test_knn_topology_has_edges` | kNN topology should return nodes and edges. |
| `test_run_visualisation_workflow` | The visualisation workflow should write report outputs. |
| `test_zscore_row_mode` | Row z-scoring should centre each row. |
| `test_infer_compartment_from_name` | Compartment names should be inferred from CellProfiler filenames. |
| `test_drift_statistics_detect_trend` | A monotonically drifting feature should have positive rho. |
| `test_run_drift_qc_writes_outputs` | Drift QC should process a small object table and write a report. |
| `test_kde_density_is_optional` | KDE density colouring should degrade gracefully if SciPy cannot import. |
| `test_normalise_long_table` | Column aliases should be normalised. |
| `test_rank_biased_overlap` | Identical ranked lists should have higher RBO than disjoint lists. |
| `test_evaluate_neighbour_overlap` | Overlap evaluation should summarise runs. |
| `test_shared_neighbour_table` | Shared neighbour table should align similarities for compound pairs. |
| `test_run_neighbour_workflow_writes_report` | Neighbour workflow should write HTML and TSV outputs. |

## tests/test_workbook_and_reports.py

| Named test | What it checks |
|---|---|
| `test_large_excel_sheet_is_previewed_and_audited` | Large tables should not crash workbook writing. |
| `test_report_uses_summary_heading_and_links_tables` | Reports should use the plainer Summary heading. |
| `test_auto_plot_discovery_finds_svg_outputs` | Plot discovery should find common figure outputs. |
| `test_empty_after_any_zero_filter_has_clear_message` | Strict any-zero filtering should fail before sklearn scaler errors. |

## tests/test_zero_policy.py

| Named test | What it checks |
|---|---|
| `test_keep_policy_audits_but_keeps_literal_zeros` | The default policy should audit zeros but keep them for CLIPn. |
| `test_drop_rows_policy_can_fail_loudly` | Strict row dropping should explain when it removes every sample. |
| `test_clean_impute_scale_applies_zero_policy_after_imputation` | Zeros and missing values are handled after the alignment/imputation step. |
| `test_report_uses_summary_not_executive_summary` | Generated reports should avoid the unwanted executive-summary wording. |
| `test_query_background_shap_writes_per_query_report` | cpatk-explain should report a query-vs-DMSO explanation. |

## benchmarks/figures/tests/test_figures.py

| Named test | What it checks |
|---|---|
| `test_all_table_transformations_and_error_handling` | Recalculate the values used in each figure and reject incomplete evidence. |
| `test_generated_native_charts_and_workbooks` | Verify genuine chart parts, series, data caches and editable workbooks. |
| `test_cli_and_print` | Check the named CLI and optionally render a printable copy of the real slide. |

## benchmarks/figures/tests/test_prepare_data.py

| Named test | What it checks |
|---|---|
| `test_raw_evidence` | Count excluded controls and reject disagreement with the numerical truth audit. |
| `test_latent_membership_and_counts` | Require each match to come from a training reference with the true compound label. |
| `test_cli_uses_selected_run` | The figure sources and reported origins follow the selected benchmark run. |
| `test_recheck_measured_objects_and_wells` | Detect corruption after rebuilding one complete raw experiment from object files. |

## benchmarks/figures/tests/test_workflow_figures.py

| Named test | What it checks |
|---|---|
| `test_editable_objects_and_chart` | Reconcile the native Office chart and workbook with the deposited table. |
| `test_reject_ambiguous_results` | Prevent invalid evidence from being labelled as a measured figure. |
| `test_invalid_geometry_and_renderer` | Reject clipped shapes and unavailable optional rendering software. |

## benchmarks/public_full/tests/test_public_audit.py

| Named test | What it checks |
|---|---|
| `test_interval_preserves_guide_pairs` | A fixed difference has a degenerate interval, regardless of replicate imbalance. |
| `test_distances_use_eligible_addresses_and_check_neighbour_identity` | The closest reference sits at a repeated address and must be excluded. |
| `test_compare_checked_query_tables` | Reproduce strict totals, bootstrap bounds and CPU/GPU concordance. |
| `test_originals_rejects_another_manifest` | A changed list of files is detected before interpreting any result. |
| `test_end_to_end_nine_original_plates` | Recompute the entire audit from the archived runs and pinned inputs. |

## benchmarks/public_full/tests/test_workflow.py

| Named test | What it checks |
|---|---|
| `test_explicit_download_and_cached_inputs` | Check verified staging, upstream identity, cache reuse and corruption detection. |
| `test_scale_uses_only_reference_and_imputes` | Check that filtering, imputation and scaling depend only on reference measurements. |
| `test_ties_address_control_and_unseen` | Exercise tied neighbours, position exclusion, controls and unrepresented labels. |
| `test_actual_outer_fit_uses_other_plates_only` | Train a small native model and verify that all fitted rows come from other plates. |
| `test_report_plot_helpers_and_failures` | Exercise public report graphics, embedded downloads and incomplete-stage failures. |
| `test_command_entrypoints` | Dispatch named options through every public stage entry point. |
| `test_descriptive_pipeline_writes_actual_stages` | Run real descriptive CPATK methods on a small artificial well cohort. |
| `test_full_measured_pipeline` | Fit and verify every measured outer plate, run QC and build an offline report. |
| `test_collection_requires_matching_job_and_membership` | Accept a matching simulated scheduler receipt and reject a leaked test plate. |
| `test_independent_verification_rejects_incomplete_queries` | Reject incomplete per-query evidence before trusting saved summary tables. |

## benchmarks/published/tests/test_comparisons.py

| Named test | What it checks |
|---|---|
| `test_way_matrix_triangle_and_pearson` | Recover closed-form positive counts and retain cross-line negatives. |
| `test_way_rejects_duplicate_and_constant_profiles` | Reject repeated wells and rows for which Pearson correlation is undefined. |
| `test_way_reference_and_empty_notebook` | Read the saved display and require exactly two endpoints per published line. |
| `test_way_quantile_and_strict_threshold` | Count positive medians strictly above the cut-off and exclude unavailable positives. |
| `test_way_cli_and_pinned_checks` | Exercise CLI output and detect modification of a pinned source. |
| `test_guide_and_control_eligibility` | Keep exactly six-well guides and cutting controls while excluding ineligible labels. |
| `test_positive_rank_and_exact_ties` | Credit the single eligible same-address or different-address positive for each rule. |
| `test_pair_against_real_copairs` | Cross-check ranks and candidate counts using the real package with a small seeded null. |
| `test_three_plate_significance` | Combine raw pair probabilities, count a guide once and detect a duplicated plate pair. |
| `test_kalinin_cli_writes_all_four_outputs` | Exercise all CLI branches with two schemes, three lines and a controlled reference. |
| `test_archived_numeric_equality_and_differences` | Check group alignment, the archived entry point and the tolerance on raw probabilities. |

## benchmarks/tests/test_compounds.py

| Named test | What it checks |
|---|---|
| `test_well_eligibility_and_vehicle_transform` | Keep multi-compound classes, count physical vehicles and centre before aggregation. |
| `test_bbbc_join_requires_matching_dose` | Join labelled doses only, remove repeated image metadata and fail on a missing gold dose. |
| `test_lincs_selects_all_fifteen_plates_and_verifies_metadata` | Use all U2OS 24-hour plates, group by chemical connectivity and reject acquisition drift. |
| `test_query_ties_chance_no_positive_and_leakage` | Split closest ties, enforce disjoint addresses and reject a compound shared across folds. |
| `test_outer_holdout_excludes_query_from_scaling_and_encoder` | A held-out compound's extremes cannot change its training transforms or model diagnostics. |
| `test_compound_weighting_and_common_denominator` | Weight compounds equally and pair out treatments with a missing method score. |
| `test_cli_stage_reports_and_collection` | Run the real native model, render both reports and enforce final evidence checks. |
| `test_slurm_two_job_submission` | Check the two real script invocations, job receipt, CPU resource flags and offline option. |

## benchmarks/tests/test_manual.py

| Named test | What it checks |
|---|---|
| `test_parser_defaults_and_aliases` | Read the installed parser including its wrapper-specific backend and option descriptions. |
| `test_generated_catalogue_indexes_each_test_definition` | Produce a readable catalogue from a tiny checkout with a known regression. |
| `test_full_manual_reference_and_drift_detection` | Generate every command page, compare it to the release, then detect a stale page. |
| `test_portable_manual_rewrites_page_links_and_indexes_rows` | An offline reader can follow relative chapter links and search each option row. |

## benchmarks/tests/test_runner.py

| Named test | What it checks |
|---|---|
| `test_manifest_and_atomic_download` | Check pinned scopes, download, cache reuse and preservation on digest failure. |
| `test_execute_and_completion` | Run a real subprocess, skip completed work and retain a first interrupted attempt. |
| `test_dispatch_boundaries` | Check every subprocess uses the stage-specific interpreter and benchmark flags. |
| `test_cli_stages_and_report_prerequisites` | Check the all-stage graph, pure fetch mode and explicit missing-stage diagnostics. |
| `test_report_values_from_run` | Generate the HTML from small local records and preserve relative evidence links. |
| `test_shell_submission_graph` | Rehearse the eleven Dundee submissions without contacting Slurm or downloading data. |
| `test_slurm_spooled_script_uses_shared_checkout` | Slurm executes a copied job script from its spool while Python lives in the checkout. |
| `test_score_panel_from_matched_numerical_rows` | Reconstruct pooled credit and test a missing seed without altering static results. |

## benchmarks/tool_comparison/tests/test_comparison.py

| Named test | What it checks |
|---|---|
| `test_reference_only_scaling` | Check that changing a held-out value leaves the reference scales unchanged. |
| `test_masks_and_disjoint_plates` | Check both well position rules and reject overlap between test and reference plates. |
| `test_wrong_pair_mask` | Reject a missing external pair even when the number of pairs is correct. |
| `test_tie_ap_and_direction` | Check how ties and the rank of a second correct match affect retrieval scores. |
| `test_native_and_fold` | Check control exclusion, variable features and matches across plates. |
| `test_comparison_and_report` | Check both software implementations, the summary table and the HTML report. |
| `test_screen_integrity` | Reject duplicate identities and non-finite measurements. |
| `test_software_and_provenance` | Confirm version checks, code digests and the pinned input manifest. |
| `test_archive` | Verify byte identity and prevention of accidental overwrites. |
| `test_cli_diagnostics` | Test the command, staged output and failure receipt using a small comparison. |
| `test_rounding_can_create_a_tie` | Distinguish a unique nearest well from a tie introduced by rounding. |
| `test_mismatch_does_not_pass` | Detect a CPATK score that disagrees with the independent calculation. |

## benchmarks/tool_comparison/tests/test_verification.py

| Named test | What it checks |
|---|---|
| `test_sd_and_study_replay` | Confirm both checks detect a changed nearest well. |
| `test_verify_command` | Check the optional study archive and reject incomplete query tables. |
