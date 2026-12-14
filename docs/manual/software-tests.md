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
| `test_infer_metadata_columns_detects_metadata` | infer metadata columns detects metadata |
| `test_infer_feature_columns_detects_numeric_features` | infer feature columns detects numeric features |
| `test_split_metadata_and_features_returns_expected_shapes` | split metadata and features returns expected shapes |
| `test_column_inventory_has_all_columns` | column inventory has all columns |
| `test_validate_columns_present_raises_for_missing` | validate columns present raises for missing |
| `test_parse_column_list_handles_multiple_separators` | parse column list handles multiple separators |
| `test_feature_matrix_summary` | feature matrix summary |
| `test_feature_qc_identifies_constant_feature` | feature qc identifies constant feature |
| `test_select_features_by_qc_removes_missing_and_constant` | select features by qc removes missing and constant |
| `test_sample_qc_and_flags` | sample qc and flags |
| `test_robust_z_score_centres_values` | robust z score centres values |
| `test_flag_profile_outliers_adds_columns` | flag profile outliers adds columns |
| `test_qc_summary` | qc summary |
| `test_impute_features_median` | impute features median |
| `test_impute_features_knn` | impute features knn |
| `test_scale_features_robust` | scale features robust |
| `test_remove_correlated_features` | remove correlated features |
| `test_aggregate_profiles` | aggregate profiles |
| `test_preprocess_profiles_returns_expected_outputs` | preprocess profiles returns expected outputs |
| `test_pairwise_distance_matrix` | pairwise distance matrix |
| `test_nearest_neighbours` | nearest neighbours |
| `test_neighbour_class_summary` | neighbour class summary |
| `test_kmeans_clustering` | kmeans clustering |
| `test_agglomerative_clustering` | agglomerative clustering |
| `test_dbscan_clustering` | dbscan clustering |
| `test_silhouette_summary` | silhouette summary |
| `test_cluster_summary` | cluster summary |
| `test_pca` | pca |
| `test_umap_or_pca_returns_two_columns` | umap or pca returns two columns |
| `test_centroid_moa` | centroid moa |
| `test_centroid_scores` | centroid scores |
| `test_knn_moa` | knn moa |
| `test_moa_prediction_summary` | moa prediction summary |
| `test_io_tsv_parquet_excel` | io tsv parquet excel |
| `test_sanitise_sheet_name` | sanitise sheet name |
| `test_html_table` | html table |
| `test_list_supported_tables` | list supported tables |
| `test_inspection_file_and_directory` | inspection file and directory |
| `test_static_plotting_functions` | static plotting functions |
| `test_interactive_plotting_function` | interactive plotting function |
| `test_html_report` | html report |
| `test_ai_status` | ai status |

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

## tests/test_integration_diagnostics.py

| Named test | What it checks |
|---|---|
| `test_batch_module_does_not_expose_test_prefixed_helpers` | Production helpers should not be discovered as unittest test cases. |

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

## tests/test_profile_methods.py

| Named test | What it checks |
|---|---|
| `test_normalise_well_name` | normalise well name |
| `test_add_plate_position_columns` | add plate position columns |
| `test_summarise_plate_metric` | summarise plate metric |
| `test_summarise_layout_axis` | summarise layout axis |
| `test_run_plate_layout_diagnostics` | run plate layout diagnostics |
| `test_replicate_correlations` | replicate correlations |
| `test_neighbour_sets` | neighbour sets |
| `test_bootstrap_neighbour_stability` | bootstrap neighbour stability |
| `test_consensus_clustering` | consensus clustering |
| `test_permutation_test_cluster_structure` | permutation test cluster structure |
| `test_bootstrap_cluster_stability` | bootstrap cluster stability |
| `test_batch_centroid_distances` | batch centroid distances |
| `test_pc_metadata_association` | pc metadata association |
| `test_batch_prediction` | batch prediction |
| `test_build_classifier_supported_models` | build classifier supported models |
| `test_cross_validate_classifier` | cross validate classifier |
| `test_train_predict_classifier` | train predict classifier |
| `test_compare_moa_models` | compare moa models |
| `test_permutation_feature_importance` | permutation feature importance |
| `test_group_feature_importance_by_family` | group feature importance by family |
| `test_shap_importance_status` | shap importance status |
| `test_clipn_backend_missing` | clipn backend missing |
| `test_align_dataset_features` | align dataset features |
| `test_clipn_config_roundtrip` | clipn config roundtrip |
| `test_run_clipn_adapter_without_backend` | run clipn adapter without backend |
| `test_publication_plot_helpers` | publication plot helpers |
| `test_interactive_heatmap` | interactive heatmap |
| `test_richer_html_report` | richer html report |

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
