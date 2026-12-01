# Final Traceability Report

## Progress ledger

Latest recorded status for each completed project step:

| Step | Status | Result |
|---:|---|---|
| 00 | PASS | Environment and scaffolding initialized |
| 01 | PASS | Dataset acquired, validated and provenance documented |
| 02 | PASS | Data loading, schema audit, dictionary, and statistics verified |
| 03 | PASS | Cleaned dataset verified: 99340 rows, prevalence: 11.39% |
| 04 | PASS | Group split verified: 69538 train, 29802 test, 0 patient overlap |
| 05 | PASS | EDA completed on df_train with 13 figures and zero test leakage |
| 06 | PASS | Pipeline verified: 125 features, zero leakage, robust to unseen categories |
| 07 | PASS | Baselines verified: Majority acc=0.8861, PR-AUC=0.1139 |
| 08 | PASS | 7 models verified: Top PR-AUC (hgb)=0.2107 |
| 09 | PASS | Top model: xgb (Tuned PR-AUC=0.2127) |
| 10 | PASS | Thresholds optimized: xgb t_f2=0.431 (Recall=0.755) |
| 11 | PASS | Test evaluation verified: Top model=rf (PR-AUC=0.2185, ROC-AUC=0.6717) |
| 12 | PASS | Error & Subgroup Analysis verified: XGB Recall=76.85% (NNE=6.42, 9 subgroups audited) |
| 13 | PASS | Feature interpretation completed: permutation, native, odds ratios, and SHAP |
| 14 | PASS | Grouped-CV sensitivity experiments completed with SMOTE inside pipeline |
| 15 | PASS | Project questions, evidence-based limitations, and future work completed |
| 16 | PASS | Report fact sheet, outline, verified references, figures, and tables completed |
| 17 | PASS | 15-slide presentation and demo script completed; representative visual review passed |
| 18 | PASS | Final reproducibility, leakage, traceability, and ZIP audit |

## Verification checks

### Step 00

- **PASS** `python_version >= 3.10` — Python version is 3.12.10
- **PASS** `libraries_import` — All required packages import successfully
- **PASS** `sklearn_version >= 1.4` — scikit-learn version is 1.9.1
- **PASS** `environment_csv_saved` — Saved to C:\Users\PTCL\Desktop\ML Project\Code\outputs\tables\environment.csv
- **PASS** `all_folders_exist` — Checked 9 directories
- **PASS** `notebook_has_16_headers` — Found 17 markdown headers in ML_Project.ipynb

### Step 01

- **PASS** `diabetic_data_exists_and_gt_10mb` — diabetic_data.csv size is 18.27 MB
- **PASS** `ids_mapping_exists_and_non_empty` — IDS_mapping.csv size is 2547 bytes
- **PASS** `diabetic_data_shape` — Shape is (101766, 50) (expected 101766, 50)
- **PASS** `diabetic_data_required_columns` — Required columns present: ['encounter_id', 'patient_nbr', 'readmitted', 'age', 'diag_1', 'insulin']
- **PASS** `ids_mapping_readable` — IDS_mapping has 67 rows and 2 columns
- **PASS** `dataset_information_txt` — Dataset_Information.txt exists and contains UCI URL
- **PASS** `links_txt` — Links.txt exists and contains UCI URL

### Step 02

- **PASS** `raw_data_shape_101766_50` — Loaded shape: (101766, 50)
- **PASS** `na_handling_integrity` — Raw '?' count: 0, A1Cresult 'None' count: 84748, A1Cresult NaNs: 0
- **PASS** `encounter_id_unique_and_no_row_duplicates` — Duplicate encounter_ids: 0, Full-row duplicates: 0
- **PASS** `all_9_required_tables_exist` — Found 9/9 tables (Missing: [])
- **PASS** `dtypes_table_covers_all_50_columns` — dtypes.csv has 50 rows
- **PASS** `notebook_sec2_has_3_interpretations` — Found 5 interpretation cells in Section 2

### Step 03

- **PASS** `cleaned_csv_exists` — File: C:\Users\PTCL\Desktop\ML Project\Code\outputs\data\cleaned.csv
- **PASS** `cleaning_log_exists` — File: C:\Users\PTCL\Desktop\ML Project\Code\outputs\tables\cleaning_log.csv
- **PASS** `target_binary_prevalence_between_8_and_15` — Target values: {np.int64(0), np.int64(1)}, prevalence: 11.39%
- **PASS** `excluded_features_and_invalid_values_absent` — Invalid gender == 0: True, weight dropped: True, encounter_id dropped: True, raw readmitted dropped: True
- **PASS** `patient_nbr_present_and_no_zero_variance_cols` — patient_nbr present: True, single-value cols: []
- **PASS** `row_count_and_cleaning_log_entries` — Cleaned row count: 99340 (expected 95000-101766), cleaning log entries: 8

### Step 04

- **PASS** `split_files_exist` — train.csv, test.csv, split_summary.csv exist
- **PASS** `zero_patient_overlap` — Patient overlap count: 0 (Train: 48953, Test: 21034)
- **PASS** `test_row_share_30_pct_pm_1_5` — Test share: 0.3000 (Train: 69538, Test: 29802, Total: 99340)
- **PASS** `stratification_prevalence_diff_lt_1pct` — Train prev: 11.39%, Test prev: 11.39%, Diff: 0.0038%
- **PASS** `target_and_patient_nbr_absent_from_X` — patient_nbr absent: True, target absent: True, raw target absent: True

### Step 05

- **PASS** `at_least_12_figures_exist` — Found 13 figures: ['05_01_missing.png', '05_02_encounters_per_patient.png', '05_03_target_distribution.png', '05_04_numeric_histograms.png', '05_05_outlier_boxplots.png', '05_06_numeric_by_target.png', '05_07_correlation_heatmap.png', '05_08_readmit_by_demographics.png', '05_09_readmit_by_clinical.png', '05_10_readmit_by_admission.png', '05_11_readmit_by_diagnosis.png', '05_12_readmit_by_prior_visits.png', '05_13_cramers_v.png']
- **PASS** `required_core_figures_exist` — Core figures verified: ['05_03_target_distribution.png', '05_04_numeric_histograms.png', '05_05_outlier_boxplots.png', '05_07_correlation_heatmap.png']
- **PASS** `figure_cells_followed_by_interpretation` — 13/13 figure cells followed by '**Interpretation**'
- **PASS** `no_test_set_references_in_section_5` — Zero references to X_test, y_test, or df_test in Section 5
- **PASS** `eda_tables_generated` — outliers_iqr.csv, correlation_matrix.csv, and cramers_v.csv exist

### Step 06

- **PASS** `feature_list_csv_exists` — File: C:\Users\PTCL\Desktop\ML Project\Code\outputs\tables\feature_list.csv
- **PASS** `icd9_group_unit_tests` — 250.83->Diabetes, 428->Circulatory, V57->Other, 786->Respiratory, NaN->Missing
- **PASS** `train_test_same_columns_no_nan_inf` — Columns identical: True (125 cols), Train NaN/Inf: 0/0, Test NaN/Inf: 0/0
- **PASS** `target_and_group_key_absent_from_model_inputs` — patient_nbr absent: True, target absent: True
- **PASS** `scaler_leakage_test_fitted_only_on_train` — Fitted mean: 4.366994, Train expected: 4.366994, Total (leakage) mean: 4.369348 (Diff: 0.002354)
- **PASS** `unknown_category_robustness_test` — Transformed row with unseen categories: shape=(1, 125)

### Step 07

- **PASS** `baseline_cv_csv_exists` — File: C:\Users\PTCL\Desktop\ML Project\Code\outputs\tables\baseline_cv.csv
- **PASS** `baseline_table_has_required_metrics_and_rows` — Rows: 3, Metrics: ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC_AUC', 'PR_AUC']
- **PASS** `majority_baseline_accuracy_and_recall` — Majority Accuracy: 0.8861 (expected ~0.8861), Recall: 0.0
- **PASS** `baseline_roc_auc_and_pr_auc_values` — ROC-AUC: 0.5000 (expected ~0.50), PR-AUC: 0.1139 (expected ~0.1139)

### Step 08

- **PASS** `default_cv_csv_exists` — File: C:\Users\PTCL\Desktop\ML Project\Code\outputs\tables\default_cv.csv
- **PASS** `default_cv_has_7_models_and_metrics` — Models: 7, Columns: ['model', 'fit_time_mean', 'fit_time_std', 'total_time_sec', 'pr_auc_mean', 'pr_auc_std']
- **PASS** `every_model_wrapped_in_pipeline_with_preprocessor` — Checked 7 pipelines
- **PASS** `scale_pos_weight_computed_from_y_train` — XGB scale_pos_weight: 7.7812 (expected 7.7812)
- **PASS** `all_models_mean_pr_auc_ge_baseline_minus_0_01` — Min model PR-AUC: 0.1191 >= threshold: 0.1039 (Baseline: 0.1139)

### Step 09

- **PASS** `all_7_best_models_cached` — Missing: []
- **PASS** `all_7_models_reload_and_predict` — Reload errors: []
- **PASS** `default_vs_tuned_cv_has_7_rows_and_cols` — Exists: True, Rows: 7, Cols: ['model', 'default_pr_auc', 'tuned_pr_auc', 'pr_auc_diff', 'pct_improvement']
- **PASS** `best_params_has_7_rows` — Exists: True, Rows: 7
- **PASS** `tuning_results_non_empty` — Exists: True, Rows: 87
- **PASS** `figure_09_tuning_effect_exists_and_valid` — Exists: True, Size: 90058 bytes
- **PASS** `tuned_pr_auc_not_degraded_beyond_0_005` — Degraded models: None

### Step 10

- **PASS** `thresholds_csv_exists_and_has_7_rows` — Exists: True, Rows: 7
- **PASS** `thresholds_csv_has_required_columns` — Columns present: ['model', 't_default', 'recall_default', 'precision_default', 'f1_default', 'f2_default', 'specificity_default', 't_f1', 'recall_f1', 'precision_f1', 'f1_f1', 'f2_f1', 't_f2', 'recall_f2', 'precision_f2', 'f1_f2', 'f2_f2', 'roc_auc', 'pr_auc']
- **PASS** `thresholds_in_valid_range` — t_f1 range: [0.126, 0.589], t_f2 range: [0.080, 0.431]
- **PASS** `oof_recall_f2_ge_f1` — Recalls F2: [0.7549, 0.8147, 0.7985, 0.8249, 0.7824, 0.7861, 0.8082] vs F1: [0.4669, 0.4597, 0.4499, 0.43, 0.5036, 0.4936, 0.3873]
- **PASS** `figure_10_threshold_curves_exists_and_valid` — Exists: True, Size: 343996 bytes
- **PASS** `zero_test_leakage_test_results_uncreated` — test_results.csv exists: False (Must be False until Step 11)

### Step 11

- **PASS** `test_results_has_required_columns` — Exists: True, Required cols present: True
- **PASS** `test_results_contains_at_least_10_models` — Unique models (10): ['baseline_a', 'baseline_b', 'baseline_c', 'xgb', 'hgb', 'rf', 'mlp', 'lr', 'svm', 'dt']
- **PASS** `confusion_counts_sum_to_test_size` — Expected 29802, Min sum: 29802, Max sum: 29802
- **PASS** `majority_baseline_recall_zero` — Majority recall: [0.0]
- **PASS** `at_least_one_model_beats_baseline_pr_auc_plus_0_02` — Max ML PR-AUC: 0.2185 >= 0.1339 (Baseline: 0.1139)
- **PASS** `test_results_ci_has_bootstrap_confidence_intervals` — Exists: True, Rows: 4, Columns: ['model', 'pr_auc_mean', 'pr_auc_ci_lower', 'pr_auc_ci_upper', 'roc_auc_mean', 'roc_auc_ci_lower', 'roc_auc_ci_upper', 'recall_f2_mean', 'recall_f2_ci_lower', 'recall_f2_ci_upper', 't_f2', 'n_resamples']
- **PASS** `all_4_required_figures_exist_and_valid` — Figures: ['11_model_comparison_bar.png (83760 bytes)', '11_confusion_matrices.png (273420 bytes)', '11_roc_curves.png (211944 bytes)', '11_pr_curves.png (173737 bytes)']

### Step 12

- **PASS** `error_analysis_csv_exists` — Exists: True, Cohorts: 4
- **PASS** `error_counts_match_step_11_confusion_matrix` — TP: 2609 vs 2609, FP: 14129 vs 14129, FN: 786 vs 786, TN: 12278 vs 12278 (Total: 29802)
- **PASS** `subgroup_table_covers_attributes_and_min_samples_ge_30` — Attributes present: {'gender', 'race', 'age_band'}, Min subgroup sample: 616
- **PASS** `all_3_step_12_figures_exist_and_valid` — Figures: ['12_01_error_distributions.png (217805 bytes)', '12_02_predicted_probabilities.png (203545 bytes)', '12_03_subgroup_fairness.png (116134 bytes)']

### Step 13

- **PASS** `permutation_table_has_one_row_per_raw_feature` — Rows: 44, raw input features: 44
- **PASS** `permutation_top15_plot_exists` — Plot size: 85682 bytes
- **PASS** `logistic_odds_ratios_are_finite` — Rows: 125, all odds ratios finite: True
- **PASS** `shap_plots_or_documented_fallback` — SHAP plots complete: True; fallback documented: False
- **PASS** `top10_agreement_report_exists` — File: importance_agreement.md
- **PASS** `notebook_figures_interpreted_and_causality_stated` — Figures: 6, followed by interpretations: 6, causality caveat: True

### Step 14

- **PASS** `sensitivity_table_has_cv_mean_std_for_variants` — Rows: 5, required variants: ['all_encounters_class_weight', 'all_encounters_smote', 'one_encounter_per_patient', 'without_discharge_group', 'without_prior_visit_features']
- **PASS** `smote_is_asserted_inside_imblearn_pipeline` — SMOTE is a pipeline step and runtime asserts the imblearn Pipeline type
- **PASS** `sensitivity_interpretation_exists` — File: sensitivity_interpretation.md

### Step 15

- **PASS** `q1_has_at_least_two_test_table_numbers` — Matched test_results.csv values: [0.1139, 0.2185, 0.5, 0.6717]
- **PASS** `q2_has_at_least_two_test_table_numbers` — Matched test_results.csv values: [0.1559, 0.2183, 0.2185, 0.4307, 0.7685]
- **PASS** `q3_has_at_least_two_test_table_numbers` — Matched test_results.csv values: [0.2183, 0.6702]
- **PASS** `at_least_8_limitations_and_6_future_items` — Limitations: 10, future items: 8
- **PASS** `notebook_section_15_renders_answers_and_interpretation` — Section 15 cells: 4

### Step 16

- **PASS** `report_fact_sheet_exists_and_source_tagged` — C:\Users\PTCL\Desktop\ML Project\Report\report_fact_sheet.md
- **PASS** `fact_sheet_10_values_match_source_tables` — 10 independently checked values from saved artifacts
- **PASS** `outline_has_nine_headings_and_word_targets` — Title, Abstract, Introduction, Related Work, Methodology, Evaluation, Results, Conclusion/Future Improvements, References
- **PASS** `references_verified_and_required_citations_present` — 17 references; 4 from 2026
- **PASS** `no_report_drafted_paragraphs_over_three_sentences` — all non-outline Markdown paragraphs are at most three sentences
- **PASS** `report_search_log_figures_tables_and_ready_results_table_exist` — numbered figures/tables and Word/LaTeX-ready results table

### Step 17

- **PASS** `presentation_file_exists` — C:\Users\PTCL\Desktop\ML Project\Presentation\ML_Project_Presentation.pptx
- **PASS** `exactly_15_slides` — Slides: 15
- **PASS** `every_slide_has_title_and_3_to_5_speaker_notes` — 15 slide titles and speaker notes checked
- **PASS** `bullet_limits_met` — At most 5 bullets per slide; each bullet at most 90 characters
- **PASS** `embedded_presentation_images_exist` — 4 embedded figure images; all contain image data
- **PASS** `demo_script_has_order_timings_and_25_viva_questions` — Questions: 25
- **PASS** `visual_check_or_documented_fallback` — LibreOffice PDF export plus rendered slide previews 1, 9, and 15; see presentation_render_review.md

### Step 18

- **PASS** `step18_handoff_files_exist` — requirements.txt, README.md, Links.txt, Dataset_Information.txt, run_all.py
- **PASS** `requirements_match_installed_library_versions` — Pinned packages: 15
- **PASS** `dataset_file_hashes_match_provenance` — SHA-256 hashes of both included source CSVs
- **PASS** `cached_clean_notebook_execution_has_no_errors` — nbconvert executed all code cells with FORCE_RETRAIN=False
- **PASS** `static_leakage_audit_passes` — fit-on-test hits=[]; patient_nbr excluded=True; EDA train-only=True; selection train-only=True
- **PASS** `brief_traceability_artifacts_present_and_report_supplied_or_flagged` — missing=[]; report PDF present=True; student write flag=False
- **PASS** `forced_rebuild_test_predictions_match_cached_within_1e6` — maximum absolute prediction delta=3.3306690738754696e-16; headline metric delta=0.0
- **PASS** `progress_ledger_covers_steps_00_through_17` — latest status map={0: 'PASS', 1: 'PASS', 2: 'PASS', 3: 'PASS', 4: 'PASS', 5: 'PASS', 6: 'PASS', 7: 'PASS', 8: 'PASS', 9: 'PASS', 10: 'PASS', 11: 'PASS', 12: 'PASS', 13: 'PASS', 14: 'PASS', 15: 'PASS', 16: 'PASS', 17: 'PASS', 18: 'PASS'}
- **PASS** `submission_zip_opens_has_required_tree_and_under_100mb` — GroupXX_ML_Project.zip; 45.39 MiB

## Brief traceability

| Brief area | Project artifact | Status |
|---|---|---|
| Topic, target, objectives and questions | `Code/ML_Project.ipynb` Section 1 | Present |
| Dataset and provenance | `Dataset/Dataset_Information.txt`, `Links.txt` | Present |
| Data loading and understanding | Notebook Section 2 | Present |
| EDA | Notebook Section 5 and `Code/outputs/figures/` | Present |
| Preprocessing and leakage controls | `Code/Python_Files/features.py`, Step 6 verification | Present |
| Patient-grouped split | Notebook Section 4, `split_summary.csv` | Present |
| Baselines and seven candidate models | Steps 7–8 outputs | Present |
| Hyperparameter tuning | Step 9 `best_params.csv` | Present |
| Evaluation and model comparison | Step 11 tables and figures | Present |
| Feature interpretation | Step 13 importance and SHAP artifacts | Present |
| Project questions and limitations | Step 15 `project_questions_answers.md` | Present |
| Reproducibility | `requirements.txt`, `README.md`, caches, seeds, `run_all.py` | Present |
| ZIP packaging | Group-named archive with Code, Dataset, Report and Presentation trees | Present after Step 18 check |
| Report and references | Revised `Report/ML_Project_Report.pdf`, separate Turnitin report, fact sheet, outline and verified references | Present; student reviews final details |
| Academic integrity | Guide rules, revised manuscript and `Report/REPORT_STATUS.md` | Student verifies citations and follows submission rules |
| Presentation and demo | `Presentation/ML_Project_Presentation.pptx`, `demo_script.md` | Present |
## Deviations and environment notes

- LibreOffice converted the Step 17 deck to PDF. PowerPoint's slide export produced 1280 x 720 previews of slides 1, 9, and 15; visual review found no visible clipping. See `Code/outputs/verification/visual_check/`.
- The revised manuscript and Turnitin similarity report were supplied as separate PDFs in `Report/`.
- `GroupXX` remains the archive prefix until the student sets their actual group name.
- Add the shareable Google Drive presentation/video URL to `Links.txt` before submission.

## Student to-dos

- Review the revised report PDF, confirm the assigned group name and citations, and follow instructor directions for the separate Turnitin report.
- Review the 17 verified references and add more relevant scholarly sources if the brief requires them; retain at least 15 total and at least 3 from 2026 where available.
- Set the actual group name and rebuild the ZIP.
- Add the Google Drive presentation/video link to `Links.txt`.
- Rehearse the demo and ensure you can explain each notebook section and model choice.
- Check that similarity is below 10% and cite all sources.
