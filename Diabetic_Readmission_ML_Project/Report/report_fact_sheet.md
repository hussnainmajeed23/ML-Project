# Report Fact Sheet

Use these verified project facts when drafting the report. Each quantitative row names its source artifact; values should be copied from the cited table rather than retyped from memory.

## Dataset and cohort

| Fact | Value | Source file |
|---|---|---|
| Raw encounters | 101766 | Code/outputs/tables/dataset_overview.csv |
| Raw columns | 50 | Code/outputs/tables/dataset_overview.csv |
| Raw input features | 47 | Code/outputs/tables/dataset_overview.csv |
| Unique patients | 71518 | Code/outputs/tables/dataset_overview.csv |
| Raw positive encounters | 11357 | Code/outputs/tables/dataset_overview.csv |
| Raw positive prevalence | 11.16% | Code/outputs/tables/dataset_overview.csv |
| Dataset period / source / DOI / license | 1999–2008; UCI Diabetes 130-US Hospitals; 10.24432/C5230J; CC BY 4.0 | Dataset/Dataset_Information.txt; Dataset citation in Report/references_verified.csv |

## Cleaning, missingness, and split

| Fact | Value | Source file |
|---|---|---|
| Cleaned cohort rows | 99340 | Code/outputs/tables/cleaning_log.csv |
| Rows removed | 2426 | Code/outputs/tables/cleaning_log.csv; Code/outputs/tables/dataset_overview.csv |
| Invalid gender rows dropped | 3 | Code/outputs/tables/cleaning_log.csv |
| Expired/hospice rows dropped | 2423 | Code/outputs/tables/cleaning_log.csv |
| Positive readmission prevalence after cleaning | 11.39% | Code/outputs/tables/split_summary.csv |
| Training encounters / patients / prevalence | 69,538 / 48,953 / 11.39% | Code/outputs/tables/split_summary.csv |
| Test encounters / patients / prevalence | 29,802 / 21,034 / 11.39% | Code/outputs/tables/split_summary.csv |
| Missingness: medical_specialty | 49,949 (49.08%) | Code/outputs/tables/missing_raw.csv |
| Missingness: payer_code | 40,256 (39.56%) | Code/outputs/tables/missing_raw.csv |
| Missingness: weight | 98,569 (96.86%) | Code/outputs/tables/missing_raw.csv |

## Preprocessing and models

| Fact | Value | Source file |
|---|---|---|
| Transformed model features | 125 | Code/outputs/verification/step_06.json |
| Numeric / categorical input features before encoding | 16 / 35 | Code/outputs/tables/feature_list.csv |
| Tuning procedure | Grouped 5-fold CV; scoring=average_precision; seed 42 | Code/Python_Files/models.py; Code/outputs/tables/best_params.csv |
| Tuned model parameters (all candidates) | See table below | Code/outputs/tables/best_params.csv |

| Model | Best CV PR-AUC | Best parameters | Tuning seconds | Source file |
|---|---|---|---|---|
| xgb | 0.2127 | {'colsample_bytree': 0.8, 'learning_rate': np.float64(0.013118424770919554), 'max_depth': 5, 'min_child_weight': 10, 'n_estimators': 300, 'reg_lambda': np.float64(0.1238513729886093), 'subsample': 1.0} | 1537.65 | Code/outputs/tables/best_params.csv |
| hgb | 0.2121 | {'l2_regularization': np.float64(0.12563152773938666), 'learning_rate': np.float64(0.03313073862781126), 'max_iter': 400, 'max_leaf_nodes': 63, 'min_samples_leaf': 50} | 405.73 | Code/outputs/tables/best_params.csv |
| rf | 0.2104 | {'n_estimators': 200, 'min_samples_leaf': 20, 'max_features': 'sqrt', 'max_depth': None} | 1115.91 | Code/outputs/tables/best_params.csv |
| mlp | 0.2075 | {'alpha': np.float64(0.0006838478430964041), 'hidden_layer_sizes': (64,), 'learning_rate_init': np.float64(0.0007309539835912913)} | 375.76 | Code/outputs/tables/best_params.csv |
| lr | 0.2009 | {'C': np.float64(0.0019517224641449498)} | 197.70 | Code/outputs/tables/best_params.csv |
| svm | 0.1992 | {'estimator__C': np.float64(0.0014936568554617625)} | 173.54 | Code/outputs/tables/best_params.csv |
| dt | 0.1942 | {'min_samples_leaf': 100, 'max_depth': 7, 'criterion': 'entropy'} | 245.67 | Code/outputs/tables/best_params.csv |

## Test results and uncertainty

| Model | Test PR-AUC | Test ROC-AUC | Source file |
|---|---|---|---|
| Random Forest | 0.2185 | 0.6717 | Code/outputs/tables/test_results_table_a.csv |
| XGBoost | 0.2183 | 0.6702 | Code/outputs/tables/test_results_table_a.csv |
| HistGradientBoosting | 0.2175 | 0.6691 | Code/outputs/tables/test_results_table_a.csv |
| Multi-Layer Perceptron | 0.2083 | 0.6603 | Code/outputs/tables/test_results_table_a.csv |
| Logistic Regression | 0.2046 | 0.6630 | Code/outputs/tables/test_results_table_a.csv |
| Linear SVM | 0.2028 | 0.6625 | Code/outputs/tables/test_results_table_a.csv |
| Decision Tree | 0.1970 | 0.6483 | Code/outputs/tables/test_results_table_a.csv |
| Baseline C (Prior Inpatient LR) | 0.1787 | 0.6065 | Code/outputs/tables/test_results_table_a.csv |
| Baseline A (Most Frequent) | 0.1139 | 0.5000 | Code/outputs/tables/test_results_table_a.csv |
| Baseline B (Stratified Random) | 0.1109 | 0.4916 | Code/outputs/tables/test_results_table_a.csv |

| Model | PR-AUC 95% CI | ROC-AUC 95% CI | Recall at F2 threshold (95% CI) | F2 threshold | Source file |
|---|---|---|---|---|---|
| xgb | [0.1996, 0.2370] | [0.6593, 0.6810] | 0.7686 [0.7535, 0.7832] | 0.4307 | Code/outputs/tables/test_results_ci.csv |
| hgb | [0.1994, 0.2361] | [0.6586, 0.6800] | 0.8382 [0.8258, 0.8510] | 0.3914 | Code/outputs/tables/test_results_ci.csv |
| rf | [0.2002, 0.2373] | [0.6612, 0.6823] | 0.8054 [0.7919, 0.8199] | 0.3482 | Code/outputs/tables/test_results_ci.csv |
| lr | [0.1896, 0.2205] | [0.6521, 0.6735] | 0.7886 [0.7735, 0.8022] | 0.4171 | Code/outputs/tables/test_results_ci.csv |

The selected XGBoost F2 operating point and the Random Forest default operating point are in `Code/outputs/tables/test_results.csv`; cite threshold, precision/recall, and confusion counts only from those rows.

## Interpretation and sensitivity

| Ranking | Top features | Source file |
|---|---|---|
| Raw-column permutation | number_inpatient, discharge_disposition_id, payer_code, insulin, diag_1, metformin, number_emergency, age, time_in_hospital, diag_2 | Code/outputs/tables/permutation_importance.csv |
| XGBoost native | number_inpatient, log1p_number_inpatient, discharge_disposition_id_Home, discharge_disposition_id_Facility/transfer, n_prior_visits, number_diagnoses, log1p_n_prior_visits, diag_1_grp_Circulatory, diag_1_grp_Musculoskeletal, discharge_disposition_id_Other | Code/outputs/tables/native_importance.csv |
| SHAP mean absolute | number_inpatient, discharge_disposition_id_Home, discharge_disposition_id_Facility/transfer, number_diagnoses, n_prior_visits, diag_1_grp_Circulatory, A1Cresult_None, payer_code_Missing, num_medications, time_in_hospital | Code/outputs/tables/shap_summary.csv |

| Sensitivity variant | CV PR-AUC mean | CV PR-AUC std | Source file |
|---|---|---|---|
| all_encounters_class_weight | 0.2127 | 0.0047 | Code/outputs/tables/sensitivity.csv |
| all_encounters_smote | 0.1946 | 0.0046 | Code/outputs/tables/sensitivity.csv |
| one_encounter_per_patient | 0.1578 | 0.0113 | Code/outputs/tables/sensitivity.csv |
| without_discharge_group | 0.2030 | 0.0059 | Code/outputs/tables/sensitivity.csv |
| without_prior_visit_features | 0.1701 | 0.0045 | Code/outputs/tables/sensitivity.csv |

## Runtime and environment

| Fact | Value | Source file |
|---|---|---|
| python version | 3.12.10 | Code/outputs/tables/environment.csv |
| numpy version | 2.5.4 | Code/outputs/tables/environment.csv |
| pandas version | 3.1.1 | Code/outputs/tables/environment.csv |
| matplotlib version | 3.11.2 | Code/outputs/tables/environment.csv |
| seaborn version | 0.13.2 | Code/outputs/tables/environment.csv |
| scipy version | 1.18.1 | Code/outputs/tables/environment.csv |
| sklearn version | 1.9.1 | Code/outputs/tables/environment.csv |
| xgboost version | 3.4.1 | Code/outputs/tables/environment.csv |
| imblearn version | 0.14.2 | Code/outputs/tables/environment.csv |
| SHAP version | 0.54.1 | Code/outputs/tables/environment.csv |
| joblib version | 1.6.0 | Code/outputs/tables/environment.csv |
| jupyter version | installed | Code/outputs/tables/environment.csv |
| nbformat version | 5.11.1 | Code/outputs/tables/environment.csv |
| nbconvert version | 7.17.2 | Code/outputs/tables/environment.csv |
| pptx version | 1.0.2 | Code/outputs/tables/environment.csv |
| Per-model tuning runtime | Recorded per model in the tuning-parameter table above | Code/outputs/tables/best_params.csv |
| End-to-end wall-clock runtime | Not recorded in the available run artifacts | No project-wide runtime artifact was generated |
| Random seed | 42 | Code/Python_Files/config.py |

## Figures and tables to insert

Use `Report/figures/figure_index.csv` and `Report/tables/table_index.csv` to map the numbered copies to their source artifacts. The primary results table is `Report/tables/results_table.md`.

The student writes the report prose; this fact sheet provides evidence and source locations only.
