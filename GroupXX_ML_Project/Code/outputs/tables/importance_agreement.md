# Top-10 importance agreement

- Permutation top 10: ['number_inpatient', 'discharge_disposition_id', 'payer_code', 'insulin', 'diag_1', 'metformin', 'number_emergency', 'age', 'time_in_hospital', 'diag_2']
- XGBoost native top 10: ['number_inpatient', 'log1p_number_inpatient', 'discharge_disposition_id_Home', 'discharge_disposition_id_Facility/transfer', 'n_prior_visits', 'number_diagnoses', 'log1p_n_prior_visits', 'diag_1_grp_Circulatory', 'diag_1_grp_Musculoskeletal', 'discharge_disposition_id_Other']
- SHAP top 10: ['number_inpatient', 'discharge_disposition_id_Home', 'discharge_disposition_id_Facility/transfer', 'number_diagnoses', 'n_prior_visits', 'diag_1_grp_Circulatory', 'A1Cresult_None', 'payer_code_Missing', 'num_medications', 'time_in_hospital']

- permutation_native: ['number_inpatient']
- permutation_shap: ['number_inpatient', 'time_in_hospital']
- native_shap: ['diag_1_grp_Circulatory', 'discharge_disposition_id_Facility/transfer', 'discharge_disposition_id_Home', 'n_prior_visits', 'number_diagnoses', 'number_inpatient']
- all_three: ['number_inpatient']
