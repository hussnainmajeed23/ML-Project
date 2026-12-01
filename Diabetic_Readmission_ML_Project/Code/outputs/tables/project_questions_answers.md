# Project Questions, Limitations, and Future Work

## Q1. Can patient and hospital-stay information predict 30-day readmission?

The results show useful but modest discrimination over the no-skill baselines. Random Forest had test PR-AUC **0.2185** and ROC-AUC **0.6717**, compared with the majority baseline's PR-AUC **0.1139** and ROC-AUC **0.5000**. The bootstrap 95% intervals for Random Forest were PR-AUC **[0.2002, 0.2373]** and ROC-AUC **[0.6612, 0.6823]**. The PR-AUC baseline is close to the positive-class prevalence, as expected for a no-skill ranking. These results support prediction above baseline, but they do not establish clinical usefulness without calibration, decision analysis, and external validation.

## Q2. Which model gives the best balance of recall, precision, and PR-AUC?

Model selection used grouped training CV PR-AUC; tuned XGBoost ranked first with mean CV PR-AUC **0.2127**. On the held-out test set, Random Forest's default-threshold PR-AUC was **0.2185**, while XGBoost's was **0.2183**; their bootstrap PR-AUC intervals overlap, so the small point-estimate difference is not strong evidence of a clear winner. At the XGBoost F2 threshold **0.4307**, recall was **0.7685** and precision was **0.1559**. That operating point catches more readmissions at the cost of more false alerts; threshold choice depends on local follow-up capacity and the relative costs of missed cases and alerts.

## Q3. Which features matter, and are they clinically meaningful?

Across raw-column permutation importance, XGBoost native importance, and SHAP, the shared top-10 feature set is **number_inpatient**. Raw permutation importance places prior inpatient use and discharge disposition at the top; native and SHAP rankings also highlight diagnosis burden, total prior visits, and discharge categories. These patterns are clinically plausible because recent utilization can reflect ongoing illness burden, while discharge destination can reflect care needs and transition complexity. The tuned XGBoost test results were PR-AUC **0.2183** and ROC-AUC **0.6702**; the feature rankings describe how this model makes predictions and indicate association, not causation.

## Limitations

1. The dataset comes from a single US source and covers hospital encounters from 1999–2008, limiting relevance to current practice and other health systems.
2. Readmission outcomes are captured within the dataset's care network; readmissions elsewhere may be missed.
3. Discrimination is modest: the best test ROC-AUC was 0.6717 and PR-AUC was 0.2185.
4. Several fields have substantial missingness, including payer and medical specialty; missingness patterns may vary across hospitals.
5. The data lacks social determinants, detailed longitudinal laboratory values, clinical notes, and post-discharge care information.
6. The binary label treats both `>30` and `NO` as negative, and may not reflect readmissions outside the recorded system.
7. Results rely on one patient-grouped train/test split; bootstrap intervals quantify test-sample uncertainty but do not replace external validation.
8. The calibrated Linear SVM uses internal row-based calibration folds, which are not patient-grouped.
9. Race, gender, and age subgroup results are descriptive; they do not establish fairness or rule out bias, especially for smaller groups.
10. No external validation, prospective evaluation, or clinical deployment was conducted.

## Future Improvements

1. Validate the pipeline on recent data from multiple health systems, including hospitals in Pakistan.
2. Add richer longitudinal clinical data, actual laboratory measurements, medication timelines, and clinical notes where appropriate.
3. Evaluate cost-sensitive learning, decision curves, and utility with clinicians and care teams.
4. Improve probability calibration and assess calibration across patient subgroups.
5. Compare additional tabular deep-learning methods only after establishing strong external validation and compute baselines.
6. Develop an explainable workflow that supports clinician review without presenting predictions as causal conclusions.
7. Test prospective and real-time deployment only after safety, privacy, workflow, and monitoring studies.
8. Reassess performance and subgroup differences under local validation and changing clinical practice.
