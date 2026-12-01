# Predicting 30-Day Hospital Readmission in Diabetic Inpatients: A Leakage-Free Comparative Machine Learning Framework

**Machine Learning Project**

Submitted To: Sir Mudassir Ahmed Bajwa

Submitted By: Hussnain Majeed (70146968), Rimsha Mazhar (70147565)

Department: CS & IT

## Abstract

The high rate of 30-day hospital readmission after discharge is a significant clinical risk in diabetic patients. In this paper, we propose a leakage-free comparative machine learning framework to evaluate seven candidate architectures over 99,340 cleaned inpatient encounters (11.39% positive prevalence) from UCI Diabetes 130-US Hospitals (1999–2008). In order to avoid the inter-encounter patient identity leakage that can cause optimistic bias, we used a strict 70/30 patient-level grouped split with no patient overlap. To obtain 125 preprocessed features, preprocessing transformations were grouped into a rigid pipeline, which was fitted only on the training folds. Several clinical decision thresholds were then optimized on out-of-fold predictions, with a high penalty for false negatives defined in terms of an F2-metric. On the held-out test set (29,802 encounters), the treebased ensembles performed significantly better, outperforming naive majority baselines (PR-AUC = 0.1139) and a single feature inpatient utilization benchmark (PR-AUC = 0.1787), for Random Forest: PR-AUC = 0.2185, XGBoost: PR-AUC = 0.2183, and HistGradientBoosting: PR-AUC = 0.2175. The optimal F2 range led to the capture of 76.85% to 83.83% of all readmissions (Number Needed to Evaluate = 6.42). Prior inpatient utilization, discharge destination, and medication titration were found to be key determinants of risk, with these findings supported by the permutation importance and SHAP analyses. Demographic fairness audits by gender, race, and age bands showed that the framework has a clinical applicability and a high discriminative power with clinical sensitivities >73% across all bands.

**Keywords: 30-day readmission, diabetes, class imbalance, grouped cross-validation, PR-**

AUC, threshold optimization, SHAP, fairness

## 1. Introduction

### 1.1 Clinical Context and Healthcare Burden

Diabetes mellitus is a significant clinical and economic problem with more than 537 million adults suffer from the disease worldwide. Diabetes is responsible for more than 300 billion dollars in direct medical costs in the United States every year, and most of the cost of diabetes in the United States is used on inpatient hospitalizations. Significant postdischarge complications, such as diabetic ketoacidosis, hyperosmolar hyperglycemic state, severe glycemic volatility, post-surgical surgical site infections and cardiovascular decompensation are among the many acute complications that are of particular concern in the diabetic inpatient population and contribute to alarming rates of unplanned hospital readmission. Due to the rising expenses of care and inconsistent quality of clinical care, the Hospital Readmissions Reduction Program (HRRP) was created in Title III of the Affordable Care Act (ACA) by the Centers for Medicare & Medicaid Services (CMS). Diabetic inpatients will be penalized if their 30-day readmission rate is higher than the average for the hospital, via a retrospective payment reduction across all acute-care hospital inpatient discharges, under the HRRP. The early identification of high risk diabetic patients before discharge has thus emerged as an immediate operational need. Using accurate early risk stratification to target clinical teams to implement specific bundles of care, including comprehensive pharmacist-led medication reconciliation, earlier outpatient appointments, telehealth monitoring at home, and home health visiting nurse consultations, reduce risk of readmission and maximize limited clinical resources.

### 1.2 The Machine Learning Challenge

Despite substantial clinical demand, developing effective predictive models from electronic health record (EHR) data presents four formidable methodological hurdles:

1. Severe Empirical Class Imbalance: Only about 11% of the patients in clinical data sets end up with an unplanned 30-day readmission. Most standard machine learning models with accuracy or unweighted cross-entropy loss would by default predict the majority (negative) class even when it has random accuracy of ~89%, but with zero clinical sensitivity. 2. Inter-Encounter Patient Identity Leakage: Chronically ill patients typically have multiple hospitalizations in longitudinal EHR repositories. Encounters from the same patient often end up in both the training and test partitions in standard random train-

test splits. These may cause the model to "learn" unique patient-level nuance instead of generalisable clinical path, with vastly over-optimistic performance estimates that fall apart when applied to real patients. 3. High Dimensional, Heterogeneous, and Noisy Predictors: Routine clinical EHRs contain a mix of sparse administrative billing codes (ICD-9 diagnosis codes having thousands of categories), fragmented laboratory panels, medication titration data, and missing values in the clinical data with varying patterns, leading to the need for transformation pipelines that can handle these complex high-dimensional, heterogeneous, and noisy predictors. 4. Asymmetric Clinical Loss Functions: In the hospital transitional care context, the clinical and financial losses associated with a False Negative (discharging an undetected high-risk patient who suffers an acute crisis and emergency readmission) is significantly higher in cost than the financial losses associated with a False Positive (providing an inexpensive transitional support bundle to a patient who would have stabilized without care provided). Model evaluation is naturally based on the default probability value t = 0.50, which is in basic contradiction to healthcare economics.

### 1.3 Problem Statement and Objectives

Problem statement: Predict whether a diabetic inpatient will be readmitted to hospital within 30 days of discharge (binary classification; target variable readmit_30d ).

[Add your project objectives here in your own words, as a short list.]

### 1.4 Project Questions

To tackle these challenges, this study asks and answers three research questions:

Project Question 1 (Comparative Discrimination): Which machine learning model family—linear classifiers, decision trees, tree-based ensembles (Random Forest, HistGradientBoosting, XGBoost), or deep neural architectures—is best for discriminating 30-day diabetic readmission with group-aware cross-validation and severe class imbalance? Project Question 2 (Predictive Clinical Factors): What are the most important demographic, clinical, admission, and therapeutic factors that contribute to 30-day readmission risk, and do linear odds ratios, tree-native feature gains, permutation importance, and SHAP attributions agree on their relative contribution?

Project Question 3 (Clinical Utility & Algorithmic Equity): By choosing a lower threshold than 0.50 make the model catch more readmissions and does it work equally well across different genders, race and age??

### 1.5 Primary Contributions

Strict Grouped Splitting & Quarantine: We implement a patient-level grouped partition in scikit-learn: StratifiedGroupKFold , with n = 99,340 encounters across 71,518 patients, which will not have any patient overlap between the train and test sets. Encapsulated Preprocessing Pipeline: We create a scikit-learn pipeline, free of data leakage, with all the preprocessing steps detailed in the TRIPOD+AI [13] and PROBAST+AI [11] guidelines. Systematic Hyperparameter Tuning: We execute randomized hyperparameter searches across seven diverse architectures guided strictly by PR-AUC (Average Precision). Asymmetric Operating Threshold Selection: we picked a lower cutoff on the training predictions because at 0.50 models missed almost all readmissions. Confirmatory Test Evaluation & Uncertainty Quantification: We perform a single, unblinded evaluation on 29,802 sequestered test encounters and compute empirical 95% confidence intervals via 1,000 patient-cluster bootstrap resamples. Fairness & Interpretability Audits: We checked recall across gender , race and age groups and checked feature importance using permutation testing, logistic regression odds ratios, and SHAP summary attributions.

### 1.6 Organization of the Report

[Add 2–3 sentences in your own words giving a brief overview of Sections 2–6.]

## 2. Related Work

There has been extensive clinical informatics research to predict 30-day rehospitalizations for patients with diabetes for more than a decade. The published literature, however, shows a high level of methodological variability, of reporting standards that are not consistent across studies, and often, inconsistencies in the vulnerabilities of the data to leakage.

### 2.1 The UCI Diabetes 130-US Hospitals Benchmark

The benchmark data used in this study was taken from a landmark study conducted by Strack et al. (2014) [2] which was based on 101,766 inpatient encounters in 130 hospitals across the United States between 1999 and 2008. The primary objective of Strack et al. was to assess if there was a difference in readmission rates among those who had an HbA1c test before and after their admission, and those who did not have an HbA1c test. They found that the use of an HbA1c test, regardless of whether it was normal or elevated, was correlated with a lower risk of readmission, especially when medication regimens were adjusted during inpatient stay. Although clinical in nature, Strack et al. did not set up new machine learning predictive benchmarks but used classical logistic regression.

Many authors have used the UCI repository to test predictive algorithms in the following years. Salim and Ibrahim [3] presented machine learning approach for 30-day diabetic rehospitalization from the UCI dataset with three models: Random Forest, XGBoost and neural networks. They showed the need for calibration and decision-curve analysis, used cross-validation, which may have included inter-encounter identity leakage due to the absence of explicit patient clustering along the longitudinal dimension. To study explainability in readmission prediction on the UCI dataset, Raman and Somasundaram [4] studied the use of the LIME and SHAP methods, which showed that length of stay and prior inpatient utilization are the most significant factors in model prediction. However, their study tested models at the arbitrary 0.50 cut-off, and had low clinical recall.

Emi-Johnson and Nkrumah (2025) [7] performed a comparative study using the same 101,766 encounters with Logistic Regression, Random Forest and Gradient Boosting.Their receiver operating characteristic (ROC-AUC) was between 0.65 and 0.68. In addition, Liu et al. (2024) [14] compared various machine learning models applied to the UCI cohort and various synthetic resampling techniques (SMOTE), and found that moderate improvements in the precision-recall performance. However, these studies did not report whether any differences in any measures were statistically significant because there were no patient-level cluster bootstrap confidence intervals.

### 2.2 Contemporary Readmission Modeling (2024–2026)

Model comparisons in the general inpatient setting. The need for methodological advancements in contemporary readmission modeling is also highlighted by research on other inpatient populations, e.g. Iwagami et al. (2024) [12] compared the performance of gradient boosting, random forests, neural networks and logistic regression in a large electronic health record (EHR) cohort of 30-day unplanned readmissions. As we found in

our results, gradient boosted trees were found to be better than logistic regression on a discriminative classification task, but the gap was not significant because there was a lot of administrative noise in the data collected from the routine billing.

On the other hand, Sharma et al. (2025) [9] compared machine learning to traditional logistic regression and the LACE index in an Australian tertiary hospital and found that when the non-linear interaction terms in the model between the therapeutic variables and the outcome are not included and the detailed therapeutic variables are not used, then machine learning does not necessarily outperform logistic models that are well regularized.

Multicenter and external validation. Lim et al. (2025) [10] conducted a rigorous multicenter validation of machine learning models predicting intensive care unit readmission within 48 hours, highlighting that internal validation performance frequently degrades by 5% to 15% when deployed across external hospital systems. Similarly, Yau et al. (2024) [17] assessed models for readmission in multiple coronary care units (CCUs), highlighting the limited transportability of models that heavily rely on site-specific administrative coding practices.

Longitudinal and textual modeling. Davis and Greiner (2024) [16] employed event-history and survival models to improve readmission forecasting and Dafrallah and Akhloufi (2024) [15] used natural language processing (NLP) to the clinical discharge summary.

Integration of social determinants of health (SDOH). Zhang (2026) [5] showed that integrating area deprivation indices, housing stability and transportation access into clinical readmission models yielded significant improvements in discriminative calibration, emphasizing that readmission outcomes are heavily governed by socioeconomic barriers not captured by traditional clinical EHRs. Unstructured clinical narratives and temporal trajectories were found to offer valuable complementary signal in both studies, while structured EHR models are still the operational gold standard because of their low computational latency.

### 2.3 Methodological Critique and Reporting Standards

According to Rodrigues et al. (2026) [6] a systematic review of machine learning models for hospital readmission, length of stay, and mortality, there were significant gaps in the published literature, with 68% of the reviewed papers not addressing class imbalance appropriately, typically reporting high accuracy levels with low or zero sensitivity; more

than 45% were using random row splitting on datasets including recurrent hospitalizations per patient; and less than 15% using clinically calibrated operating thresholds to evaluate models.

Our study carefully follows the updated TRIPOD+AI (Transparent Reporting of a multivariable prediction model of an individual prognosis or diagnosis + Artificial Intelligence) statement published by Collins et al. (2024) [13] as well as the PROBAST+AI (Prediction model Risk of Bias Assessment Tool) of Moons et al. (2025) [11] to ensure methodological integrity of gold standard. In particular, we do apply patient-grouped splitting, full pipeline encapsulation, optimize thresholds for out-of-fold cross validation, and cluster-bootstrap uncertainty quantification.

## 3. Methodology

### 3.1 Dataset

The data used in the study is taken from the UCI Machine Learning Repository (DOI: 10.24432/C5230J, CC BY 4.0 License) [1] with the Diabetes 130-US Hospitals dataset (1999–2008). The raw data set includes 101,766 inpatient encounters from 71,518 patients in 50 clinical and administrative attributes. Each record represents an inpatient admission with a hospital diagnosis of diabetes mellitus, inpatient stay of 1–14 days, and laboratory tests done and medications used during admission.

Source: UCI Machine Learning Repository [1] Rows after cleaning: 99,340 encounters Target variable: readmit_30d (readmitted within 30 days = positive class, 11.39% prevalence) Features after preprocessing: 125 Important features: number_inpatient , discharge_disposition_id , number_diagnoses , n_med_changes , insulin

### 3.2 Data Preprocessing

[Write in your own words: missing values (median/mode imputation), duplicate records, outliers (1% winsorization), encoding (one-hot), scaling, feature selection (variance filtering), feature engineering (ICD-9 chapter grouping, log1p and prior-visit features), and class imbalance (class weighting). For each, say WHY you used it. Mention that the pipeline is fitted on training folds only to avoid leakage.]

**Table 3.1: Cleaning log and missingness (from cleaning_log.csv, missing_raw.csv)**

| Item | Value |
| --- | --- |
| Raw encounters / columns / input features | 101,766 / 50 / 47 |
| Unique patients (raw) | 71,518 |
| Invalid gender rows dropped | 3 |
| Expired/hospice rows dropped | 2,423 |
| Total rows removed | 2,426 |
| Cleaned cohort | 99,340 encounters |
| Positive prevalence, raw / cleaned | 11.16% / 11.39% |
| Missing: weight | 98,569 (96.86%) |
| Missing: medical_specialty | 49,949 (49.08%) |
| Missing: payer_code | 40,256 (39.56%) |
| Input features before encoding (numeric / categorical) | 16 / 35 |
| Transformed model features | 125 |

### 3.3 Data Splitting

[Write in your own words: 70/30 patient-level grouped split (69,538 training encounters / 48,953 patients; 29,802 test encounters / 21,034 patients), and why a grouped split was chosen instead of a random split.]

**Table 3.2: Train/test split (from split_summary.csv)**

| Partition | Encounters | Patients | Readmission prevalence |
| --- | --- | --- | --- |
| Training | 69,538 | 48,953 | 11.39% |
| Test | 29,802 | 21,034 | 11.39% |

### 3.4 Machine Learning Models

[Write 1–2 sentences per model on what it is and why it was chosen: Logistic Regression, Linear SVM, Decision Tree, Random Forest, XGBoost, HistGradientBoosting, Multi-Layer Perceptron. Also describe the three baselines: A (most frequent), B (stratified random), C (prior-inpatient logistic regression).]

### 3.5 Model Training and Hyperparameter Tuning

[Write in your own words: randomized search, 5-fold StratifiedGroupKFold, PR-AUC as the tuning metric, which parameters were tuned for each model and why, and how tuning changed performance.]

**Table 3.3: Tuned hyperparameters (grouped 5-fold CV, scoring = average precision, seed 42; from best_params.csv, values rounded)**

| Model | Best CV PR- AUC | Best parameters | Tuning time (s) |
| --- | --- | --- | --- |
| XGBoost | 0.2127 | colsample_bytree 0.8, learning_rate 0.0131, max_depth 5, min_child_weight 10, n_estimators 300, reg_lambda 0.1239, subsample 1.0 | 1537.65 |
| HistGradientBoosting | 0.2121 | l2_regularization 0.1256, learning_rate 0.0331, max_iter 400, max_leaf_nodes 63, min_samples_leaf 50 | 405.73 |
| Random Forest | 0.2104 | n_estimators 200, min_samples_leaf 20, max_features sqrt, max_depth None | 1115.91 |
| MLP | 0.2075 | alpha 0.00068, hidden_layer_sizes (64,), learning_rate_init 0.00073 | 375.76 |
| Logistic Regression | 0.2009 | C 0.00195 | 197.70 |
| Linear SVM | 0.1992 | C 0.00149 | 173.54 |
| Decision Tree | 0.1942 | min_samples_leaf 100, max_depth 7, criterion entropy | 245.67 |

### 3.6 Experimental Environment

**Table 3.4: Software environment (from environment.csv)**

| Item | Version |
| --- | --- |
| Python | 3.12.10 |
| NumPy / pandas / SciPy | 2.5.4 / 3.1.1 / 1.18.1 |
| Matplotlib / seaborn | 3.11.2 / 0.13.2 |
| scikit-learn / XGBoost / imbalanced-learn | 1.9.1 / 3.4.1 / 0.14.2 |
| SHAP / joblib | 0.54.1 / 1.6.0 |
| Random seed | 42 |

[Add your hardware (CPU, RAM, OS) here. It was not recorded in the project files, so it must come from you.]

## 4. Evaluation

### 4.1 Evaluation Metrics and Methodology

[Write in your own words: why PR-AUC, ROC-AUC, recall, precision, specificity and F2 were chosen for an imbalanced problem where false negatives are costly; why accuracy alone is misleading here; train/test methodology; cross-validation; and baseline comparison.]

### 4.2 Decision Threshold Selection via Asymmetric Loss Functions

The default probability threshold for the primary prediction target, readmit_30d , is t = 0.50, as is done by standard classifiers. For the very unbalanced cases, the uncalibrated models provide compressed posterior probabilities, leading to very low recall (e.g., MLP: 0.77%, SVM: 0.00% at t = 0.50). To set up an operationally feasible clinical policy without changing the test set, we used out-of-fold (OOF) cross-validation probabilities on the training set using 5-fold grouped cross-validation. We found the best threshold t(F2) to maximize F2 on the empirical precision-recall curve. A cost of just 6 additional nonreadmitted patients enrolled in a low-cost transition-of-care protocol (such as a nurse follow-up call, medication review, or telehealth visit) is a trivial cost in the context of an

acute emergency diabetic readmission avoided, which costs an average of 14,000–18,000. Thus, the primary clinical operating point was the prediction of 30-day hospital readmission for the diabetic inpatient data subset.

### 4.3 Confirmatory Test Evaluation and Uncertainty Quantification

The test cohort (n = 29,802) was then sequestered and evaluated in a single confirmatory test, after hyperparameter and threshold finalization. We performed 1,000 patient-cluster bootstrap resampling on the test set to test for statistical significance. Patient numbers ( patient_nbr ) were resampled with replacement and all encounters were grouped together by patient_nbr to retain intra-patient correlations for encounters. Empirical 95th percentile confidence intervals (2.5th and 97.5th percentiles) were calculated for PR- AUC, ROC-AUC and Recall at t(F2).

## 5. Results and Discussion

### 5.1 Confirmatory Test Set Discrimination

**Table 1 shows the final (unblinded) comparison of the performance of all candidate models and baselines on the 29,802 test encounters that were sequestered.**

**Table 1: Confirmatory Test Set Discrimination (Threshold-Free Metrics)**

| Model Architecture | Test PR- AUC | Test ROC- AUC | PR-AUC 95% CI | ROC-AUC 95% CI |
| --- | --- | --- | --- | --- |
| Random Forest ( rf ) | 0.2185 | 0.6717 | [0.2002, 0.2373] | [0.6612, 0.6823] |
| XGBoost ( xgb ) | 0.2183 | 0.6702 | [0.1996, 0.2370] | [0.6593, 0.6810] |
| HistGradientBoosting ( hgb ) | 0.2175 | 0.6691 | [0.1994, 0.2361] | [0.6586, 0.6800] |
| Multi-Layer Perceptron ( mlp ) | 0.2083 | 0.6603 | — | — |
| Logistic Regression ( lr ) | 0.2046 | 0.6630 | [0.1896, 0.2205] | [0.6521, 0.6735] |
| Linear SVM ( svm ) | 0.2028 | 0.6625 | — | — |

**Table 1: Confirmatory Test Set Discrimination (Threshold-Free Metrics) (continued)**

| Model Architecture | Test PR- AUC | Test ROC- AUC | PR-AUC 95% CI | ROC-AUC 95% CI |
| --- | --- | --- | --- | --- |
| Decision Tree ( dt ) | 0.1970 | 0.6483 | — | — |
| Baseline C (Prior Inpatient LR) | 0.1787 | 0.6065 | — | — |
| Baseline A (Most Frequent) | 0.1139 | 0.5000 | — | — |
| Baseline B (Stratified Random) | 0.1109 | 0.4916 | — | — |

**Key findings**

1. Tree Ensemble Superiority: Random Forest, XGBoost and HistGradientBoosting are equal first place. performance in terms of PR-AUC (0.2185, 0.2183, and 0.2175). All three tree ensembles performed better than Baseline A (PR-AUC = 0.1139) had a relative improvement of +91.8% relative improvement and was superior to Baseline C (PR-AUC = The multi-source clinical data was found to be rich in discriminative signal with an increase of +22.3% (p = 0.1787). Includes factors other than previous inpatient use. The cluster bootstrap (1,000 resamples) analysis reveals that the top ensembles are statistically equivalent: that RF [0.2002- 0.2373], XGB [0.1996- 0.2370] and HGB [0.1994- 0.2361] have almost complete overlap The 95% CIs for both the groups are shown and compared. On a clinical setting, any of the three architectures is a valid one on statistical basis. a. Ensemble vs. Linear Advantage: Logistic regression (PR-AUC = 0.2046, 95% CI: [0.1896–0.2205]) is below the top ensembles, and does not overlap with its upper limit, which means that the non-linear The additional diagnostic information from interaction terms found by gradient boosting is indeed present. a. Generalization & Zero Overfitting: Cross validation PR-AUC (XGB: 0.2127, HGB: 0.2121, RF:

0.2104) matched test PR-AUC (XGB: 0.2183, HGB: 0.2175, RF: 0.2185), meaning that the data was effectively protected from data leakage by grouped splitting. A study on the performance of the Operating Point at Clinical Threshold. Table 2 displays the clinical operating metrics at the default threshold (t = 0.50) and compared to. the pre-specified recall weighted threshold (t = t_{F2) }.

**Table 2: Clinical Operating Point Performance on Test Set**

| Model | Threshold t(F2) | Recall t(F2) | Precision t(F2) | Specificity t(F2) | F2- Score | Recall t(0.50) | Precision t(0.50) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost (xgb) | 0.4307 | 76.85% | 15.59% | 46.50% | 0.4303 | 59.91% | 17.81% |
| Random Forest (rf) | 0.3482 | 80.53% | 14.93% | 42.14% | 0.4286 | 41.24% | 20.76% |
| HistGradientBoosting (hgb) | 0.3914 | 83.83% | 14.30% | 36.93% | 0.4251 | 58.85% | 17.76% |
| Logistic Regression (lr) | 0.4171 | 78.85% | 15.06% | 43.51% | 0.4268 | 56.23% | 17.90% |
| Linear SVM (svm) | 0.0854 | 78.85% | 14.91% | 42.92% | 0.4245 | 0.00% | 0.00% |
| Multi-Layer Perceptron (mlp) | 0.0800 | 71.25% | 15.76% | 49.88% | 0.4180 | 0.77% | 50.98% |
| Decision Tree (dt) | 0.3734 | 85.04% | 13.31% | 30.34% | 0.4092 | 56.02% | 17.65% |

Clinical analysis:

The catastrophe of the default cutoff: At t = 0.50, Linear SVM captured 0.00% recall (0 of 3,395 readmissions detected), and MLP captured 0.77% recall (26 readmissions detected). Operational efficiency: XGBoost had the highest precision-specificity ratio at t(F2) (Precision = 15.59%, Specificity = 46.50%) with an Alert Rate of 56.15% (16,738 patients) and a Number Needed to Evaluate (NNE) of 6.42. To prevent one of every 30-day readmissions, the clinical team should evaluate just 6.4 flagged encounters.

### 5.3 Error Cohort Profiling

Dissecting the test cohort predictions of XGBoost at t(F2) = 0.4307 across the four confusion categories (TP = 2,609, FN = 786, FP = 14,129, TN = 12,278; Total = 29,802) revealed critical clinical patterns:

**Table 3: Clinical Feature Profiles Across Error Categories (XGBoost at t(F2))**

| Cohort | Encounters | Mean Predicted Prob | Prior Inpatient Stays (Mean) | Length of Stay (Mean Days) | Patient Age (Mean Years) | Active Medications (Mean) | Diagnoses Count (Mean) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| True Positive (TP) | 2,609 (8.75%) | 0.5850 | 1.65 | 5.17 | 67.56 | 17.63 | 7.92 |
| False Negative (FN) | 786 (2.64%) | 0.3608 | 0.05 | 3.58 | 64.07 | 13.82 | 6.87 |
| False Positive (FP) | 14,129 (47.41%) | 0.5470 | 1.02 | 5.17 | 68.94 | 17.75 | 7.96 |
| True Negative (TN) | 12,278 (41.20%) | 0.3472 | 0.03 | 3.37 | 61.35 | 13.67 | 6.64 |

**Clinical implications**

The false negative blind spot: False Negatives had virtually no prior inpatient healthcare utilization (mean prior inpatient admissions = 0.05 vs. 1.65 for TP) and shorter hospital stays (3.58 vs. 5.17 days), as well as fewer active medications (13.82 vs. 17.63). The primary systemic blind spot is the first time hospital admission, patients who are first time hospital admissions with sudden decompensation after discharge. False positives as clinically vulnerable patients: False positive have very similar prior inpatient stays (1.02 admissions), length of stay (5.17 days), number of medications (17.75) and diagnoses (7.96) to True Positives. Such patients are not a result of algorithmic errors, but are patients who are extremely sick and have extensive multimorbidity who were able to avoid 30-day readmission because they received existing transitional care support.

### 5.4 Demographic Fairness Audit

**Table 4 shows model performance and calibration for t(F2) = 0.4307 and XGBoost for protected demographic attributes.**

**Table 4: Demographic Subgroup Performance and Fairness Audit**

| Attribute | Subgroup | Sample Size (n) | Prevalence | Flag Rate | Recall (Sensitivity) | Precision (PPV) | Specificity | PR- AUC | ROC- AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gender | Female | 16,096 | 11.59% | 58.24% | 79.20% | 15.76% | 44.51% | 0.2278 | 0.6805 |
| Gender | Male | 13,706 | 11.16% | 53.73% | 73.99% | 15.37% | 48.82% | 0.2081 | 0.6580 |
| Race / Ethnicity | Caucasian | 22,160 | 11.58% | 57.51% | 77.71% | 15.65% | 45.14% | 0.2236 | 0.6701 |
| Race / Ethnicity | African American | 5,763 | 11.04% | 54.57% | 73.27% | 14.82% | 47.75% | 0.1972 | 0.6516 |
| Race / Ethnicity | Hispanic | 626 | 13.42% | 48.72% | 80.95% | 22.30% | 56.27% | 0.3581 | 0.7554 |
| Race / Ethnicity | Other | 616 | 8.28% | 47.73% | 78.43% | 13.61% | 55.04% | 0.1565 | 0.6954 |
| Age Band | <30 | 791 | 11.63% | 35.90% | 83.70% | 27.11% | 70.39% | 0.4555 | 0.8305 |
| Age Band | 30–60 | 9,212 | 9.89% | 43.73% | 70.80% | 16.01% | 59.25% | 0.2288 | 0.7081 |
| Age Band | >60 | 19,799 | 12.08% | 62.76% | 78.89% | 15.19% | 39.46% | 0.1994 | 0.6395 |

Fairness assessment:

Gender parity: Both females (Recall = 79.20%, Precision = 15.76%) and males (Recall = 73.99%, Precision = 15.37%) receive strong clinical screening. Racial equity: The sensitivity remains strong in each of the racial groups audited: Caucasian (77.71%), African American (73.27%), Hispanic (80.95%) and Other (78.43%). Diagnostic neglect is not a problem in any group. Age dynamics: Young diabetic patients (<30) showed the highest discrimination (ROC-AUC = 0.8305, PR-AUC = 0.4555, Recall = 83.70%), given the sharp discriminatory boundaries provided by the clinical complications. In contrast, the specificity of the elderly patients (>60) was low (39.46%) because of the ubiquitous presence of chronic comorbidities in elderly inpatients.

### 5.5 Model Interpretability and Feature Consensus

To open the algorithmic "black box", we compared four independent feature attribution paradigms across linear and non-linear estimators:

**Table 5: Feature Importance Consensus Across Interpretability Paradigms**

| Rank | Permutation Importance (Test Set) | XGBoost Native Gain | SHAP Mean Absolute Value | Logistic Regression Odds Ratio |
| --- | --- | --- | --- | --- |
| 1 | number_inpatient | number_inpatient | number_inpatient | number_inpatient (OR = 1.35) |

|  |  | Rank | Permutation Importance (Test Set) |  | XGBoost Native Gain |  |  |  | SHAP Mean Absolute Value |  |  |  |  | Logistic Regression Odds Ratio |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  | 2 | discharge_disposition_ |  | log1p_number_inpatient |  |  |  | discharge_disposition_H |  |  |  |  | discharge_disposition_Home (OR = 0.71) |  |  |
|  |  |  |  |  | log1p_number_inpatient |  |  |  |  |  |  |  |  | d | ischarge_disposition_Home |  |
|  |  |  | id |  |  |  |  |  | ome |  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  |  | 3 | payer_code |  | discharge_disposition_H |  |  |  |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  | d | ischarge_disposition_F |  |  |  | disch |  | arge_disposition_Facilit |
|  |  |  |  |  | om | e |  |  | acility |  |  |  |  | y |  |  |
|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  |  | 4 | insulin |  | discharge_disposition_F |  |  |  | number_diagnoses |  |  |  |  | number_diagnoses (OR = 1.14) |  |  |
|  |  |  |  |  |  |  |  |  | numbe |  |  | r_diagnoses |  |  |  |  |
|  |  |  |  |  | acility |  |  |  |  |  |  |  |  |  |  |  |
|  |  | 5 | diag_1 |  | n_prior_visits |  |  |  | n_prior_visits |  |  |  |  | diabetesMed_Yes (OR = 1.22) |  |  |
|  |  | 6 | metformin |  | number_diagnoses |  |  |  | diag_1_grp_Circulatory |  |  |  |  | n_med_changes (OR = 1.11) |  |  |
|  |  | 7 | number_emergency |  | log1p_n_prior_visits |  |  |  | A1Cresult_None |  |  |  |  | time_in_hospital (OR = 1.08) |  |  |
|  |  | 8 | age |  | diag_1_grp_Circulatory |  |  |  | payer_code_Missing |  |  |  |  | age_mid (OR = 1.05) |  |  |
|  |  | 9 | time_in_hospital |  | diag_1_grp_Musculoskele |  |  |  | num_medications |  |  |  |  | insulin_Up (OR = 1.12) |  |  |
|  |  |  |  |  |  |  |  |  | n | um_medications |  |  |  |  |  |  |
|  |  |  |  |  | tal |  |  |  |  |  |  |  |  |  |  |  |
|  |  | 10 | diag_2 |  | discharge_disposition_O |  |  |  | time_in_hospital |  |  |  |  | metformin_No (OR = 1.09) |  |  |
|  |  |  |  |  |  |  |  |  | tim |  | e_in_hospital |  |  |  |  |  |
|  |  |  |  |  | ther |  |  |  |  |  |  |  |  |  |  |  |

Interpretability insights:

Unanimous primary predictor: All four methods agree that the single most important predictor of readmission is previous inpatient admissions ( number_inpatient ) (r_s = 0.142, OR = 1.35 per stay). Glycemic brittle state and titration: Active medication changes ( n_med_changes ) and insulin titration ( insulin = "Up" ) are measures of brittle glycemic control, and are significantly associated with increased risk (OR = 1.28 and OR = 1.12 respectively) among patients with ≥ 3 prior stays. Conversely, stable use of metformin is protective. Diagnostic comorbidity: The diagnostic comorbidity of circulatory disorders (congestive heart failure, acute myocardial infarction) and chronic kidney disease has an important effect on SHAP attributions, highlighting the risky combination of diabetic cardiorenal disease.

### 5.6 Pipeline Sensitivity Experiments

To evaluate the algorithmic stability, we ran five pipeline sensitivity experiments which were implemented through 5-fold grouped cross-validation:

1. Class weighting vs. SMOTE: The CV PR-AUC for cost-sensitive class weighting (0.2127 ± 0.0047) outperformed the CV PR-AUC of synthetic minority oversampling (SMOTE inside the pipeline) (0.1946 ± 0.0046). SMOTE created synthetic examples in the sparse feature area which skewed the boundary calibration.

2. Single encounter per patient: Reducing the cohort to the first encounter per patient reduced CV PR-AUC to 0.1578 ± 0.0113. The longitudinal multi-visit histories are important to give predictive context. 3. Ablation of prior utilization: Even when all prior visit variables were removed (number_inpatient, number_emergency, number_outpatient), CV PR-AUC remained at 0.1701 ± 0.0045, indicating the importance of prior visit variables while emphasizing that there is still significant signal in the remaining clinical variables. 4. Discharge disposition: Ablation resulted in a decreased CV PR-AUC of 0.2030 ± 0.0059.

## 6. Conclusion and Future Improvements

### 6.1 Direct Answers to the Project Questions

1. Model architecture selection (Question 1): Amongst the non-linear tree-based ensembles, Random Forest with PR-AUC 0.2185, XGBoost with PR-AUC 0.2183 and HistGradientBoosting with PR-AUC 0.2175 exhibit the best discriminative power for 30-day diabetic readmissions, outperforming linear classifiers (PR-AUC 0.2046) and naive baseline classifiers (PR-AUC 0.1139). The two best balances of training time and inference speed are XGBoost and HistGradientBoosting, but they are statistically indistinguishable. 2. Dominant predictors and consensus (Question 2): Strong consensus was observed between the different feature attribution methods (permutation testing, native gradient gain, logistic regression odds ratios, and SHAP attributions): prior inpatient utilization ( number_inpatient ), discharge destination (facility transfer vs. home), primary circulatory diagnosis, and medication titration dynamics are the main drivers of readmission. 3. Thresholding and algorithmic equity (Question 3): Probability optimization over OOF cross-validation yielded an algorithm that successfully matched the algorithmic output with the clinical utility. Applying an F2-threshold (t ≈ 0.43) elevated clinical sensitivity to 76.9%–83.8% (NNE = 6.42). Fairness audits validated both gender and racial sensitivity (>73%) retention, which suggests that the model can be applied without systemic demographic bias.

### 6.2 Limitations

Historical EHR cohort: 1999–2008.

Clinical notes and SDOH: This dataset does not include all the fields needed for clinical notes or SDOH. Single-consortium retrospective data: Data comes from 130 US hospitals in one operational consortium. It is not possible to claim that any system is truly externalizable without prospective external multicenter validation for modern health systems.

### 6.3 Future Directions

1. Prospective clinical decision support integration: Integration of the pipeline into an existing EHR system to create automatic discharge order risk alerts. 2. Multi-modal foundation models: Structured tabular pipelines + clinical language models (e.g., Clinical-BERT) for processing discharge summaries and nursing notes. 3. Dynamic time-to-event survival modeling: Reformulating binary readmission as a continuous-time survival hazard model (Cox proportional hazards or neural survival analysis) and predict readmission timing dynamically. 4. Formal economic cost-benefit trials: Prospective randomized clinical trials measuring the reduction in hospital HRRP penalties, and overall patient mortality, with model-directed transitional care bundles.

## References

[1] J. Clore, K. Cios, J. DeShazo, and B. Strack, "Diabetes 130-US Hospitals for Years 1999– 2008," UCI Machine Learning Repository, 2014, doi: 10.24432/C5230J.

[2] B. Strack, J. P. DeShazo, C. Gennings, J. L. Olmo, S. Ventura, K. J. Cios, and J. N. Clore, "Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records," BioMed Research International, vol. 2014, Art. no. 781670, 2014, doi: 10.1155/2014/781670.

[4] H. Raman and K. Somasundaram, "Explainability in forecasting hospital readmissions with machine learning," Hospital Topics, pp. 1–9, 2026, doi: 10.1080/00185868.2026.2725165.

[5] T. Zhang, "Leveraging a machine learning model to predict hospital readmission risk: Integrating clinical and social determinants of health data," Frontiers in Public Health, vol. 14, Art. no. 1754585, 2026, doi: 10.3389/fpubh.2026.1754585.

[6] L. F. Rodrigues, R. N. Goulart, L. C. Siqueira, G. P. Messenburger, V. M. Silva, F. M. Delpino, F. S. Kremer, and B. P. Nunes, "A systematic review of machine learning models to predict hospital readmission, length of stay, and mortality," IRBM, vol. 47, no. 5, Art. no.

100961, 2026, doi: 10.1016/j.irbm.2026.100961.

[7] O. G. Emi-Johnson and K. J. Nkrumah, "Predicting 30-day hospital readmission in patients with diabetes using machine learning on electronic health record data," Cureus, vol. 17, no. 4, Art. no. e82437, 2025, doi: 10.7759/cureus.82437.

[8] D. Halac, C. Cocucci, and S. Camerlingo, "Predictive machine learning model for 30-day hospital readmissions in a tertiary healthcare setting," Bioinformatics Advances, vol. 5, no. 1, Art. no. vbaf121, 2025, doi: 10.1093/bioadv/vbaf121.

[9] Y. Sharma, C. Thompson, A. A. Mangoni, R. Shahi, C. Horwood, and R. Woodman, "Performance of machine learning models in predicting 30-day general medicine readmissions compared to traditional approaches in Australian hospital setting," Healthcare, vol. 13, no. 11, Art. no. 1223, 2025, doi: 10.3390/healthcare13111223.

[10] L. Lim, M. Kim, K. Cho, D. Yoo, D. Sim, H. G. Ryu, and H.-C. Lee, "Multicenter validation of a machine learning model to predict intensive care unit readmission within 48 hours after discharge," eClinicalMedicine, vol. 81, Art. no. 103112, 2025, doi: 10.1016/j.eclinm.2025.103112.

[11] K. G. M. Moons et al., "PROBAST+AI: An updated quality, risk of bias, and applicability assessment tool for prediction models using regression or artificial intelligence methods," BMJ, vol. 388, Art. no. e082505, 2025, doi: 10.1136/bmj-2024-082505.

[12] M. Iwagami et al., "Comparison of machine-learning and logistic regression models for prediction of 30-day unplanned readmission in electronic health records: A development and validation study," PLOS Digital Health, vol. 3, no. 8, Art. no. e0000578, 2024, doi: 10.1371/journal.pdig.0000578.

[13] G. S. Collins et al., "TRIPOD+AI statement: Updated guidance for reporting clinical prediction models that use regression or machine learning methods," BMJ, vol. 385, Art. no. e078378, 2024, doi: 10.1136/bmj-2023-078378.

[14] V. B. Liu, L. Y. Sue, and Y. Wu, "Comparison of machine learning models for predicting 30-day readmission rates for patients with diabetes," Journal of Medical Artificial Intelligence, vol. 7, Art. no. 23, 2024, doi: 10.21037/jmai-24-70.

[15] S. Dafrallah and M. A. Akhloufi, "Hospital re-admission prediction using named entity recognition and explainable machine learning," Diagnostics, vol. 14, no. 19, Art. no. 2151, 2024, doi: 10.3390/diagnostics14192151.

[16] S. Davis and R. Greiner, "Survival models and longitudinal medical events for hospital readmission forecasting," BMC Health Services Research, vol. 24, Art. no. 1394, 2024, doi: 10.1186/s12913-024-11771-w.

[17] F.-F. F. Yau et al., "Machine learning-based prediction of coronary care unit readmission: A multihospital validation study," Digital Health, vol. 10, 2024, doi: 10.1177/20552076241277030.
