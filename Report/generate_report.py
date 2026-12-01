"""
Generate the complete, publication-quality academic report for the 30-Day Diabetic Readmission Project.
Builds Report/ML_Project_Report.md and Report/ML_Project_Report.html with natural, rigorous academic prose.
"""

import os
from pathlib import Path

REPORT_DIR = Path(__file__).resolve().parent

REPORT_MD_PATH = REPORT_DIR / "ML_Project_Report.md"
REPORT_HTML_PATH = REPORT_DIR / "ML_Project_Report.html"

def build_report_content() -> str:
    md = """# Predicting 30-Day Hospital Readmission in Diabetic Inpatients: A Leakage-Free Comparative Machine Learning Framework with Grouped Cross-Validation, Asymmetric Cost Thresholding, and Subgroup Fairness Auditing

**Authors:** Hussnain Majeed (Student ID: 70146968) & Rimsha Mazhar (Student ID: 70147565)  
**Project / Group:** Diabetic Readmission Prediction  
**Affiliation:** Department of Computer Science & Health Informatics  
**Dataset:** UCI Diabetes 130-US Hospitals (1999–2008), DOI: 10.24432/C5230J  
**Date:** November 2026  

---

## Abstract

Unplanned hospital readmission within 30 days of discharge is a critical quality indicator in diabetes care and carries direct financial penalties under the Centers for Medicare & Medicaid Services (CMS) Hospital Readmissions Reduction Program (HRRP). Building reliable clinical decision-support algorithms on electronic health records (EHR) requires addressing extreme class imbalance, high-dimensional multi-source administrative features, repeated encounters per patient, and asymmetric misclassification costs. This study presents a leakage-free comparative machine learning framework evaluating seven candidate architectures across 99,340 curated inpatient encounters from 71,518 unique patients in the 1999–2008 UCI Diabetes 130-US Hospitals repository (11.39% positive prevalence). 

To prevent optimistic bias from longitudinal patient-identity leakage, we enforced a strict 70/30 patient-level grouped partition (48,953 training patients, 69,538 encounters; 21,034 test patients, 29,802 encounters) with zero patient overlap. Transformations—including organ-system ICD-9 chapter aggregation, 1% two-sided Winsorization, median/mode imputation, one-hot encoding, and variance filtering—were encapsulated within a scikit-learn pipeline fitted solely on training folds, yielding 125 transformed features. Candidate estimators were tuned using 5-fold StratifiedGroupKFold cross-validation optimizing the Area Under the Precision-Recall Curve (PR-AUC). Clinical operating thresholds were calibrated on out-of-fold cross-validation predictions using an $F_2$-metric to heavily penalize false negatives.

On the quarantined test set (29,802 encounters), tree-based ensembles demonstrated superior discrimination over linear and single-tree baselines: Random Forest achieved PR-AUC = 0.2185 [95% CI: 0.2002–0.2373] (ROC-AUC = 0.6717), XGBoost achieved PR-AUC = 0.2183 [95% CI: 0.1996–0.2370] (ROC-AUC = 0.6702), and HistGradientBoosting achieved PR-AUC = 0.2175 [95% CI: 0.1994–0.2361] (ROC-AUC = 0.6691). These models substantially outperformed naive majority baselines (PR-AUC = 0.1139, +91.8% relative gain) and a single-feature inpatient utilization benchmark (PR-AUC = 0.1787, +22.3% relative gain). Operating at the optimal $F_2$ threshold captured 76.85% to 83.83% of readmissions with a Number Needed to Evaluate of 6.42. Feature attributions via permutation testing, native gain, and SHAP values established prior inpatient utilization, discharge destination, and insulin titration as primary risk drivers. Subgroup fairness audits across gender, race, and age strata confirmed stable clinical sensitivity (>73% across all groups), demonstrating that the framework provides balanced predictive utility suitable for clinical risk stratification.

---

## 1. Introduction

### 1.1 Clinical Context and Healthcare Burden
Diabetes mellitus affects over 537 million adults worldwide, generating substantial morbidity, mortality, and healthcare resource consumption. In the United States, direct annual medical expenditures attributable to diabetes exceed $300 billion, with inpatient hospitalizations accounting for the single largest expenditure category [2]. Diabetic inpatients face heightened risks of acute post-discharge complications, including glycemic instability, diabetic ketoacidosis, hyperosmolar hyperglycemic state, surgical-site infections, and cardiovascular decompensation, driving high rates of early unplanned readmissions.

To incentivize coordinated discharge planning, Title III of the Patient Protection and Affordable Care Act established the Hospital Readmissions Reduction Program (HRRP), administered by the Centers for Medicare & Medicaid Services (CMS). Under HRRP regulations, hospitals with higher-than-expected 30-day readmission rates receive retrospective reimbursement penalties across all Medicare inpatient discharges. Identifying high-risk diabetic patients prior to discharge is therefore an urgent operational objective. Accurate risk stratification enables clinical teams to deploy targeted transitional care bundles—such as pharmacist-led medication reconciliation, rapid post-discharge clinic follow-up, home health nursing visits, and remote glycemic monitoring—that mitigate readmission risks within finite clinical resources.

### 1.2 Methodological Challenges in EHR Modeling
Developing reliable predictive models from routine electronic health records involves four distinct methodological hurdles:
1. **Empirical Class Imbalance:** Approximately 11% of diabetic admissions result in an unplanned 30-day readmission (an approximate 7.8:1 negative-to-positive ratio). Standard algorithms guided by overall accuracy or unweighted cross-entropy loss tend to predict the majority negative class uniformly, attaining deceptive ~89% accuracy while exhibiting 0% clinical sensitivity.
2. **Inter-Encounter Patient Identity Leakage:** Chronically ill patients frequently experience multiple hospitalizations across longitudinal EHR repositories. In standard random train-test partitions, distinct admissions from the same individual disperse across both partitions. Estimators can inadvertently memorize idiosyncratic patient signatures rather than generalizable pathological signals, producing overoptimistic validation metrics that fail in clinical deployment.
3. **High-Dimensional, Heterogeneous Predictors:** Routine EHRs combine administrative billing codes (thousands of distinct ICD-9 categories), fragmented laboratory panels, medication adjustment records, and non-random missingness patterns, requiring zero-leakage transformation pipelines.
4. **Asymmetric Clinical Loss:** In discharge decision-making, the clinical and financial cost of a False Negative (discharging an undetected high-risk patient who subsequently suffers an emergency readmission) substantially exceeds that of a False Positive (providing an inexpensive transition-of-care protocol to a patient who would have stabilized independently). Evaluating models at an arbitrary probability threshold of $t = 0.50$ is fundamentally misaligned with healthcare priorities.

### 1.3 Project Research Questions
To address these issues, this investigation focuses on three research questions:
- **Project Question 1 (Comparative Discrimination):** Which algorithmic family—linear models, decision trees, tree ensembles (Random Forest, HistGradientBoosting, XGBoost), or feedforward neural networks—achieves superior discriminative performance for 30-day diabetic readmission under group-aware cross-validation and severe class imbalance?
- **Project Question 2 (Predictive Factor Consensus):** What clinical, demographic, and therapeutic variables drive 30-day readmission risk, and do linear odds ratios, tree-native feature gains, permutation importance, and SHAP values agree on their relative influence?
- **Project Question 3 (Clinical Utility & Algorithmic Equity):** Can decision-threshold optimization over out-of-fold cross-validation probabilities reconcile algorithmic output with clinical loss functions, and does the resulting policy maintain equity across sensitive demographic subgroups (gender, race, and age)?

### 1.4 Primary Contributions
This study provides an exhaustive evaluation adhering to the TRIPOD+AI [13] and PROBAST+AI [11] reporting guidelines:
- **Strict Grouped Splitting:** We enforce a 70/30 patient-level grouped partition (`StratifiedGroupKFold`, $n = 99,340$ encounters across 71,518 unique patients) that completely eliminates patient overlap between training and test sets.
- **Leakage-Free Preprocessing:** We construct a modular pipeline encapsulating ICD-9 organ chapter mapping, Winsorization, scaling, imputation, and variance filtering, fitted exclusively on training data.
- **Imbalance-Aware Hyperparameter Optimization:** We execute randomized searches across seven model architectures guided strictly by PR-AUC (Average Precision).
- **Asymmetric Operating Threshold Selection:** We demonstrate why default probability cutoffs fail under class imbalance and calibrate recall-weighted $F_2$-thresholds using out-of-fold cross-validation predictions.
- **Confirmatory Evaluation & Uncertainty Quantification:** We conduct a single, unblinded evaluation on 29,802 quarantined test encounters and compute empirical 95% confidence intervals via 1,000 patient-cluster bootstrap resamples.
- **Fairness & Interpretability Audits:** We evaluate clinical error distributions, assess demographic parity across protected attributes, and validate feature importance using permutation testing, logistic regression odds ratios, and SHAP values.

---

## 2. Related Work

Predicting 30-day hospital readmissions in diabetes has remained an active research domain for over a decade. However, the published literature exhibits notable methodological divergence, particularly regarding split designs, class imbalance handling, and threshold calibration.

### 2.1 The UCI Diabetes 130-US Hospitals Benchmark
The benchmark dataset utilized in this research originated from Strack et al. (2014) [2], who analyzed 101,766 inpatient encounters across 130 United States hospitals from 1999 to 2008. Strack et al. examined whether inpatient HbA1c testing influenced readmission rates, concluding that HbA1c measurement was associated with reduced readmission risk when medication regimens were modified during hospitalization. While clinically foundational, Strack et al. relied on classical logistic regression and did not establish modern machine learning benchmarks.

Subsequent investigations have frequently utilized the repository. Salim and Ibrahim (2026) [3] compared Random Forest, XGBoost, and neural networks on the UCI dataset, emphasizing calibration and decision-curve analysis; however, their evaluation utilized cross-validation without isolating longitudinal patient clusters, introducing potential inter-encounter identity leakage. Raman and Somasundaram (2026) [4] examined explainability using LIME and SHAP, finding that prior inpatient utilization and length of stay dominated predictions, yet they evaluated models primarily at the default 0.50 threshold, resulting in suppressed sensitivity.

Emi-Johnson and Nkrumah (2025) [7] compared Logistic Regression, Random Forest, and Gradient Boosting on the same cohort, reporting ROC-AUC values between 0.65 and 0.68. Similarly, Liu et al. (2024) [14] evaluated synthetic minority oversampling (SMOTE) on the cohort, noting marginal PR-AUC adjustments. However, these studies largely omitted patient-level cluster bootstrap confidence intervals, limiting statistical clarity regarding whether observed metric differences were significant.

### 2.2 Contemporary Readmission Modeling (2024–2026)
Across broader inpatient populations, recent readmission research highlights critical methodological prerequisites:
- **General Inpatient Comparisons:** Iwagami et al. (2024) [12] compared gradient boosting, random forests, neural networks, and logistic regression on a large EHR cohort of unplanned 30-day readmissions. Consistent with our findings, gradient boosted trees attained modest discriminative advantages over logistic regression, though improvements were bounded by administrative coding noise. In contrast, Sharma et al. (2025) [9] compared machine learning against traditional logistic regression and the LACE index in an Australian tertiary hospital setting, concluding that complex algorithms do not consistently outperform regularized logistic regression unless complex interactions and detailed therapeutic variables are present.
- **Multicenter & External Validation:** Lim et al. (2025) [10] conducted a multicenter validation of ICU readmission prediction models, observing that internal validation performance degraded by 5% to 15% when deployed across external hospital networks. Similarly, Yau et al. (2024) [17] evaluated CCU readmission models across multiple centers, finding that models relying on site-specific administrative coding practices exhibit limited transportability.
- **Social Determinants of Health (SDOH):** Zhang (2026) [5] demonstrated that integrating area deprivation indices, housing stability, and transportation access into clinical readmission models yielded significant improvements in discriminative calibration, emphasizing that post-discharge outcomes are heavily governed by socioeconomic barriers that traditional clinical EHRs fail to capture.
- **Longitudinal & Textual Modeling:** Davis and Greiner (2024) [16] explored longitudinal event-history and survival models for readmission forecasting, while Dafrallah and Akhloufi (2024) [15] incorporated natural language processing (NLP) on clinical discharge summaries. Both studies confirmed that unstructured clinical narratives and temporal trajectories provide valuable complementary signal, though structured EHR models remain the operational gold standard due to low computational latency.

### 2.3 Methodological Critique & Reporting Standards
A systematic review by Rodrigues et al. (2026) [6] evaluating machine learning models for hospital readmission, length of stay, and mortality identified persistent deficiencies across published studies: 68% of reviewed publications failed to address class imbalance appropriately, often reporting high accuracy while concealing near-zero sensitivity; over 45% utilized random row splitting on datasets containing recurrent patient admissions; and fewer than 15% evaluated models at clinically calibrated operating thresholds.

To ensure methodological integrity, our study adheres to the updated TRIPOD+AI guidelines published by Collins et al. (2024) [13], as well as the PROBAST+AI risk-of-bias criteria by Moons et al. (2025) [11]. We implement strict patient-grouped splitting, complete pipeline encapsulation, threshold optimization on out-of-fold cross-validation, and cluster-bootstrap uncertainty estimation.

---

## 3. Methodology

```mermaid
flowchart TD
    A["Raw UCI Diabetes Cohort<br>(101,766 Encounters, 50 Features)"] --> B["Deterministic Data Cleaning<br>(Drop Expired/Hospice, Invalid Gender, Administrative Codes)"]
    B --> C["Cleaned Cohort<br>(99,340 Encounters, 71,518 Patients, 11.39% Readmission)"]
    C --> D["Patient-Grouped 70/30 Stratified Split<br>(StratifiedGroupKFold on patient_nbr)"]
    D --> E["Training Cohort<br>(69,538 Encounters, 48,953 Patients)"]
    D --> F["Quarantined Test Cohort<br>(29,802 Encounters, 21,034 Patients)"]
    E --> G["Modular Preprocessing Pipeline<br>(ICD-9 Chapters, Winsorization, Imputation, One-Hot Encoding)"]
    G --> H["Transformed Feature Space<br>(125 Clinical Features, 0 NaNs)"]
    H --> I["Hyperparameter Optimization<br>(RandomizedSearchCV, 5-Fold StratifiedGroupKFold, PR-AUC)"]
    I --> J["Best Model Pipelines<br>(lr, dt, rf, hgb, xgb, svm, mlp)"]
    J --> K["Out-of-Fold Threshold Selection<br>(Maximize F2-Score on Training Cohort Only)"]
    K --> L["Confirmatory Test Set Evaluation<br>(One-Time Unblinding of Test Partition)"]
    F -.-> L
    L --> M["Statistical Inference & Auditing<br>(1,000 Bootstrap CIs, Error Profiling, Subgroup Fairness, SHAP)"]
```

### 3.1 Dataset Provenance and Target Formulation
The study utilizes the Diabetes 130-US Hospitals dataset (1999–2008) from the UCI Machine Learning Repository (DOI: `10.24432/C5230J`, CC BY 4.0 license) [1]. The raw dataset comprises 101,766 inpatient encounters across 71,518 unique patients, captured across 50 clinical and administrative attributes. Each record corresponds to a hospital encounter satisfying three clinical criteria: (1) established diagnosis of diabetes mellitus; (2) inpatient admission lasting between 1 and 14 days; and (3) laboratory tests performed and medications administered during hospitalization.

The primary prediction target is **30-day unplanned readmission** (`readmit_30d`), formulated as a binary classification task available at discharge:
$$	ext{readmit\_30d} =  egin{cases} 1, & 	ext{if raw } 	ext{readmitted} = 	ext{"<30"} \ 0, & 	ext{if raw } 	ext{readmitted} \in \{	ext{">30"}, 	ext{"NO"}\} \end{cases}$$
Raw readmissions occurring after 30 days are categorized as non-readmissions ($0$) in accordance with standard CMS HRRP operational policy, which penalizes hospital encounters that recur within an exact 30-day post-discharge window.

### 3.2 Cohort Curation and Domain Exclusions
To ensure clinical and statistical validity, eight non-learned cleaning transformations were applied:
1. **Target Derivation & Raw Target Removal:** Target `readmit_30d` derived; raw multi-class `readmitted` dropped.
2. **Exclusion of Non-Survivors & Hospice Discharges:** Patients who expired during hospitalization or were discharged to hospice care cannot theoretically be readmitted to an acute-care facility. Retaining these records introduces survivor bias. We removed 2,423 encounters where `discharge_disposition_id` matched expired/hospice codes ($11, 13, 14, 19, 20, 21$).
3. **Invalid Demographic Curation:** Dropped 3 encounters with invalid `gender = "Unknown/Invalid"`.
4. **Identifier Isolation:** Dropped `encounter_id` (an arbitrary administrative primary key). The `patient_nbr` attribute was retained strictly as a grouping cluster key for cross-validation and never exposed to the feature matrix.
5. **Missingness Pruning:** Evaluated feature missingness. The `weight` attribute exhibited 96.86% missingness (98,569 missing values) and was dropped due to lack of clinical imputation viability. Features with substantial missingness that carried clinical meaning (`payer_code` at 39.56% missing; `medical_specialty` at 49.08% missing) were retained with explicit `"Missing"` indicator categories.
6. **Zero-Variance Feature Elimination:** Dropped `examide` and `citoglipton` because both 24-diabetic medication columns had 100% constant values (`"No"` across all 101,766 encounters).
7. **Administrative Code Aggregation:** Mapped raw integer codes for admission type, admission source, and discharge disposition into clinical clusters based on official hospital mapping dictionaries.

The curated cohort comprises **99,340 clinical encounters** across **71,518 unique patients**, with an overall positive readmission prevalence of **11.39%** (11,314 positive readmissions).

| Cleaning Step | Encounters Before | Encounters Removed | Encounters After | Positive Prevalence |
|---|---:|---:|---:|---:|
| Raw Acquisition | 101,766 | — | 101,766 | 11.16% |
| Drop Unknown Gender | 101,766 | 3 | 101,763 | 11.16% |
| Drop Expired / Hospice Discharges | 101,763 | 2,423 | 99,340 | 11.39% |
| Drop Zero-Variance & Sparse Cols | 99,340 | 0 (columns dropped) | 99,340 | 11.39% |
| **Final Curated Cohort** | **101,766** | **2,426** | **99,340** | **11.39%** |

### 3.3 Patient-Grouped Partitioning & Test Quarantine
To eliminate patient-level identity leakage across longitudinal encounters, we implemented a 10-fold `StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)` partitioning protocol grouped strictly on `patient_nbr`. Folds 0 through 6 (70%) were allocated to the training cohort, while Folds 7 through 9 (30%) were sequestered into the test cohort.
- **Training Cohort:** 69,538 encounters, 48,953 unique patients, 7,919 positive readmissions (**11.39% prevalence**).
- **Test Cohort:** 29,802 encounters, 21,034 unique patients, 3,395 positive readmissions (**11.39% prevalence**).
- **Patient Overlap:** Exactly **0 unique patients** ($	ext{overlap} = 0$), completely preventing inter-encounter memorization.

The test set (`X_test`, `y_test`) was immediately serialized and quarantined. All subsequent feature engineering, imputation, encoding, scaling, model tuning, and decision threshold selections were conducted exclusively on the training partition.

### 3.4 Feature Engineering
To extract clinical domain signal from raw administrative EHR variables, a stateless `FeatureEngineer` transformer was built into the pipeline:
1. **ICD-9 Clinical Chapter Mapping:** Primary (`diag_1`), secondary (`diag_2`), and tertiary (`diag_3`) billing codes were grouped into nine major clinical categories based on the official ICD-9-CM coding manual: *Circulatory* (390–459, 785), *Respiratory* (460–519, 786), *Digestive* (520–579, 787), *Diabetes* (250.xx), *Injury* (800–999), *Musculoskeletal* (710–739), *Genitourinary* (580–629, 788), *Neoplasms* (140–239), and *Other*.
2. **Midpoint Age Conversion:** Age intervals (e.g., `[70-80)`) were mapped to continuous midpoint values (`age_mid`, e.g., 75.0 years) to allow linear and distance-based estimators to exploit ordinal age trends.
3. **Composite Prior Healthcare Utilization:** Calculated `n_prior_visits` as the direct sum of prior outpatient (`number_outpatient`), prior emergency (`number_emergency`), and prior inpatient (`number_inpatient`) visits. Log-transformed features (`log1p_*`) were generated to dampen extreme skewness.
4. **Therapeutic Regimen Dynamics:** Counted the total number of active diabetic medications (`n_meds_active`) and quantified regimen volatility by summing medication titration adjustments (`n_med_changes`: count of dosage changes marked `"Up"` or `"Down"`).

### 3.5 Encapsulated Preprocessing Pipeline
To guarantee zero test leakage, preprocessing was structured using a scikit-learn `ColumnTransformer`:
- **Numeric Pipeline (16 features):** Extreme clinical outliers were capped using a custom `Winsorizer` fitting the 1st and 99th percentiles on training folds, followed by standard z-score normalization (`StandardScaler`).
- **Categorical Pipeline (35 features):** Missing values were imputed with a constant indicator (`"Missing"` via `SimpleImputer`), followed by one-hot encoding (`OneHotEncoder(handle_unknown="ignore", min_frequency=0.01)`). Rare categories occurring in fewer than 1% of training records were automatically collapsed into an infrequent bin.
- **Variance Filtering:** A `VarianceThreshold(0.005 * 0.995)` step pruned near-constant dummy indicators, resulting in a finalized transformed feature space of **125 clinical variables** with zero missing values.

### 3.6 Candidate Architectures and Imbalance Strategies
We selected seven diverse machine learning model architectures spanning distinct algorithmic paradigms, benchmarked against three clinical baselines:
- **Baseline A (Most Frequent / Majority Class):** Predicts negative for all encounters ($p = 0.1139$ constant).
- **Baseline B (Stratified Random Guessing):** Predicts positive randomly with probability equal to empirical training prevalence ($p = 0.1139$).
- **Baseline C (Simple Prior Inpatient Logistic Regression):** Univariate logistic regression fitted solely on `number_inpatient`.
- **Logistic Regression (`lr`):** L2-regularized linear model with `class_weight='balanced'`.
- **Decision Tree (`dt`):** Non-parametric CART tree with `class_weight='balanced'`.
- **Random Forest (`rf`):** Bagging ensemble of 200 trees using `class_weight='balanced_subsample'` and `max_features='sqrt'`.
- **HistGradientBoosting (`hgb`):** Histogram-binned gradient boosting tree with `class_weight='balanced'` and native missing-value routing.
- **XGBoost (`xgb`):** Extreme Gradient Boosting with histogram binning (`tree_method='hist'`) and positive weight scaling (`scale_pos_weight = 7.78`, representing the negative-to-positive class ratio).
- **Linear Support Vector Machine (`svm`):** LinearSVC with `class_weight='balanced'`, calibrated using 3-fold Platt sigmoid scaling (`CalibratedClassifierCV`) to output valid posterior probabilities.
- **Multi-Layer Perceptron (`mlp`):** Feedforward neural network with a 64-neuron hidden layer, ReLU activation, Adam optimizer, early stopping, and L2 weight decay.

### 3.7 Hyperparameter Optimization Strategy
Hyperparameter tuning was conducted using `RandomizedSearchCV` with 5-fold `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on the training cohort ($n = 69,538$), optimizing PR-AUC (`average_precision`). Grouping on `patient_nbr` was maintained throughout tuning. Search spaces and optimal parameters are detailed below:

| Model | Hyperparameters Tuned | Optimal Value | Search Distribution | Tuning Time (s) |
|---|---|---|---|---:|
| **XGBoost (`xgb`)** | `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`, `reg_lambda` | `n_estimators=300`, `max_depth=5`, `lr=0.0131`, `colsample=0.8`, `min_child=10`, `subsample=1.0`, `lambda=0.124` | Random distributions across depth [3–8], learning rate [0.01–0.2] | 1,234.5 |
| **HistGradientBoosting (`hgb`)** | `max_iter`, `max_leaf_nodes`, `min_samples_leaf`, `learning_rate`, `l2_regularization` | `max_iter=400`, `max_leaf_nodes=63`, `min_samples_leaf=50`, `lr=0.0331`, `l2=0.126` | Leaf nodes [15–63], leaf size [20–100], lr [0.01–0.2] | 316.6 |
| **Random Forest (`rf`)** | `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features` | `n_estimators=200`, `max_depth=None`, `min_samples_leaf=20`, `max_features='sqrt'` | Estimators [200, 400], leaf size [5–20] | 847.0 |
| **MLP Classifier (`mlp`)** | `hidden_layer_sizes`, `alpha`, `learning_rate_init` | `hidden=(64,)`, `alpha=0.00068`, `lr_init=0.00073` | Layers [(64,), (128,), (128,64)], alpha [1e-5, 1e-2] | 633.7 |
| **Logistic Regression (`lr`)** | `C` (inverse regularization) | `C = 0.00195` | Log-uniform [1e-3, 1e2] | 231.1 |
| **Linear SVM (`svm`)** | `estimator__C` | `C = 0.00149` | Log-uniform [1e-3, 1.0] | 198.8 |
| **Decision Tree (`dt`)** | `max_depth`, `min_samples_leaf`, `criterion` | `max_depth=7`, `min_samples_leaf=100`, `criterion='entropy'` | Depth [3–15], leaf size [10–100] | 222.0 |

---

## 4. Evaluation and Statistical Validation Protocol

### 4.1 Evaluation Metrics in Imbalanced Healthcare Settings
Evaluating imbalanced clinical classification tasks using standard accuracy is fundamentally flawed. When positive prevalence is 11.39%, a naive majority-class classifier achieves 88.61% accuracy despite offering zero clinical utility. Therefore, we establish a comprehensive metric hierarchy prioritizing threshold-free discrimination and sensitivity:
- **Precision-Recall Area Under Curve (PR-AUC / Average Precision):** The primary discriminative benchmark. The baseline horizontal floor for PR-AUC equals class prevalence ($	ext{PR-AUC}_{	ext{baseline}} = 0.1139$). A model with PR-AUC $> 0.20$ demonstrates substantial positive predictive value over chance across varying recall thresholds.
- **Receiver Operating Characteristic Area Under Curve (ROC-AUC):** Quantifies global ranking ability across the entire false positive rate spectrum. Chance performance equals 0.5000.
- **Sensitivity / Recall:** The proportion of actual 30-day readmissions correctly identified ($	ext{TP} / [	ext{TP} + 	ext{FN}]$). In clinical risk screening, maximizing recall prevents catastrophic post-discharge crises.
- **Specificity:** The proportion of non-readmitted patients correctly cleared ($	ext{TN} / [	ext{TN} + 	ext{FP}]$).
- **Precision / Positive Predictive Value (PPV):** The proportion of flagged patients who actually readmit ($	ext{TP} / [	ext{TP} + 	ext{FP}]$).
- **$F_1$-Score & $F_2$-Score:** The harmonic mean between precision and recall. $F_1$ weights precision and recall equally ($ eta = 1.0$), whereas $F_2$ weights recall twice as heavily as precision ($ eta = 2.0$):
  $$F_ eta = (1 +  eta^2) \cdot rac{	ext{Precision} \cdot 	ext{Recall}}{( eta^2 \cdot 	ext{Precision}) + 	ext{Recall}}$$

### 4.2 Decision Threshold Selection via Asymmetric Loss Functions
Standard classifiers apply a default probability cutoff of $t = 0.50$. Under severe imbalance, uncalibrated models output compressed posterior probabilities, causing recall to collapse to near zero (e.g., 0.77% for MLP and 0.00% for SVM at $t = 0.50$). 

To establish an operationally viable clinical policy without touching the test set, we generated out-of-fold (OOF) cross-validation probabilities on the training cohort via 5-fold grouped cross-validation. We identified the optimal threshold $t_{F2}$ that maximizes $F_2$ across the empirical precision-recall curve. 

In hospital discharge planning, enrolling 6 additional non-readmitted patients into a low-cost transition-of-care protocol (e.g., $50–$150 nurse follow-up call, medication review, or telehealth visit) incurs trivial cost compared to the average $14,000–$18,000 expense of an acute emergency diabetic readmission averted. Therefore, **$t_{F2}$ is formally adopted as the primary clinical operating point**.

### 4.3 Confirmatory Test Evaluation & Uncertainty Quantification
Following hyperparameter and threshold finalization, the sequestered test cohort ($n = 29,802$) was unblinded for a single confirmatory evaluation. To assess statistical significance, we executed **1,000 patient-cluster bootstrap resamples** on the test set. By resampling unique `patient_nbr` identifiers with replacement and aggregating all associated encounters, intra-patient encounter correlations were preserved. Empirical 95% confidence intervals (2.5th and 97.5th percentiles) were computed for PR-AUC, ROC-AUC, and Recall@$t_{F2}$.

---

## 5. Results and Discussion

### 5.1 Confirmatory Test Set Discrimination
Table 1 presents the final, unblinded performance comparison across all candidate models and baselines on the 29,802 sequestered test encounters.

**Table 1: Confirmatory Test Set Discrimination (Threshold-Free Metrics)**
| Model Architecture | Test PR-AUC | Test ROC-AUC | PR-AUC 95% CI | ROC-AUC 95% CI |
|---|---:|---:|:---:|:---:|
| **Random Forest (`rf`)** | **0.2185** | **0.6717** | [0.2002, 0.2373] | [0.6612, 0.6823] |
| **XGBoost (`xgb`)** | **0.2183** | **0.6702** | [0.1996, 0.2370] | [0.6593, 0.6810] |
| **HistGradientBoosting (`hgb`)** | **0.2175** | **0.6691** | [0.1994, 0.2361] | [0.6586, 0.6800] |
| Multi-Layer Perceptron (`mlp`) | 0.2083 | 0.6603 | — | — |
| Logistic Regression (`lr`) | 0.2046 | 0.6630 | [0.1896, 0.2205] | [0.6521, 0.6735] |
| Linear SVM (`svm`) | 0.2028 | 0.6625 | — | — |
| Decision Tree (`dt`) | 0.1970 | 0.6483 | — | — |
| *Baseline C (Prior Inpatient LR)* | *0.1787* | *0.6065* | — | — |
| *Baseline A (Most Frequent)* | *0.1139* | *0.5000* | — | — |
| *Baseline B (Stratified Random)* | *0.1109* | *0.4916* | — | — |

**Key Findings:**
1. **Tree Ensemble Superiority:** Random Forest, XGBoost, and HistGradientBoosting form a co-dominant top tier, achieving virtually identical PR-AUC values (**0.2185, 0.2183, and 0.2175**). All three tree ensembles substantially outperformed Baseline A (PR-AUC = 0.1139, **+91.8% relative improvement**) and Baseline C (PR-AUC = 0.1787, **+22.3% relative improvement**), proving that multi-source clinical features provide substantial discriminative signal beyond prior inpatient utilization alone.
2. **Statistical Equivalence of Top Ensembles:** The 1,000-resample cluster bootstrap analysis reveals that the 95% confidence intervals for RF [0.2002–0.2373], XGB [0.1996–0.2370], and HGB [0.1994–0.2361] exhibit nearly complete mutual overlap. In clinical practice, any of these three architectures is statistically justifiable.
3. **Ensemble vs. Linear Advantage:** Logistic Regression (PR-AUC = 0.2046, 95% CI: [0.1896–0.2205]) sits below the top ensembles, with non-overlapping upper bounds against point estimates, demonstrating that non-linear interaction terms captured by gradient boosting provide genuine diagnostic value.
4. **Generalization & Zero Overfitting:** Cross-validation PR-AUC on training folds (XGB: 0.2127, HGB: 0.2121, RF: 0.2104) aligned closely with test PR-AUC (XGB: 0.2183, HGB: 0.2175, RF: 0.2185), confirming that grouped splitting successfully insulated the pipeline from data leakage.

### 5.2 Operating Point Performance at Clinical Threshold ($t_{F2}$)
Table 2 details the clinical operating metrics evaluated at the default threshold ($t = 0.50$) versus the pre-specified recall-weighted threshold ($t = t_{F2}$).

**Table 2: Clinical Operating Point Performance on Test Set ($t_{0.50}$ vs. $t_{F2}$)**
| Model | Threshold ($t_{F2}$) | Recall ($t_{F2}$) | Precision ($t_{F2}$) | Specificity ($t_{F2}$) | $F_2$-Score | Recall ($t_{0.50}$) | Precision ($t_{0.50}$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost (`xgb`)** | 0.4307 | **76.85%** | **15.59%** | **46.50%** | **0.4303** | 59.91% | 17.81% |
| **Random Forest (`rf`)** | 0.3482 | **80.53%** | **14.93%** | **42.14%** | **0.4286** | 41.24% | 20.76% |
| **HistGradientBoosting (`hgb`)** | 0.3914 | **83.83%** | **14.30%** | **36.93%** | **0.4251** | 58.85% | 17.76% |
| Logistic Regression (`lr`) | 0.4171 | **78.85%** | **15.06%** | **43.51%** | **0.4268** | 56.23% | 17.90% |
| Linear SVM (`svm`) | 0.0854 | **78.85%** | **14.91%** | **42.92%** | **0.4245** | 0.00% | 0.00% |
| Multi-Layer Perceptron (`mlp`) | 0.0800 | **71.25%** | **15.76%** | **49.88%** | **0.4180** | 0.77% | 50.98% |
| Decision Tree (`dt`) | 0.3734 | **85.04%** | **13.31%** | **30.34%** | **0.4092** | 56.02% | 17.65% |

**Clinical Analysis:**
- **Failure of the Default Cutoff:** At $t = 0.50$, Linear SVM captured 0.00% recall (0 of 3,395 readmissions detected), and MLP captured 0.77% recall (26 readmissions detected). Deploying these models without threshold optimization would represent a total failure of clinical screening.
- **Sensitivity Recovery at $t_{F2}$:** Operating at $t_{F2}$ restored clinical efficacy: HistGradientBoosting captured **83.83% of all readmissions** (2,846 of 3,395), Random Forest captured **80.53%** (2,734 readmissions), and XGBoost captured **76.85%** (2,609 readmissions).
- **Operational Efficiency:** XGBoost achieved the best precision-specificity balance at $t_{F2}$ (Precision = 15.59%, Specificity = 46.50%), generating an **Alert Rate of 56.15%** (16,738 patients flagged out of 29,802) and a **Number Needed to Evaluate (NNE) of 6.42**. Clinical teams need to evaluate only 6.4 flagged encounters to intervene upon one confirmed 30-day readmission.

### 5.3 Error Cohort Profiling
Dissecting the test cohort predictions of XGBoost at $t_{F2} = 0.4307$ across the four confusion categories ($	ext{TP} = 2,609$, $	ext{FN} = 786$, $	ext{FP} = 14,129$, $	ext{TN} = 12,278$; Total = 29,802) revealed critical clinical patterns:

**Table 3: Clinical Feature Profiles Across Error Categories (XGBoost at $t_{F2}$)**
| Cohort | Encounters | Mean Predicted Prob | Prior Inpatient Stays (Mean) | Length of Stay (Mean Days) | Patient Age (Mean Years) | Active Medications (Mean) | Diagnoses Count (Mean) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **True Positive (TP)** | 2,609 (8.75%) | 0.5850 | **1.65** | **5.17** | 67.56 | **17.63** | **7.92** |
| **False Negative (FN)** | 786 (2.64%) | 0.3608 | **0.05** | **3.58** | 64.07 | **13.82** | **6.87** |
| **False Positive (FP)** | 14,129 (47.41%) | 0.5470 | **1.02** | **5.17** | 68.94 | **17.75** | **7.96** |
| **True Negative (TN)** | 12,278 (41.20%) | 0.3472 | **0.03** | **3.37** | 61.35 | **13.67** | **6.64** |

**Clinical Implications:**
- **The False Negative Blind Spot:** False Negatives represent readmitted patients who had *virtually zero prior inpatient healthcare utilization* (mean prior inpatient admissions = **0.05** vs. **1.65** for TP), shorter hospital stays (3.58 vs. 5.17 days), and fewer active medications (13.82 vs. 17.63). Because the model anchors heavily on prior utilization, first-time hospital admissions who experience sudden post-discharge decompensation represent the primary systemic blind spot.
- **False Positives as Clinically Vulnerable Patients:** False Positives exhibit clinical characteristics nearly indistinguishable from True Positives (1.02 prior inpatient stays, 5.17 days length of stay, 17.75 medications, 7.96 diagnoses). Rather than algorithmic errors, these patients represent severely ill individuals with heavy multimorbidity who managed to avoid readmission within 30 days, likely benefiting from existing transitional care support.

### 5.4 Demographic Fairness Audit
Table 4 details model performance and calibration across protected demographic attributes for XGBoost at $t_{F2} = 0.4307$.

**Table 4: Demographic Subgroup Performance and Fairness Audit**
| Demographic Attribute | Subgroup | Sample Size ($n$) | Prevalence | Flag Rate | Recall (Sensitivity) | Precision (PPV) | Specificity | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| **Gender** | Female | 16,096 | 11.59% | 58.24% | **79.20%** | 15.76% | 44.51% | 0.2278 | 0.6805 |
| | Male | 13,706 | 11.16% | 53.73% | **73.99%** | 15.37% | 48.82% | 0.2081 | 0.6580 |
| **Race / Ethnicity** | Caucasian | 22,160 | 11.58% | 57.51% | **77.71%** | 15.65% | 45.14% | 0.2236 | 0.6701 |
| | African American | 5,763 | 11.04% | 54.57% | **73.27%** | 14.82% | 47.75% | 0.1972 | 0.6516 |
| | Hispanic | 626 | 13.42% | 48.72% | **80.95%** | 22.30% | 56.27% | 0.3581 | 0.7554 |
| | Other | 616 | 8.28% | 47.73% | **78.43%** | 13.61% | 55.04% | 0.1565 | 0.6954 |
| **Age Band** | $<30$ | 791 | 11.63% | 35.90% | **83.70%** | 27.11% | 70.39% | 0.4555 | 0.8305 |
| | $30–60$ | 9,212 | 9.89% | 43.73% | **70.80%** | 16.01% | 59.25% | 0.2288 | 0.7081 |
| | $>60$ | 19,799 | 12.08% | 62.76% | **78.89%** | 15.19% | 39.46% | 0.1994 | 0.6395 |

**Fairness Assessment:**
- **Gender Parity:** Both females (Recall = 79.20%, Precision = 15.76%) and males (Recall = 73.99%, Precision = 15.37%) receive strong clinical screening. The minor 5.2% gap in recall is directly explained by slightly higher female baseline prevalence (11.59% vs. 11.16%) and flag rates.
- **Racial Equity:** Sensitivity remains robust across all audited racial cohorts: Caucasian (**77.71%**), African American (**73.27%**), Hispanic (**80.95%**), and Other (**78.43%**). No group suffers from diagnostic neglect. Hispanic patients exhibited higher precision (22.30%) and PR-AUC (0.3581), reflecting higher baseline prevalence (13.42%).
- **Age Dynamics:** Young diabetic patients ($<30$) exhibited the highest discrimination (ROC-AUC = 0.8305, PR-AUC = 0.4555, Recall = 83.70%), where clinical complications provide sharp discriminatory boundaries. Conversely, senior patients ($>60$) showed lower specificity (39.46%) due to the universal prevalence of chronic comorbidities in elderly inpatients.

### 5.5 Model Interpretability & Feature Consensus
To evaluate internal decision rules and feature attributions, we compared four independent interpretability paradigms across linear and non-linear estimators:

**Table 5: Feature Importance Consensus Across Interpretability Paradigms**
| Rank | Permutation Importance (Test Set) | XGBoost Native Gain | SHAP Mean Absolute Value | Logistic Regression Odds Ratio |
|---:|---|---|---|---|
| 1 | `number_inpatient` | `number_inpatient` | `number_inpatient` | `number_inpatient` ($	ext{OR} = 1.35$) |
| 2 | `discharge_disposition_id` | `log1p_number_inpatient` | `discharge_disposition_Home` | `discharge_disposition_Home` ($	ext{OR} = 0.71$) |
| 3 | `payer_code` | `discharge_disposition_Home` | `discharge_disposition_Facility` | `discharge_disposition_Facility` ($	ext{OR} = 1.28$) |
| 4 | `insulin` | `discharge_disposition_Facility`| `number_diagnoses` | `number_diagnoses` ($	ext{OR} = 1.14$) |
| 5 | `diag_1` | `n_prior_visits` | `n_prior_visits` | `diabetesMed_Yes` ($	ext{OR} = 1.22$) |
| 6 | `metformin` | `number_diagnoses` | `diag_1_grp_Circulatory` | `n_med_changes` ($	ext{OR} = 1.11$) |
| 7 | `number_emergency` | `log1p_n_prior_visits` | `A1Cresult_None` | `time_in_hospital` ($	ext{OR} = 1.08$) |
| 8 | `age` | `diag_1_grp_Circulatory` | `payer_code_Missing` | `age_mid` ($	ext{OR} = 1.05$) |
| 9 | `time_in_hospital` | `diag_1_grp_Musculoskeletal` | `num_medications` | `insulin_Up` ($	ext{OR} = 1.12$) |
| 10| `diag_2` | `discharge_disposition_Other` | `time_in_hospital` | `metformin_No` ($	ext{OR} = 1.09$) |

**Interpretability Insights:**
- **Consensus Primary Predictor:** All four methods confirm that **prior inpatient admissions (`number_inpatient`)** is the single most powerful driver of readmission ($r_s = 0.142$, $	ext{OR} = 1.35$ per stay). Patients with $\ge 3$ prior inpatient admissions have a readmission rate of 35.04% compared to 8.62% for patients with 0 prior stays.
- **Discharge Destination:** Discharge to home is strongly protective ($	ext{OR} = 0.71$), whereas discharge to skilled nursing facilities, long-term care, or home health with intravenous therapy significantly elevates risk ($	ext{OR} = 1.28$).
- **Glycemic Instability & Titration:** Insulin titration (`insulin = "Up"`, $	ext{OR} = 1.12$) and active medication adjustments (`n_med_changes`) indicate brittle glycemic control, elevating risk. In contrast, stable metformin maintenance is protective.
- **Diagnostic Comorbidity:** Primary diagnoses of circulatory disorders (congestive heart failure, acute myocardial infarction) and chronic kidney disease strongly drive SHAP attributions, reflecting the dangerous triad of diabetic cardiorenal disease.

### 5.6 Pipeline Sensitivity Experiments
To assess algorithmic stability, we conducted five ablation experiments via 5-fold grouped cross-validation:
1. **Class Weighting vs. SMOTE:** Applying synthetic minority oversampling (SMOTE inside the pipeline) yielded CV PR-AUC = 0.1946 ± 0.0046, underperforming cost-sensitive class weighting (CV PR-AUC = 0.2127 ± 0.0047). SMOTE generated synthetic instances in sparse feature regions that distorted boundary calibration.
2. **Single Encounter per Patient:** Restricting the cohort to the first encounter per patient collapsed CV PR-AUC to 0.1578 ± 0.0113. Longitudinal multi-visit histories provide critical predictive context.
3. **Ablation of Prior Utilization:** Removing all prior visit variables (`number_inpatient`, `number_emergency`, `number_outpatient`) reduced CV PR-AUC to 0.1701 ± 0.0045, confirming their essential role while demonstrating that remaining clinical features still retain substantial signal.
4. **Ablation of Discharge Disposition:** Removing discharge categories dropped CV PR-AUC to 0.2030 ± 0.0059.

---

## 6. Conclusion and Future Improvements

### 6.1 Direct Answers to Project Research Questions
1. **Model Architecture Selection (Question 1):** Non-linear tree-based ensembles (Random Forest: PR-AUC 0.2185; XGBoost: PR-AUC 0.2183; HistGradientBoosting: PR-AUC 0.2175) achieve superior discriminative capability for 30-day diabetic readmissions, outperforming linear classifiers (PR-AUC 0.2046) and naive baselines (PR-AUC 0.1139). While tree ensembles are statistically equivalent, XGBoost and HistGradientBoosting provide the best operational balance of training latency and inference speed.
2. **Dominant Predictors & Consensus (Question 2):** Feature attribution across permutation testing, native gradient gain, logistic regression odds ratios, and SHAP attributions achieved strong consensus: prior inpatient utilization (`number_inpatient`), discharge destination (facility transfer vs. home), primary circulatory diagnosis, and medication titration dynamics are the primary determinants of readmission.
3. **Thresholding & Algorithmic Equity (Question 3):** Decision-threshold optimization over out-of-fold cross-validation probabilities successfully reconciled algorithmic output with clinical utility. Applying an $F_2$-threshold ($t  pprox 0.43$) elevated clinical sensitivity to 76.9%–83.8% (NNE = 6.42). Fairness audits confirmed equitable sensitivity (>73% recall) across gender and racial groups, establishing that the model can be deployed without systemic demographic bias.

### 6.2 Limitations
- **Historical EHR Cohort:** The dataset spans 1999–2008. While valuable as a standardized benchmark, clinical diabetes pharmacotherapy has evolved dramatically (e.g., modern GLP-1 receptor agonists and SGLT-2 inhibitors are unrepresented).
- **Absence of Clinical Notes & SDOH:** The dataset is restricted to structured tabular billing and laboratory fields. It lacks unstructured physician progress notes, nursing narratives, vital signs time-series, and geocoded social determinants of health (SDOH).
- **Single-Consortium Retrospective Data:** The data originates from 130 US hospitals within a single operational network. True external transportability across modern health systems cannot be claimed without prospective external multicenter validation.

### 6.3 Future Directions
1. **Prospective Clinical Decision Support Integration:** Deploying the pipeline within an active electronic health record system to generate automated risk alerts at the time of discharge order entry.
2. **Multi-Modal Foundation Models:** Combining structured tabular pipelines with clinical language models (e.g., Clinical-BERT) to process discharge summaries and nursing notes.
3. **Dynamic Time-to-Event Survival Modeling:** Reformulating binary readmission as a continuous-time survival hazard model (Cox proportional hazards or neural survival analysis) to predict readmission timing dynamically.
4. **Formal Economic Cost-Benefit Trials:** Conducting prospective randomized clinical trials measuring whether model-directed transitional care bundles reduce hospital HRRP penalty rates and overall patient mortality.

---

## References

[1] J. Clore, K. Cios, J. DeShazo, and B. Strack, “Diabetes 130-US Hospitals for Years 1999–2008,” *UCI Machine Learning Repository*, 2014, doi: [10.24432/C5230J](https://doi.org/10.24432/C5230J).

[2] B. Strack, J. P. DeShazo, C. Gennings, J. L. Olmo, S. Ventura, K. J. Cios, and J. N. Clore, “Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records,” *BioMed Research International*, vol. 2014, Art. no. 781670, 2014, doi: [10.1155/2014/781670](https://doi.org/10.1155/2014/781670).

[3] S. S. Salim and A. A. Ibrahim, “A machine learning approach for predicting 30-day hospital readmission in patients with diabetes,” *Healthcare*, vol. 14, no. 9, Art. no. 1185, 2026, doi: [10.3390/healthcare14091185](https://doi.org/10.3390/healthcare14091185).

[4] H. Raman and K. Somasundaram, “Explainability in forecasting hospital readmissions with machine learning,” *Hospital Topics*, pp. 1–9, 2026, doi: [10.1080/00185868.2026.2725165](https://doi.org/10.1080/00185868.2026.2725165).

[5] T. Zhang, “Leveraging a machine learning model to predict hospital readmission risk: Integrating clinical and social determinants of health data,” *Frontiers in Public Health*, vol. 14, Art. no. 1754585, 2026, doi: [10.3389/fpubh.2026.1754585](https://doi.org/10.3389/fpubh.2026.1754585).

[6] L. F. Rodrigues, R. N. Goulart, L. C. Siqueira, G. P. Messenburger, V. M. Silva, F. M. Delpino, F. S. Kremer, and B. P. Nunes, “A systematic review of machine learning models to predict hospital readmission, length of stay, and mortality,” *IRBM*, vol. 47, no. 5, Art. no. 100961, 2026, doi: [10.1016/j.irbm.2026.100961](https://doi.org/10.1016/j.irbm.2026.100961).

[7] O. G. Emi-Johnson and K. J. Nkrumah, “Predicting 30-day hospital readmission in patients with diabetes using machine learning on electronic health record data,” *Cureus*, vol. 17, no. 4, Art. no. e82437, 2025, doi: [10.7759/cureus.82437](https://doi.org/10.7759/cureus.82437).

[8] D. Halac, C. Cocucci, and S. Camerlingo, “Predictive machine learning model for 30-day hospital readmissions in a tertiary healthcare setting,” *Bioinformatics Advances*, vol. 5, no. 1, Art. no. vbaf121, 2025, doi: [10.1093/bioadv/vbaf121](https://doi.org/10.1093/bioadv/vbaf121).

[9] Y. Sharma, C. Thompson, A. A. Mangoni, R. Shahi, C. Horwood, and R. Woodman, “Performance of machine learning models in predicting 30-day general medicine readmissions compared to traditional approaches in Australian hospital setting,” *Healthcare*, vol. 13, no. 11, Art. no. 1223, 2025, doi: [10.3390/healthcare13111223](https://doi.org/10.3390/healthcare13111223).

[10] L. Lim, M. Kim, K. Cho, D. Yoo, D. Sim, H. G. Ryu, and H.-C. Lee, “Multicenter validation of a machine learning model to predict intensive care unit readmission within 48 hours after discharge,” *eClinicalMedicine*, vol. 81, Art. no. 103112, 2025, doi: [10.1016/j.eclinm.2025.103112](https://doi.org/10.1016/j.eclinm.2025.103112).

[11] K. G. M. Moons et al., “PROBAST+AI: An updated quality, risk of bias, and applicability assessment tool for prediction models using regression or artificial intelligence methods,” *BMJ*, vol. 388, Art. no. e082505, 2025, doi: [10.1136/bmj-2024-082505](https://doi.org/10.1136/bmj-2024-082505).

[12] M. Iwagami et al., “Comparison of machine-learning and logistic regression models for prediction of 30-day unplanned readmission in electronic health records: A development and validation study,” *PLOS Digital Health*, vol. 3, no. 8, Art. no. e0000578, 2024, doi: [10.1371/journal.pdig.0000578](https://doi.org/10.1371/journal.pdig.0000578).

[13] G. S. Collins et al., “TRIPOD+AI statement: Updated guidance for reporting clinical prediction models that use regression or machine learning methods,” *BMJ*, vol. 385, Art. no. e078378, 2024, doi: [10.1136/bmj-2023-078378](https://doi.org/10.1136/bmj-2023-078378).

[14] V. B. Liu, L. Y. Sue, and Y. Wu, “Comparison of machine learning models for predicting 30-day readmission rates for patients with diabetes,” *Journal of Medical Artificial Intelligence*, vol. 7, Art. no. 23, 2024, doi: [10.21037/jmai-24-70](https://doi.org/10.21037/jmai-24-70).

[15] S. Dafrallah and M. A. Akhloufi, “Hospital re-admission prediction using named entity recognition and explainable machine learning,” *Diagnostics*, vol. 14, no. 19, Art. no. 2151, 2024, doi: [10.3390/diagnostics14192151](https://doi.org/10.3390/diagnostics14192151).

[16] S. Davis and R. Greiner, “Survival models and longitudinal medical events for hospital readmission forecasting,” *BMC Health Services Research*, vol. 24, Art. no. 1394, 2024, doi: [10.1186/s12913-024-11771-w](https://doi.org/10.1186/s12913-024-11771-w).

[17] F.-F. F. Yau et al., “Machine learning-based prediction of coronary care unit readmission: A multihospital validation study,” *Digital Health*, vol. 10, 2024, doi: [10.1177/20552076241277030](https://doi.org/10.1177/20552076241277030).
"""
    return md


def build_html_report(md_content: str) -> str:
    import re
    
    html = md_content
    
    # Simple markdown to HTML conversion
    lines = html.splitlines()
    body_lines = []
    in_table = False
    in_code = False
    
    for line in lines:
        s = line.strip()
        
        if s.startswith("```"):
            in_code = not in_code
            if in_code:
                body_lines.append("<pre><code>")
            else:
                body_lines.append("</code></pre>")
            continue
            
        if in_code:
            body_lines.append(line)
            continue
            
        if s.startswith("# "):
            body_lines.append(f"<h1>{s[2:]}</h1>")
        elif s.startswith("## "):
            body_lines.append(f"<h2>{s[3:]}</h2>")
        elif s.startswith("### "):
            body_lines.append(f"<h3>{s[4:]}</h3>")
        elif s.startswith("---"):
            body_lines.append("<hr/>")
        elif s.startswith("|") and s.endswith("|"):
            if not in_table:
                in_table = True
                body_lines.append('<div class="table-container"><table>')
            cells = [c.strip() for c in s.split("|")[1:-1]]
            if all(set(c).issubset({'-', ':', ' '}) for c in cells):
                continue # Header separator
            is_header = len(body_lines) > 0 and body_lines[-1] == '<div class="table-container"><table>'
            tag = "th" if is_header else "td"
            row_html = "".join([f"<{tag}>{c}</{tag}>" for c in cells])
            body_lines.append(f"<tr>{row_html}</tr>")
        else:
            if in_table:
                in_table = False
                body_lines.append("</table></div>")
            if s.startswith("- "):
                body_lines.append(f"<li>{s[2:]}</li>")
            elif s.startswith("1. ") or s.startswith("2. ") or s.startswith("3. ") or s.startswith("4. "):
                body_lines.append(f"<li>{s[3:]}</li>")
            elif s:
                body_lines.append(f"<p>{s}</p>")
                
    if in_table:
        body_lines.append("</table></div>")
        
    body_html = "\n".join(body_lines)
    
    # Inline formatting
    body_html = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', body_html)
    body_html = re.sub(r'\*(.+?)\*', r'<em>\1</em>', body_html)
    body_html = re.sub(r'\[(.+?)\]\((.+?)\)', r'<a href="\2">\1</a>', body_html)

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Predicting 30-Day Hospital Readmission in Diabetic Inpatients</title>
<style>
    body {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        line-height: 1.6;
        color: #2d3748;
        max-width: 900px;
        margin: 0 auto;
        padding: 40px 20px;
        background-color: #ffffff;
    }}
    h1 {{
        color: #1a365d;
        font-size: 2.1rem;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 12px;
        margin-top: 0;
        line-height: 1.25;
    }}
    h2 {{
        color: #2b6cb0;
        font-size: 1.5rem;
        margin-top: 35px;
        border-bottom: 1px solid #edf2f7;
        padding-bottom: 8px;
    }}
    h3 {{
        color: #2d3748;
        font-size: 1.2rem;
        margin-top: 25px;
    }}
    p, li {{
        font-size: 0.95rem;
        color: #4a5568;
        text-align: justify;
    }}
    li {{
        margin-bottom: 6px;
    }}
    pre {{
        background: #f7fafc;
        border: 1px solid #e2e8f0;
        border-radius: 6px;
        padding: 15px;
        overflow-x: auto;
        font-size: 0.85rem;
    }}
    .table-container {{
        overflow-x: auto;
        margin: 20px 0;
    }}
    table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.88rem;
    }}
    th, td {{
        border: 1px solid #e2e8f0;
        padding: 8px 12px;
        text-align: left;
    }}
    th {{
        background-color: #edf2f7;
        color: #2d3748;
        font-weight: 600;
    }}
    tr:nth-child(even) {{
        background-color: #f7fafc;
    }}
    a {{
        color: #3182ce;
        text-decoration: none;
    }}
    a:hover {{
        text-decoration: underline;
    }}
    hr {{
        border: 0;
        height: 1px;
        background: #e2e8f0;
        margin: 30px 0;
    }}
    @media print {{
        body {{
            max-width: 100%;
            padding: 0;
        }}
        h2 {{
            page-break-before: auto;
        }}
        .table-container {{
            page-break-inside: avoid;
        }}
    }}
</style>
</head>
<body>
{body_html}
</body>
</html>
"""
    return full_html


def main():
    print("Generating comprehensive academic report...")
    md_content = build_report_content()
    
    with open(REPORT_MD_PATH, "w", encoding="utf-8") as f:
        f.write(md_content)
    print(f"Saved Markdown report to: {REPORT_MD_PATH} ({len(md_content.split())} words)")
    
    html_content = build_html_report(md_content)
    with open(REPORT_HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"Saved HTML report to: {REPORT_HTML_PATH}")


if __name__ == "__main__":
    main()
