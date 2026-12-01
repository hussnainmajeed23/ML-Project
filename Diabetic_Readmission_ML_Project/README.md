# Predicting 30-Day Hospital Readmission in Diabetic Inpatients: A Leakage-Free Comparative Machine Learning Framework

**Authors:** Hussnain Majeed (Student ID: 70146968) & Rimsha Mazhar (Student ID: 70147565)  
**Project / Group:** Diabetic Readmission Prediction  
**Course:** Machine Learning Project  
**Project Type:** Supervised Binary Classification with Imbalanced Outcomes  
**Dataset:** [UCI Diabetes 130-US Hospitals (1999–2008)](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008), DOI: [10.24432/C5230J](https://doi.org/10.24432/C5230J), CC BY 4.0  

---

## 1. Problem and Clinical Objectives

This project formulates and evaluates predictive machine learning models to identify diabetic patients at high risk of unplanned 30-day hospital readmission at the time of discharge. The prediction target (`readmit_30d`) is 1 for encounters followed by readmission within `<30` days, and 0 otherwise (`>30` or `NO`). 

The primary clinical objective is early risk stratification to enable targeted transitional care interventions (e.g., pharmacist medication reconciliation, timely post-discharge follow-ups, and visiting nurse support) that mitigate adverse outcomes and avoid penalties under the CMS Hospital Readmissions Reduction Program (HRRP).

---

## 2. Project Directory Structure

```
Diabetic_Readmission_ML_Project/
├── Code/
│   ├── ML_Project.ipynb              # Main executable Jupyter notebook (documented cells + outputs)
│   ├── requirements.txt              # Pinned Python dependencies
│   ├── Python_Files/                 # Modular pipeline scripts
│   │   ├── config.py                 # Paths, constants, random seeds
│   │   ├── data.py                   # Data ingestion, structural cleaning, grouped split
│   │   ├── features.py               # Feature engineering, Winsorization, ColumnTransformer
│   │   ├── models.py                 # Candidate models & hyperparameter distributions
│   │   ├── evaluate.py               # Metrics, decision thresholds, bootstrap CIs, plots
│   │   ├── interpret.py              # Permutation importance, SHAP attributions, odds ratios
│   │   ├── sensitivity.py            # Pipeline sensitivity and ablation experiments
│   │   ├── run_all.py                # Headless end-to-end execution script
│   │   ├── utils.py                  # Verification checks and plotting utilities
│   │   └── verify.py                 # Formal verification test suite
│   └── outputs/
│       ├── figures/                  # High-resolution (200 DPI) visualization plots
│       ├── tables/                   # CSV tables for all experimental steps
│       ├── models/                   # Serialized tuned joblib estimators
│       └── data/                     # Cleaned, train, and test partitioned datasets
├── Report/
│   ├── ML_Project_Report.pdf         # Final report PDF
│   ├── ML_Project_Report.md          # Editable Markdown generated from the final report PDF
│   ├── ML_Project_Report.html        # Styled HTML companion report
│   ├── Turnitin_Similarity_Report.pdf # Separate similarity report
│   ├── report_fact_sheet.md          # Source-tagged numerical project fact sheet
│   ├── references_verified.csv       # 17 verified scholarly citations with DOIs
│   ├── figures/                      # Report-indexed visual figures (Fig01–Fig29)
│   └── tables/                       # Report-indexed data tables (Table01–Table34)
├── Presentation/
│   └── ML_Project_Presentation.pptx  # 15-slide PowerPoint deck with speaker notes
├── Dataset/
│   ├── diabetic_data.csv             # Raw UCI inpatient encounters (101,766 rows)
│   ├── IDS_mapping.csv               # Administrative ID mapping dictionaries
│   └── Dataset_Information.txt       # Dataset provenance, attributes, and citation
├── README.md                         # Project documentation and reproduction guide
└── Links.txt                         # Verified dataset and literature DOI URLs
```

---

## 3. Setup and Execution

### Environment Prerequisites
- Python 3.12+ (tested on Python 3.12.10)
- Operating System: Windows / Linux / macOS

### Installation
Install the pinned library dependencies:
```bash
pip install -r requirements.txt
```

### Running the Interactive Notebook
Launch the main Jupyter notebook to inspect code, figures, and cell interpretations:
```bash
jupyter notebook Code/ML_Project.ipynb
```

### Headless Pipeline Execution
Execute the entire end-to-end machine learning pipeline from the command line:
```bash
python Code/Python_Files/run_all.py
```

*Note on Execution Time:* Rebuilding the entire pipeline from scratch (including 5-fold grouped cross-validation across 7 models with hyperparameter tuning, out-of-fold threshold selection, 1,000 cluster-bootstrap resamples, and SHAP calculations) takes approximately 60–80 minutes on a modern multi-core CPU. By default, `FORCE_RETRAIN=False` loads the serialized models and cached tables in `Code/outputs/`.

---

## 4. Methodology and Validation Design

1. **Deterministic Cohort Cleaning:** 
   - Excluded 2,423 expired and hospice discharges (survivor bias removal).
   - Removed 3 invalid gender records.
   - Dropped primary administrative keys (`encounter_id`).
   - Pruned `weight` (96.86% missing) and zero-variance columns (`examide`, `citoglipton`).
   - Final curated cohort: **99,340 clinical encounters across 71,518 unique patients** (11.39% readmission prevalence).
2. **Zero-Leakage Grouped Partitioning:**
   - 10-fold `StratifiedGroupKFold` on `patient_nbr` allocated 70% train (69,538 encounters, 48,953 patients) and 30% test (29,802 encounters, 21,034 patients).
   - **Zero patient overlap** between train and test partitions.
   - Test partition strictly quarantined until final confirmatory evaluation.
3. **Encapsulated Preprocessing Pipeline:**
   - ICD-9 diagnosis codes mapped into 9 clinical organ chapters.
   - 1% Winsorization and z-score standard scaling on continuous variables.
   - Median/mode imputation and one-hot encoding on categorical attributes.
   - 125 transformed features; all preprocessing fit strictly on training folds.
4. **Model Tuning & Selection:**
   - Evaluated 7 architectures (Logistic Regression, Decision Tree, Random Forest, HistGradientBoosting, XGBoost, Linear SVM, and Multi-Layer Perceptron).
   - Tuned via `RandomizedSearchCV` with 5-fold grouped CV scoring PR-AUC (Average Precision).
5. **Asymmetric Cost Thresholding ($t_{F2}$):**
   - Out-of-fold probability distributions optimized for $F_2$-score (recall weighted twice as heavily as precision) to reflect clinical hospital economics.
6. **Uncertainty Quantification:**
   - 1,000 patient-cluster bootstrap resamples on the held-out test cohort to derive empirical 95% confidence intervals.

---

## 5. Summary of Test Results

### Threshold-Free Discrimination (Test Set: $n = 29,802$)
| Model | Test PR-AUC | Test ROC-AUC | PR-AUC 95% CI | ROC-AUC 95% CI |
|---|---:|---:|:---:|:---:|
| **Random Forest (`rf`)** | **0.2185** | **0.6717** | [0.2002, 0.2373] | [0.6612, 0.6823] |
| **XGBoost (`xgb`)** | **0.2183** | **0.6702** | [0.1996, 0.2370] | [0.6593, 0.6810] |
| **HistGradientBoosting (`hgb`)** | **0.2175** | **0.6691** | [0.1994, 0.2361] | [0.6586, 0.6800] |
| Multi-Layer Perceptron (`mlp`) | 0.2083 | 0.6603 | — | — |
| Logistic Regression (`lr`) | 0.2046 | 0.6630 | [0.1896, 0.2205] | [0.6521, 0.6735] |
| Linear SVM (`svm`) | 0.2028 | 0.6625 | — | — |
| Decision Tree (`dt`) | 0.1970 | 0.6483 | — | — |
| Baseline C (Prior Inpatient LR) | 0.1787 | 0.6065 | — | — |
| Baseline A (Most Frequent / No-Skill) | 0.1139 | 0.5000 | — | — |
| Baseline B (Stratified Random) | 0.1109 | 0.4916 | — | — |

### Operating Point Metrics at Clinical Threshold ($t_{F2}$)
- **XGBoost ($t_{F2} = 0.4307$):** Recall = **76.85%**, Precision = **15.59%**, Specificity = **46.50%**, $F_2$ = **0.4303**, Alert Rate = **56.15%**, Number Needed to Evaluate (NNE) = **6.42**.
- **Random Forest ($t_{F2} = 0.3482$):** Recall = **80.53%**, Precision = **14.93%**, Specificity = **42.14%**, $F_2$ = **0.4286**.
- **HistGradientBoosting ($t_{F2} = 0.3914$):** Recall = **83.83%**, Precision = **14.30%**, Specificity = **36.93%**, $F_2$ = **0.4251**.

---

## 6. Methodological Limitations and Ethical Governance

1. **Observational & Retrospective Scope:** The dataset originates from 1999–2008. While an established benchmark, contemporary diabetes therapeutics (e.g., GLP-1 receptor agonists, SGLT-2 inhibitors) are unrepresented.
2. **Missing Unstructured Signals:** The model relies on structured billing and laboratory data; clinical discharge summaries, nursing progress notes, and vital signs time-series were unrecorded.
3. **Absence of Social Determinants:** Geocoded socioeconomic status, housing stability, and access to transportation were unavailable in the legacy dataset.
4. **Clinical Decision Support:** This framework serves as a risk-screening tool to prioritize clinical review and must never replace clinical judgment or trigger automated care restrictions.


