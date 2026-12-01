# ML Project Build Guide: 30-Day Readmission Prediction (Diabetes 130-US Hospitals)

**Audience:** an autonomous AI coding agent (and the student, who must be able to explain everything).
**How to use:** give the agent this whole file plus the original brief (`ML_Project.pdf`). Start with the **Master Prompt** (Section 0). Each step in Section 5 also has its own **Agent Prompt**, so the work can also be run one step at a time. No further prompting should be needed.

---

## 0. Master Prompt (paste this first)

```text
You are an autonomous senior ML engineer. Build the complete course project described in
ML_Project_Build_Guide.md, working from Step 0 to Step 18 in order. Read Sections 1-4
completely before writing any code; they define the project, the global rules, the folder
structure and the shared code. For every step: (1) implement exactly what the step
specifies, (2) run the step's verification checks, (3) fix and re-run until all checks
PASS, (4) append a result line to Code/outputs/verification/progress.md, (5) only then
move to the next step. Never skip a failing check and never edit a check to make it pass.
Never invent numbers, plots, or references: every figure and number must come from code you
actually ran. Do not ask me questions; where the guide leaves a choice open, take the
default stated in the guide and record the choice in progress.md. If something is
impossible in your environment (e.g. no internet), do the offline fallback stated in the
step, record it, and continue. At the end print the final traceability report (Step 18).
```

---

## 1. Project Specification (the single source of truth)

| Item | Value |
|---|---|
| **Title** | Comparative Analysis of Machine Learning Models for Diabetic Readmission Prediction |
| **Problem statement** | Predict whether a hospitalized diabetic patient will be readmitted to hospital within 30 days of discharge, using demographic, admission, diagnosis, laboratory, medication and prior-visit information available at discharge. |
| **ML problem type** | Supervised binary classification with class imbalance (positive class is about 11%; verify). |
| **Target** | `readmit_30d` = 1 if raw `readmitted == "<30"`, else 0 (raw values `">30"` and `"NO"` both become 0). |
| **Input features** | Roughly 45 raw columns (demographics, admission type/source, discharge disposition, time in hospital, lab/procedure/medication counts, prior-year visit counts, three diagnosis codes, A1C and glucose results, 21+ medication columns, `change`, `diabetesMed`) plus engineered features (Step 6). |
| **Prediction point** | At discharge. Every feature must be known by discharge. |
| **Dataset** | UCI "Diabetes 130-US Hospitals for Years 1999-2008" |
| **Dataset link** | https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008 |
| **Dataset DOI / license** | 10.24432/C5230J / CC BY 4.0 (credit required) |
| **Size** | 101,766 encounters, 47 features plus 2 IDs plus target (50 columns); has missing values. Files: `diabetic_data.csv`, `IDS_mapping.csv`. |
| **Original paper** | B. Strack, J. P. DeShazo, C. Gennings, J. L. Olmo, S. Ventura, K. J. Cios, and J. N. Clore, "Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records," *BioMed Research International*, vol. 2014, Art. no. 781670, 2014, doi: 10.1155/2014/781670. |
| **Dataset citation (IEEE)** | J. Clore, K. Cios, J. DeShazo, and B. Strack, "Diabetes 130-US Hospitals for Years 1999-2008," UCI Machine Learning Repository, 2014. [Online]. Available: https://doi.org/10.24432/C5230J |

**Objectives**
1. Build a leakage-free pipeline that predicts 30-day readmission.
2. Compare a baseline and at least five ML models using metrics suited to imbalanced data.
3. Identify the features that drive readmission risk and judge whether they make clinical sense.

**Project questions (answered in Step 15 with evidence)**
1. Can patient and hospital-stay information predict 30-day readmission (better than a baseline)?
2. Which model gives the best balance of recall, precision and PR-AUC on the imbalanced data?
3. Which features matter most, and do they make clinical sense?

**Contribution over prior work (the dataset is widely used; state this in the report)**
Group-based train/test split by patient (`patient_nbr`) to prevent patient-level leakage; all preprocessing fitted on training data only inside a pipeline; imbalance-aware tuning (PR-AUC) and threshold selection; uncertainty via bootstrap confidence intervals; interpretation by permutation importance and SHAP; subgroup (fairness) check on sensitive attributes.

**Metric priorities:** PR-AUC (primary model-selection metric), recall and F2 (missing a true readmission is costlier than a false alarm), ROC-AUC, F1, precision, specificity, MCC, confusion matrix. Accuracy is reported but never used alone.

---

## 2. Global Rules (apply to every step)

| # | Rule |
|---|---|
| G1 | `RANDOM_STATE = 42` everywhere (splits, models, searches, sampling). |
| G2 | **No leakage.** Anything that learns from data (imputer, encoder categories, scaler, winsorizer limits, variance filter, class weights, thresholds, hyperparameters) is fitted on **training data only**, inside a scikit-learn `Pipeline`. The test set is touched only in Steps 11-14. |
| G3 | **Group-aware validation.** The same patient can have several encounters. All splits and CV use `patient_nbr` groups (`StratifiedGroupKFold`). |
| G4 | **Model selection uses CV on the training set**, never the test set. Test results are confirmatory. |
| G5 | **No fabrication.** Numbers in markdown come from code outputs (use f-strings or copy from printed tables). Do not hard-code expected results. Honest modest scores are fine; do not chase scores by tuning on test or leaking. |
| G6 | **No fabricated references.** Only add a reference after verifying it exists (Step 16 protocol). Unverified items are labelled `UNVERIFIED`, never put into the final reference list. |
| G7 | Every plot: title, axis labels, readable ticks, legend if needed, `dpi=200`, saved to `Code/outputs/figures/` with a numbered name (e.g. `05_target_distribution.png`), then `plt.close()`. |
| G8 | Every figure/table shown in the notebook is followed by a markdown **Interpretation** cell (2-4 sentences explaining what it means, in plain language). Graphs without interpretation lose marks. |
| G9 | Every preprocessing/modeling decision is explained in markdown with the *why*. |
| G10 | Code is modular: logic in `Code/Python_Files/*.py` (docstrings, type hints, small functions); the notebook calls modules and shows outputs/explanations. |
| G11 | Heavy steps cache results to `Code/outputs/models/` and `Code/outputs/tables/`. Flag `FORCE_RETRAIN=False` loads caches so "Run All" is fast. |
| G12 | `FAST_MODE=True` runs on a 10% sample with tiny search budgets. Use it for smoke-testing each step; the **final results must come from `FAST_MODE=False`**. |
| G13 | Each step ends with its verification checks (via `utils.check`) saved to `Code/outputs/verification/step_XX.json` and a line appended to `progress.md`. |
| G14 | If a check fails: diagnose, fix the cause, re-run the step. If it truly cannot pass, log the reason in `progress.md` with status `FAIL-DOCUMENTED` and continue. Never weaken a check. |
| G15 | **Academic integrity.** The brief forbids submitting AI-generated text as the student's own work. The agent produces code, tables, figures, fact sheets, outlines and a presentation skeleton. The **report prose must be written by the student** (Step 16 gives the outline and evidence). The student must be able to explain every cell in the notebook. |
| G16 | Prefer simple, explainable code over clever code (the student faces a viva). Add a short "What this does / why" markdown cell before every non-trivial code cell. |

---

## 3. Folder Structure (matches Section 18 of the brief)

```
GroupXX_ML_Project/
├── Code/
│   ├── ML_Project.ipynb              # main notebook (explanations + outputs)
│   ├── requirements.txt
│   ├── Python_Files/
│   │   ├── config.py                 # constants, paths, flags
│   │   ├── utils.py                  # check(), save_verification(), plotting helpers
│   │   ├── data.py                   # load, structural cleaning, split
│   │   ├── features.py               # FeatureEngineer, Winsorizer, build_preprocessor()
│   │   ├── models.py                 # model registry + search spaces
│   │   ├── evaluate.py               # metrics, thresholds, bootstrap CIs, plots
│   │   ├── interpret.py              # permutation importance, SHAP, odds ratios
│   │   ├── run_all.py                # runs Steps 2-15 end to end from the command line
│   │   └── verify.py                 # step verifiers + final traceability check
│   └── outputs/
│       ├── figures/  tables/  models/  data/  verification/
├── Report/
│   ├── ML_Project_Report.pdf         # written by the STUDENT (Step 16 gives materials)
│   ├── report_fact_sheet.md  report_outline.md  references_verified.csv  search_log.md
│   └── figures/  tables/
├── Presentation/
│   └── ML_Project_Presentation.pptx
├── Dataset/
│   ├── Dataset_Information.txt
│   ├── diabetic_data.csv  IDS_mapping.csv     # raw files (keep if ZIP size allows)
├── README.md
└── Links.txt
```

---

## 4. Shared Code (create in Step 0, reuse everywhere)

### 4.1 `Code/Python_Files/config.py`

```python
from pathlib import Path

RANDOM_STATE = 42
FAST_MODE = False            # True = 10% sample + tiny search budgets (smoke tests only)
FORCE_RETRAIN = False        # False = load cached models/tables when they exist
GROUP_NAME = "GroupXX"       # student sets this before packaging

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "Dataset"
RAW_CSV = DATA_DIR / "diabetic_data.csv"
IDS_CSV = DATA_DIR / "IDS_mapping.csv"
OUT = ROOT / "Code" / "outputs"
FIG, TAB, MOD, DAT, VER = (OUT / d for d in ["figures", "tables", "models", "data", "verification"])
for p in (FIG, TAB, MOD, DAT, VER):
    p.mkdir(parents=True, exist_ok=True)

TARGET_RAW, TARGET = "readmitted", "readmit_30d"
ID_COL, GROUP_COL = "encounter_id", "patient_nbr"
TEST_SIZE, CV_FOLDS = 0.30, 5
EXPIRED_HOSPICE_IDS = [11, 13, 14, 19, 20, 21]   # discharge_disposition_id: died or hospice

MED_COLS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
            "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
            "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide", "examide",
            "citoglipton", "insulin", "glyburide-metformin", "glipizide-metformin",
            "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone"]
```

### 4.2 `Code/Python_Files/utils.py`

```python
import json, datetime as dt
import matplotlib.pyplot as plt
from config import FIG, VER

_RESULTS = []

def check(name: str, condition: bool, detail: str = "") -> bool:
    """Record and print one verification check. Never raises, so all checks run."""
    status = "PASS" if condition else "FAIL"
    _RESULTS.append({"check": name, "status": status, "detail": str(detail)})
    print(f"[{status}] {name} {('- ' + str(detail)) if detail else ''}")
    return bool(condition)

def save_verification(step: int, note: str = "") -> bool:
    """Write step_XX.json, append to progress.md, return True only if every check passed."""
    ok = all(r["status"] == "PASS" for r in _RESULTS)
    (VER / f"step_{step:02d}.json").write_text(json.dumps(_RESULTS, indent=2))
    with open(VER / "progress.md", "a") as f:
        f.write(f"- {dt.datetime.now():%Y-%m-%d %H:%M} | STEP {step:02d} | "
                f"{'PASS' if ok else 'FAIL'} | {note}\n")
    _RESULTS.clear()
    return ok

def savefig(name: str):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close()
```

### 4.3 Environment requirements
Python 3.10+; `numpy pandas matplotlib seaborn scipy scikit-learn>=1.4 xgboost>=2.0 imbalanced-learn shap joblib jupyter nbformat nbconvert python-pptx`. At the end, `requirements.txt` is created from the versions **actually installed** (Step 18). Everything runs locally on a CPU laptop (8 GB RAM is enough). Internet is needed only for installation, dataset download and finding references.

---

## 5. Steps

Every step lists: **Goal, Deliverables, Specification, Verification, Agent Prompt**.

---

### STEP 0: Environment and scaffolding

**Goal:** a working project skeleton.
**Deliverables:** folder tree (Section 3), `config.py`, `utils.py`, empty module files with docstrings, `Code/ML_Project.ipynb` skeleton (title cell, imports cell, config cell, one markdown header per step), `progress.md`.

**Specification**
- Create the tree from Section 3. Write `config.py` and `utils.py` exactly as in Section 4.
- Notebook first cell imports `sys, pathlib` and does `sys.path.insert(0, str(pathlib.Path('Python_Files').resolve()))`, then imports project modules, with `%load_ext autoreload` / `%autoreload 2`.
- Notebook headers (markdown): 1 Problem and Objectives, 2 Dataset Loading and Understanding, 3 Target and Structural Cleaning, 4 Train/Test Split, 5 EDA, 6 Preprocessing, 7 Baseline, 8 Models, 9 Tuning, 10 Thresholds, 11 Evaluation and Comparison, 12 Error and Subgroup Analysis, 13 Interpretation, 14 Sensitivity (optional), 15 Answers, Limitations and Future Work, 16 Reproducibility.
- Install the libraries; print Python and library versions into `outputs/tables/environment.csv`.

**Verification**
- `sys.version_info >= (3, 10)`.
- Every library imports; `sklearn.__version__ >= 1.4`.
- All folders exist; `config` imports with no error; `utils.check` and `save_verification(0)` work and create `step_00.json`.
- Notebook opens with `nbformat.read` and has at least 16 markdown headers.

**Agent Prompt**
```text
Execute STEP 0 of ML_Project_Build_Guide.md. Create the folder tree in Section 3, write
config.py and utils.py exactly as given in Section 4, create empty documented module files,
build the notebook skeleton with the 16 section headers listed in Step 0, install the
required libraries, and record versions to outputs/tables/environment.csv. Then run the
Step 0 verification checks using utils.check, call save_verification(0), and append the
result to progress.md. Fix and re-run until all checks pass. Do not start Step 1 until
Step 0 passes.
```

---

### STEP 1: Dataset acquisition and documentation

**Goal:** the raw files in `Dataset/` with provenance documented.
**Deliverables:** `Dataset/diabetic_data.csv`, `Dataset/IDS_mapping.csv`, `Dataset/Dataset_Information.txt`, `Links.txt` (draft).

**Specification**
1. If the CSVs already exist in `Dataset/` (or the user placed them in `/mnt/user-data/uploads`), copy/use them.
2. Else download the ZIP from the UCI dataset page (the "Download" link on the link in Section 1; static pattern `https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip`) and extract. Fallback: `pip install ucimlrepo`; `fetch_ucirepo(id=296)` (features, targets and IDs separately; rebuild one DataFrame and write `diabetic_data.csv`; note this in progress.md).
3. If there is no internet and no files: stop this step, write `ACTION_REQUIRED.md` telling the student to download the two files from the Section 1 link into `Dataset/`, and halt (everything later depends on it).
4. `Dataset_Information.txt`: dataset name, source URL, DOI, license (CC BY 4.0), donation year (2014), creators, file names and sizes, SHA-256 of each file, row/column counts, target definition, date downloaded, list of sensitive attributes (race, gender, age), the original-paper citation.
5. `Links.txt`: numbered lines: (1) dataset source link, (2) `Google Drive presentation/video link: TO BE ADDED BY STUDENT`, (3) original paper DOI link.

**Verification**
- Both CSVs exist and `diabetic_data.csv` is larger than 10 MB.
- 101,766 rows and 50 columns; columns include `encounter_id, patient_nbr, readmitted, age, diag_1, insulin`.
- `IDS_mapping.csv` is readable and non-empty.
- `Dataset_Information.txt` and `Links.txt` exist and contain the URL `https://archive.ics.uci.edu/dataset/296`.

**Agent Prompt**
```text
Execute STEP 1. Obtain diabetic_data.csv and IDS_mapping.csv into Dataset/ (use existing
files if present; otherwise download from UCI per the step; otherwise ucimlrepo fallback;
otherwise write ACTION_REQUIRED.md and stop). Write Dataset_Information.txt (with SHA-256
hashes, source, DOI, license, counts) and Links.txt exactly as specified. Run the Step 1
verification checks, save_verification(1), update progress.md, and fix until all pass.
```

---

### STEP 2: Data loading and understanding (brief Section 6)

**Goal:** satisfy every item in "Data Loading and Understanding".
**Deliverables:** `data.load_raw()`, notebook Section 2, tables `dataset_overview.csv`, `dtypes.csv`, `missing_raw.csv`, `describe_numeric.csv`, `describe_categorical.csv`.

**Specification**
- `load_raw()` **must** use `pd.read_csv(RAW_CSV, na_values=["?"], keep_default_na=False)`. The dataset uses `"?"` for missing and the literal string `"None"` as a real category in `A1Cresult` and `max_glu_serum`; pandas would otherwise silently turn `"None"` into NaN.
- Notebook shows: shape (rows, columns); target variable and why; list of input features; ID columns; `dtypes`; short **variable dictionary** (markdown table explaining important variables: `age`, `time_in_hospital`, `num_lab_procedures`, `num_medications`, `number_inpatient/outpatient/emergency`, `diag_1..3`, `A1Cresult`, `max_glu_serum`, `change`, `diabetesMed`, admission/discharge IDs, medication columns); missing values per column in % (sorted); duplicate checks (full-row duplicates; duplicate `encounter_id`; number of unique patients and encounters per patient); basic statistics for numeric and categorical columns.
- Markdown paragraph: dataset purpose, origin (130 US hospitals, 1999-2008, 10 years), inclusion criteria (inpatient, diabetic, 1-14 days, labs and medications), sensitivity note.
- Interpretation cell after missing values (which columns are heavily missing, e.g. `weight`, and what that implies).

**Verification**
- `len(df) == 101766`, `df.shape[1] == 50`.
- No raw `"?"` remains; `A1Cresult` still contains the string `"None"` and its NaN count is 0.
- `encounter_id` is unique; duplicate full-row count is computed and printed.
- All 9 required tables/outputs exist; `dtypes` table covers all 50 columns.
- Notebook Section 2 contains at least 3 markdown interpretation cells.

**Agent Prompt**
```text
Execute STEP 2. Implement data.load_raw() with na_values=["?"] and keep_default_na=False,
then build notebook Section 2 covering every bullet in brief Section 6: shape, target,
features, dtypes, variable dictionary, missing values, duplicates, basic statistics, dataset
explanation. Save the listed tables. Add the required interpretation markdown. Run Step 2
verification, save_verification(2), update progress.md, fix until it passes.
```

---

### STEP 3: Target creation and structural cleaning

**Goal:** a cleaned dataset using only **non-learned**, row/column-level rules.
**Deliverables:** `data.clean_structural(df)`, `outputs/data/cleaned.csv`, `outputs/tables/cleaning_log.csv` (rule, rows/cols affected).

**Specification** (all rules documented in markdown with the reason)
1. Create `readmit_30d = (readmitted == "<30").astype(int)`; drop raw `readmitted`.
2. Drop rows with `gender == "Unknown/Invalid"` (invalid values; tiny count).
3. Drop rows whose `discharge_disposition_id` is in `EXPIRED_HOSPICE_IDS` (patients who died or went to hospice cannot be readmitted; keeping them biases the target).
4. Drop `encounter_id` (identifier). **Keep `patient_nbr` only as a grouping key**; it must never be a model feature (assert this in Step 6).
5. Drop `weight` (about 97% missing; record the exact figure measured).
6. Drop any column with a single unique value (e.g. `examide`, `citoglipton`; detect by code, do not hard-code).
7. Map ID columns using `IDS_mapping.csv` (read it; verify before relying on the groups below):
   - `admission_type_id` to {Emergency (1), Urgent (2), Elective (3), Other/Unknown (rest)}
   - `discharge_disposition_id` to {Home (1), Home health (6, 8), Facility/transfer (2, 3, 4, 5, 22, 23, 24, 27, 28, 29, 30), Other (rest)}
   - `admission_source_id` to {Referral (1, 2, 3), Transfer (4, 5, 6, 10, 18, 22, 25, 26), Emergency room (7), Other (rest)}
8. Keep missing values as NaN here; imputation is done in the pipeline (Step 6).
9. Log rows before/after and each rule's impact.

Why these are not leakage: they use fixed domain rules, not statistics learned from the test set.

**Verification**
- Target is in {0, 1}; prevalence between 8% and 15% (print the exact value).
- No rows with disposition IDs 11, 13, 14, 19, 20, 21; no `Unknown/Invalid` gender; no `weight`, `encounter_id`, raw `readmitted`.
- `patient_nbr` present; no remaining single-value columns.
- Row count is below 101,766 but above 95,000 (roughly 2% removed); cleaning log has at least 6 entries.

**Agent Prompt**
```text
Execute STEP 3. Implement data.clean_structural() with exactly the 9 rules listed, write the
cleaning log, save the cleaned data, and document each rule with its reason in the notebook
(Section 3). Do not impute or scale here. Run the Step 3 verification, save_verification(3),
update progress.md, fix until all checks pass.
```

---

### STEP 4: Group-based, stratified 70/30 split (brief Section 9)

**Goal:** a leakage-safe split, with the reason documented.
**Deliverables:** `data.group_split(df)`; `X_train, X_test, y_train, y_test, g_train, g_test`; `outputs/tables/split_summary.csv`.

**Specification**
```python
from sklearn.model_selection import StratifiedGroupKFold
def group_split(df):
    y, g = df[TARGET], df[GROUP_COL]
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    folds = [te for _, te in sgkf.split(df, y, g)]
    test_pos = np.concatenate(folds[:3])         # 3 of 10 folds = about 30% test
    train_pos = np.concatenate(folds[3:])
    return df.iloc[train_pos].reset_index(drop=True), df.iloc[test_pos].reset_index(drop=True)
```
- `X` = all columns except `TARGET` and `GROUP_COL`; `g` = `patient_nbr`.
- In `FAST_MODE`, first subsample **patients** (not rows) to about 10%.
- Markdown reason: the same patient appears in several encounters; a random row split puts the same patient in train and test and inflates scores; a stratified group split keeps class ratio and patient integrity; it deviates from a plain stratified 70/30 split for this reason (the brief allows this when explained).
- Save a summary table: rows, patients, positive rate for train and test.

**Verification**
- Zero overlap of `patient_nbr` between train and test.
- Test share of rows is 0.30 plus or minus 0.015.
- Positive rate differs by less than 1 percentage point between train and test.
- `patient_nbr` and the target are not in `X`.

**Agent Prompt**
```text
Execute STEP 4. Implement group_split exactly as specified (StratifiedGroupKFold, 10 folds,
3 for test), build X/y/groups for train and test, save the split summary, and write the
markdown explaining why a group split is used. Run the Step 4 verification,
save_verification(4), update progress.md, fix until it passes. From now on the test set must
not be used until Step 11.
```

---

### STEP 5: Exploratory Data Analysis on the **training set only** (brief Section 7)

**Goal:** understand the data without peeking at the test set.
**Deliverables:** notebook Section 5; figures `05_*.png`; tables.

**Specification:** use the training portion (features plus target) only. Required content, each with a figure/table and an Interpretation cell (G8):
1. Dimensions and dtypes recap; missing-value analysis (bar chart of % missing for columns with any missing; comment on `payer_code`, `medical_specialty`, `race`, `diag_*`).
2. Duplicate analysis (full-row duplicates in train; encounters per patient histogram).
3. Descriptive statistics.
4. **Target distribution** (bar chart with counts and %) plus **class-imbalance analysis** (imbalance ratio, why accuracy misleads, what a majority classifier scores).
5. Histograms of all numeric features (grid), with skewness table.
6. **Outlier detection:** box plots of numeric features and an IQR-rule table (count and % outliers per column); decision (winsorize, Step 6).
7. Box plots of key numeric features split by target.
8. **Correlation heatmap** of numeric features plus target; list the top correlations with the target and any strongly collinear pairs.
9. **Readmission rate by category** (bar charts, with a dashed line at the overall rate): `age`, `A1Cresult`, `max_glu_serum`, `insulin`, `change`, `diabetesMed`, grouped admission type, grouped discharge disposition, grouped admission source, primary diagnosis group (use `features.icd9_group`), top 10 `medical_specialty`.
10. `number_inpatient`, `number_emergency`, `number_outpatient` vs readmission rate (binned lines or bars).
11. Optional: chi-square test or Cramer's V for a few categorical features vs the target (state clearly that significance does not mean strong effect with n this large).
12. Closing markdown: a summary of 5-8 EDA findings and the preprocessing decisions they motivate.

**Verification**
- At least 12 figures `05_*.png` exist.
- Every figure cell is followed by a markdown cell starting with `**Interpretation**` (parse the notebook JSON and count).
- Correlation heatmap, target distribution, histogram grid, box plots, imbalance ratio all present.
- EDA code only references the training frame (assert variable names; grep that `X_test`/`y_test` do not appear in Section 5 cells).

**Agent Prompt**
```text
Execute STEP 5. Using only the training data, build notebook Section 5 with the 12 EDA items
listed, saving figures as 05_XX_name.png. After every figure or table, write a markdown
cell starting with "**Interpretation**" that explains the result using the actual numbers
displayed (read the outputs; do not guess). End with the findings summary. Run the Step 5
verification, save_verification(5), update progress.md, fix until it passes.
```

---

### STEP 6: Preprocessing and feature engineering pipeline (brief Section 8)

**Goal:** one reusable, leakage-safe preprocessing pipeline.
**Deliverables:** `features.py` with `icd9_group`, `FeatureEngineer`, `Winsorizer`, `build_preprocessor()`; notebook Section 6 explaining **why** for each technique; `outputs/tables/feature_list.csv`.

**Specification**

`icd9_group(code)` (mapping follows the grouping used in the original paper; implement exactly):
```python
def icd9_group(code):
    if pd.isna(code): return "Missing"
    c = str(code)
    if c.startswith(("V", "E")): return "Other"
    try: v = float(c)
    except ValueError: return "Other"
    if int(v) == 250: return "Diabetes"
    if 390 <= v <= 459 or int(v) == 785: return "Circulatory"
    if 460 <= v <= 519 or int(v) == 786: return "Respiratory"
    if 520 <= v <= 579 or int(v) == 787: return "Digestive"
    if 580 <= v <= 629 or int(v) == 788: return "Genitourinary"
    if 140 <= v <= 239: return "Neoplasms"
    if 710 <= v <= 739: return "Musculoskeletal"
    if 800 <= v <= 999: return "Injury"
    return "Other"
```

`FeatureEngineer(BaseEstimator, TransformerMixin)` is **stateless** (`fit` returns self) and returns a DataFrame with:
- `diag_1_grp, diag_2_grp, diag_3_grp` from `icd9_group`; drop raw `diag_*` (high cardinality).
- `age_mid` (numeric midpoint from `"[60-70)"` to 65); drop `age`.
- `n_prior_visits = number_outpatient + number_emergency + number_inpatient`.
- `n_meds_active` = count of medication columns not equal to `"No"`; `n_med_changes` = count equal to `"Up"` or `"Down"`.
- `log1p` of `number_outpatient`, `number_emergency`, `number_inpatient`, `n_prior_visits` (heavy right skew).
- keep the remaining medication columns as categorical.

`Winsorizer(lower=0.01, upper=0.99)` **learns** clipping limits in `fit` (training only) and clips in `transform`.

`build_preprocessor()` returns a `Pipeline`:
```python
num_pipe = Pipeline([("clip", Winsorizer()), ("scale", StandardScaler())])
cat_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
    ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01,
                          sparse_output=False))])
prep = ColumnTransformer([("num", num_pipe, NUM_COLS), ("cat", cat_pipe, CAT_COLS)],
                         verbose_feature_names_out=False).set_output(transform="pandas")
preprocessor = Pipeline([("fe", FeatureEngineer()), ("prep", prep),
                         ("var", VarianceThreshold(threshold=0.005 * 0.995))])
```
`NUM_COLS`/`CAT_COLS` are defined by dtype **after** feature engineering and recorded in `feature_list.csv`. `VarianceThreshold` removes near-constant dummy columns (e.g. very rare drug levels), learned on training data only. `payer_code` and `medical_specialty` keep a `"Missing"` category, because missingness itself may be informative. Class imbalance is handled **inside model definitions** (class weights/`scale_pos_weight`, Step 8) and optionally by SMOTE in Step 14, never before the split.

Markdown must explain: missing-value handling, duplicates (none dropped beyond what Step 2 found, justify), outliers/winsorizing, encoding, scaling (needed for LR/SVM/MLP; harmless for trees), feature selection (variance filter), feature engineering, class imbalance, and **why each step is fitted on train only** (data leakage).

**Verification**
- `preprocessor.fit(X_train)`; transform train and test; **same columns**, no NaN or inf in either output.
- `patient_nbr` and the target are not among the model input columns.
- Leakage test: fitted `StandardScaler.mean_` equals the train mean of the corresponding column (tolerance 1e-6) and **differs** from the mean of train+test.
- Unknown-category test: a test row with an unseen category transforms without error.
- Output feature count is printed (expect on the order of 50-150).
- `icd9_group` unit tests: `"250.83"` gives Diabetes, `"428"` gives Circulatory, `"V57"` gives Other, `"786"` gives Respiratory, NaN gives Missing.

**Agent Prompt**
```text
Execute STEP 6. Implement icd9_group, FeatureEngineer (stateless), Winsorizer (fit on train),
and build_preprocessor exactly as specified in features.py. Document every technique and its
reason in notebook Section 6, including why everything is fitted on training data only. Save
feature_list.csv. Run all Step 6 verification checks including the leakage test and the
icd9_group unit tests, save_verification(6), update progress.md, and fix until all pass.
```

---

### STEP 7: Baseline models (brief Section 11)

**Goal:** reference points the ML models must beat.
**Deliverables:** `outputs/tables/baseline_cv.csv`; notebook Section 7.

**Specification**
- Baseline A: `DummyClassifier(strategy="most_frequent")`. Baseline B: `DummyClassifier(strategy="stratified", random_state=42)`. Baseline C (simple reference): Logistic Regression on `n_prior_visits`, `number_inpatient` only (optional but recommended).
- Evaluate on training CV (`StratifiedGroupKFold(5, shuffle=True, random_state=42)`, `cross_validate(..., groups=g_train)`): accuracy, precision, recall, F1, ROC-AUC, PR-AUC (`average_precision`).
- Markdown: expected behaviour (majority baseline has high accuracy but zero recall; PR-AUC of a no-skill model equals the positive rate); this is why accuracy alone is insufficient.

**Verification**
- Majority baseline: recall equals 0 and accuracy approximately equals 1 minus the positive rate.
- Baseline ROC-AUC approximately 0.5 and PR-AUC approximately the positive rate (tolerance 0.03).
- Table has one row per baseline with all 6 metrics.

**Agent Prompt**
```text
Execute STEP 7. Build the baselines on training CV only, save baseline_cv.csv, and write the
markdown that explains why accuracy is misleading here. Run the Step 7 verification,
save_verification(7), update progress.md, fix until it passes.
```

---

### STEP 8: Model definitions and untuned CV comparison (brief Section 10)

**Goal:** at least 5 appropriate models inside full pipelines.
**Deliverables:** `models.py` (`get_models()`, `get_search_spaces()`), `outputs/tables/default_cv.csv`; notebook Section 8 (brief description of each model, why chosen).

**Specification:** each model is `Pipeline([("pre", build_preprocessor()), ("model", clf)])`.

| Key | Model | Notes (imbalance handling) |
|---|---|---|
| `lr` | `LogisticRegression(max_iter=2000, class_weight="balanced")` | interpretable linear model |
| `dt` | `DecisionTreeClassifier(class_weight="balanced", random_state=42)` | simple, interpretable |
| `rf` | `RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=-1, random_state=42)` | bagging ensemble |
| `hgb` | `HistGradientBoostingClassifier(class_weight="balanced", random_state=42)` | scikit-learn gradient boosting, fast |
| `xgb` | `XGBClassifier(tree_method="hist", eval_metric="aucpr", scale_pos_weight=neg/pos computed on y_train, n_jobs=-1, random_state=42)` | strong boosted trees |
| `svm` | `CalibratedClassifierCV(LinearSVC(class_weight="balanced"), cv=3)` | linear SVM with probabilities (an RBF SVC is too slow on about 70k rows; state this) |
| `mlp` | `MLPClassifier(hidden_layer_sizes=(64,), early_stopping=True, random_state=42)` | neural network; no class weights, so thresholding (Step 10) handles imbalance |

- Evaluate all with training CV (same splitter as Step 7): PR-AUC, ROC-AUC, recall, precision, F1, plus fit time. Save `default_cv.csv` (mean and std per metric).
- If `hgb` rejects `class_weight` in the installed version, pass equivalent sample weights and note it.
- Markdown: one short paragraph per model (how it works, why suitable, imbalance handling).

**Verification**
- At least 7 models run without error; `default_cv.csv` has 7 rows with mean and std columns.
- Every model object is a pipeline whose first step contains the preprocessor (guarantees fit-on-train-fold only).
- `scale_pos_weight` is computed from `y_train` only (assert).
- Each model's mean CV PR-AUC is at least baseline PR-AUC minus 0.01 (a model far below baseline signals a bug).

**Agent Prompt**
```text
Execute STEP 8. Implement models.get_models() with the 7 models in the table, each wrapped
in a Pipeline with build_preprocessor(). Run grouped 5-fold CV on the training set, save
default_cv.csv, and write one short markdown paragraph per model (what it is, why chosen,
how imbalance is handled). Run Step 8 verification, save_verification(8), update
progress.md, and fix until it passes. In FAST_MODE test quickly first; the final run must
use the full training set.
```

---

### STEP 9: Hyperparameter tuning (brief Section 12)

**Goal:** tune with randomized search, group CV, PR-AUC scoring; explain effects.
**Deliverables:** `outputs/models/best_<key>.joblib`, `outputs/tables/tuning_results.csv`, `outputs/tables/best_params.csv`, `outputs/tables/default_vs_tuned_cv.csv`, figure `09_tuning_effect.png`.

**Specification**
```python
search = RandomizedSearchCV(pipe, param_distributions=space[key], n_iter=N_ITER[key],
    scoring="average_precision", cv=StratifiedGroupKFold(5, shuffle=True, random_state=42),
    n_jobs=-1, refit=True, random_state=42, verbose=1)
search.fit(X_train, y_train, groups=g_train)
```
Search spaces (prefix `model__`; `n_iter` in brackets for the full run, `2` in `FAST_MODE`):
- `lr` [15]: `C` loguniform(1e-3, 1e2)
- `dt` [20]: `max_depth` [3, 5, 7, 10, 15]; `min_samples_leaf` [10, 20, 50, 100]; `criterion` [gini, entropy]
- `rf` [12]: `n_estimators` [200, 400]; `max_depth` [8, 12, 16, None]; `min_samples_leaf` [5, 10, 20]; `max_features` [sqrt, 0.3]
- `hgb` [15]: `learning_rate` loguniform(0.01, 0.2); `max_leaf_nodes` [15, 31, 63]; `min_samples_leaf` [20, 50, 100]; `l2_regularization` loguniform(1e-3, 10); `max_iter` [200, 400]
- `xgb` [15]: `n_estimators` [300, 500, 800]; `learning_rate` loguniform(0.01, 0.2); `max_depth` [3, 4, 5, 6, 8]; `subsample` [0.7, 0.85, 1.0]; `colsample_bytree` [0.6, 0.8, 1.0]; `min_child_weight` [1, 5, 10]; `reg_lambda` loguniform(0.1, 10)
- `svm` [8]: `model__estimator__C` loguniform(1e-3, 1)
- `mlp` [10]: `hidden_layer_sizes` [(64,), (128,), (128, 64)]; `alpha` loguniform(1e-5, 1e-2); `learning_rate_init` loguniform(1e-4, 1e-2)

Procedure: tune each model; save `cv_results_`; save best estimator with `joblib` (G11 caching); build `default_vs_tuned_cv.csv` (CV PR-AUC default vs tuned, and the difference). Reduce `n_iter` only if one model exceeds roughly 25 minutes, and log it. Total budget on a laptop is about 1-2 hours.

Markdown must state: which parameters were tuned, **why each was chosen** (e.g. `max_depth`/`min_samples_leaf` control overfitting; `C` is regularization strength; `learning_rate` and `n_estimators` trade off), the metric used (PR-AUC because of imbalance), and **how tuning changed performance** (cite the numbers, including honest "tuning barely helped" if so).

**Verification**
- `best_*.joblib` exist for all 7 models and reload and predict.
- Tuning used `groups=g_train` and no test data (assert the test frame is not in scope of the tuning function arguments).
- `default_vs_tuned_cv.csv` has 7 rows; best-params table non-empty.
- Best CV PR-AUC is at least the default CV PR-AUC minus 0.005 for each model (tuning should not clearly hurt; if it does, investigate).
- Markdown covers parameters, reasons, and effect for each model.

**Agent Prompt**
```text
Execute STEP 9. Tune the 7 models with RandomizedSearchCV exactly as specified (grouped
StratifiedGroupKFold, scoring=average_precision, training data only, random_state=42), cache
the best pipelines with joblib, save tuning tables, and plot default vs tuned CV PR-AUC.
Write markdown explaining the parameters changed, why they were chosen, and how tuning
affected performance using the real numbers. Smoke-test in FAST_MODE first, then run the full
search. Run Step 9 verification, save_verification(9), update progress.md, fix until it
passes.
```

---

### STEP 10: Decision-threshold selection (training data only)

**Goal:** choose operating thresholds without touching the test set.
**Deliverables:** `outputs/tables/thresholds.csv`; figure `10_threshold_curves.png`.

**Specification**
- For each tuned model: out-of-fold probabilities
  `oof = cross_val_predict(best, X_train, y_train, groups=g_train, cv=group_cv, method="predict_proba")[:, 1]`.
- `best_threshold(y, p, beta)` maximizes F-beta over the precision-recall curve (`beta=1` gives `t_f1`, `beta=2` gives `t_f2`).
- Save per model: `t_default=0.5`, `t_f1`, `t_f2`, and OOF recall/precision at each.
- Markdown: why the default 0.5 is inappropriate under imbalance, why F2 (recall-weighted) fits a clinical setting, and the cost trade-off (more false alarms).

**Verification**
- Thresholds lie in (0, 1) for all models; `t_f2 <= t_f1 + 0.05` is expected (F2 favors recall) and is only logged, not enforced.
- No test data used (assert).
- OOF recall at `t_f2` is at least OOF recall at `t_f1` for each model.

**Agent Prompt**
```text
Execute STEP 10. For each tuned model compute out-of-fold training probabilities with the
grouped CV, choose t_f1 and t_f2 on those OOF predictions only, save thresholds.csv and the
threshold-curve figure, and explain the clinical reasoning in markdown. Run Step 10
verification, save_verification(10), update progress.md, fix until it passes.
```

---

### STEP 11: Final test evaluation and model comparison (brief Sections 13-14)

**Goal:** the one-time, confirmatory evaluation on the held-out test set.
**Deliverables:** `evaluate.py`; `outputs/tables/test_results.csv`, `test_results_ci.csv`; figures `11_*.png`.

**Specification**
- `evaluate(y, proba, thr)` returns: accuracy, balanced accuracy, precision, recall, **specificity** (`tn/(tn+fp)`), F1, F2, MCC, ROC-AUC, PR-AUC, `tn, fp, fn, tp`, threshold.
- Evaluate baselines and the 7 tuned models on the test set at `t_default` and at `t_f2` (the report's main operating point). Two result tables:
  **Table A (threshold-free):** ROC-AUC and PR-AUC per model.
  **Table B (operating points):** all metrics at the two thresholds.
- **Bootstrap 95% CI** (1000 resamples, resampling **patients** or rows; state which) for PR-AUC, ROC-AUC, recall (at `t_f2`) of the best 3 models.
- "Best model" is the model with the highest **CV PR-AUC from Step 9**; also report the test ranking and note any disagreement.
- Figures: (1) grouped bar chart of key metrics per model; (2) confusion matrices (counts and row-normalized) for all models at `t_f2` in a grid; (3) ROC curves overlay with the diagonal; (4) precision-recall curves overlay with a horizontal line at the prevalence; (5) tuned vs default test comparison (optional); (6) calibration curves for the best 3 models (optional).
- Markdown: explain the results in own words using the real numbers (template: "XGBoost achieved PR-AUC of X versus Y for Logistic Regression and Z for the baseline, which indicates ..."). Discuss why accuracy is misleading, why recall and PR-AUC matter, overfitting (train vs test gap), and whether the differences between top models are within the confidence intervals.

**Verification**
- Test set evaluated exactly once per final model (no test-based refitting); assert the models were loaded from Step 9 caches.
- Table has all required columns (accuracy, precision, recall, specificity, F1, ROC-AUC, PR-AUC, confusion counts) for baselines plus 7 models.
- Confusion counts sum to `len(y_test)` for each model.
- Baseline majority recall equals 0; at least one ML model has PR-AUC greater than the baseline PR-AUC plus 0.02 (otherwise report honestly that no model beat the baseline and investigate for bugs).
- All 4 required plot types exist.

**Agent Prompt**
```text
Execute STEP 11. Load the tuned models and thresholds from Steps 9-10, evaluate baselines and
all models on the held-out test set once, produce Table A and Table B, bootstrap CIs for
the top 3 models, and the required figures (metric bars, confusion matrices, ROC, PR). Write
the interpretation in markdown from the real numbers. Never refit or retune on test data.
Run Step 11 verification, save_verification(11), update progress.md, fix until it passes.
```

---

### STEP 12: Error and subgroup analysis

**Goal:** understand failures and check fairness on sensitive attributes.
**Deliverables:** `outputs/tables/error_analysis.csv`, `subgroup_metrics.csv`; figures `12_*.png`.

**Specification** (best model by CV PR-AUC, at `t_f2`)
- Compare feature distributions of false negatives vs true positives, and false positives vs true negatives (e.g. `number_inpatient`, `time_in_hospital`, `age_mid`, `discharge` group); table plus 2-3 plots.
- Predicted probability histogram split by true class; an estimated "alert rate" (fraction of patients flagged) and number needed to evaluate (flagged per true readmission caught).
- **Subgroup metrics** by `gender`, `race` (merge groups smaller than 300 into "Other" and flag small n), and age band (<30, 30-60, >60): sample size, prevalence, flag rate, recall, precision, PR-AUC.
- Markdown: honest discussion of where the model fails and whether subgroup gaps exist (differences in recall are descriptive; do not over-claim given sample size).

**Verification**
- Error table contains FN/FP/TP/TN counts that match the Step 11 confusion matrix for the same model and threshold (assert equality).
- Subgroup table covers all three attributes; no subgroup has fewer than 30 rows (merge otherwise).
- At least 3 figures and interpretation cells exist.

**Agent Prompt**
```text
Execute STEP 12. For the best model at the t_f2 threshold, do the error analysis and
subgroup (gender, race, age band) performance analysis described, save tables and figures,
and write cautious, evidence-based interpretation. Run Step 12 verification,
save_verification(12), update progress.md, fix until it passes.
```

---

### STEP 13: Feature importance and interpretation (brief Section 15)

**Goal:** explain which features drive predictions and what that means clinically.
**Deliverables:** `interpret.py`; `outputs/tables/permutation_importance.csv`, `lr_odds_ratios.csv`, `shap_summary.csv`; figures `13_*.png`.

**Specification**
- **Permutation importance on raw columns** (the pipeline accepts raw columns, so the importance is per original feature): `permutation_importance(best_pipeline, X_test_sample, y_test_sample, scoring="average_precision", n_repeats=5, random_state=42, n_jobs=-1)` with a sample of up to 10,000 test rows; bar chart of the top 15 with error bars.
- **Model-native importance** for the best tree-based model (`feature_importances_` aggregated or top 20).
- **Logistic Regression coefficients as odds ratios** (`exp(coef)`) for the top 15 positive and negative features, using `get_feature_names_out`.
- **SHAP** on the best tree-based model (XGBoost or HGB): `TreeExplainer` on the transformed test sample (about 3,000 rows); beeswarm summary and bar plot; one local explanation example (a high-risk patient). If `shap` fails, document it and rely on permutation importance.
- Markdown: explain the top features in the **clinical context** (e.g. prior inpatient visits, number of diagnoses, discharge disposition, time in hospital, medication change, diagnosis group, A1C testing) and state that importance indicates association for prediction, **not causation**.

**Verification**
- Permutation importance table has one row per raw input feature; top-15 plot exists.
- Odds-ratio table exists with finite values.
- SHAP plots exist (or the documented fallback is logged).
- Agreement check: print the overlap among the top 10 features across permutation, native and SHAP rankings, and discuss it.

**Agent Prompt**
```text
Execute STEP 13. Compute permutation importance on raw features, native importance, logistic
regression odds ratios and SHAP for the best tree model using test data only for
post-hoc explanation. Save tables and plots, and write clinical-context interpretation that
states importance is not causation. Run Step 13 verification, save_verification(13), update
progress.md, fix until it passes.
```

---

### STEP 14: Sensitivity experiments (optional but recommended)

**Goal:** show robustness of conclusions. Skip only if time is short; log it.
**Deliverables:** `outputs/tables/sensitivity.csv`.

**Specification** (best model only, CV on training; test only for the final row)
1. Class weights (main) vs `SMOTE` inside an `imblearn.pipeline.Pipeline` (resampling on training folds only).
2. All encounters vs **one encounter per patient** (first encounter) to show the effect of repeated patients.
3. Without the `discharge` group feature or without prior-visit features (ablation) to see their contribution.
- Markdown: what changed, and whether conclusions hold.

**Verification**
- Table has at least 3 variants with CV PR-AUC mean and std.
- SMOTE appears only inside the pipeline (assert via `imblearn` Pipeline class in the code).

**Agent Prompt**
```text
Execute STEP 14. Run the three sensitivity experiments on the best model using training CV
only, with any resampling inside an imblearn Pipeline. Save sensitivity.csv and write short
interpretation. Run Step 14 verification, save_verification(14), update progress.md. If
skipped due to time, log "SKIPPED" with the reason.
```

---

### STEP 15: Answer the project questions; limitations; future work (brief Sections 16 and 23)

**Deliverables:** notebook Section 15; `outputs/tables/project_questions_answers.md`.

**Specification**
- **Q1:** Can the data predict 30-day readmission? Evidence: best ROC-AUC and PR-AUC with CIs versus baselines (a no-skill PR-AUC equals the prevalence). Give an honest verdict (published results on this dataset are typically modest, commonly around 0.6-0.7 ROC-AUC; verify against your own numbers and literature before claiming).
- **Q2:** Which model is best? Compare on several metrics, mention CV-based selection, CI overlap, and the trade-off between recall and precision at the chosen threshold.
- **Q3:** Which features matter, clinically meaningful? Reference Step 13 outputs.
- **Limitations (list at least 8, evidence-based):** single data source from US hospitals 1999-2008 (age of data, not Pakistan); readmission only to the same system; modest signal; missing data (`payer_code`, `medical_specialty`); no social or detailed clinical variables; label noise; one train/test split (mitigated with CIs); SVM calibration CV not patient-grouped; sensitive attributes and potential bias; no external validation; no deployment.
- **Future improvements (at least 6):** more recent/external data, richer features (labs, notes), deep learning/tabular transformers, cost-sensitive learning and decision-curve analysis, explainable AI deployment, calibration improvements, real-time deployment, external validation in local (Pakistani) hospitals.

**Verification**
- Each answer cites at least 2 concrete numbers present in the result tables (regex check that digits appear and they match a value in `test_results.csv` within rounding).
- At least 8 limitations and 6 future improvements listed.

**Agent Prompt**
```text
Execute STEP 15. Write the answers to the three project questions using only numbers from the
saved result tables, list at least 8 limitations and 6 future improvements, and save
project_questions_answers.md. Run Step 15 verification, save_verification(15), update
progress.md, fix until it passes.
```

---

### STEP 16: Report materials (the student writes the report)

**Goal:** give the student everything needed to write an original report quickly and correctly (G15).
**Deliverables:** `Report/report_fact_sheet.md`, `Report/report_outline.md`, `Report/references_verified.csv`, `Report/search_log.md`, `Report/figures/` (renamed `Fig01...`), `Report/tables/` (CSV), a LaTeX/Word-ready results table.

**Specification**
- **Fact sheet:** every number the report needs (dataset size, cleaning counts, prevalence, split sizes, missing %, final features count, model hyperparameters, CV and test metrics, CIs, thresholds, top features, runtime, environment versions) in tidy tables with the **source file** of each number.
- **Outline** (word targets from the brief): Title; Abstract 150-250; Introduction 500-700; Related Work 800-1,200; Methodology 1,000-1,500 (dataset, preprocessing, split, models, training, environment); Evaluation 500-800; Results 800-1,200; Conclusion and Future Improvements 400-600; References (IEEE, at least 15, recommended 20+). Under each heading list: the points to cover, which figure/table to insert, and which fact-sheet rows to use. **No finished prose.**
- **Reference protocol:**
  1. Search Google Scholar, IEEE Xplore, PubMed, arXiv, Scopus-indexed venues with queries such as "30-day readmission prediction diabetes machine learning", "hospital readmission prediction gradient boosting", "Diabetes 130-US hospitals readmission", "SHAP readmission prediction", "class imbalance readmission", "patient-level data leakage readmission", "HbA1c readmission".
  2. Prefer 2024-2026; include at least 3 from 2026 where available; include the original paper (Section 1) and the dataset citation.
  3. **Verify every item** with a live lookup (DOI via `https://doi.org/<DOI>` or `https://api.crossref.org/works/<DOI>`, or the publisher page): confirm title, authors, venue, year match. Record in `references_verified.csv` with columns `ref_no, ieee_citation, doi, year, verified_on, verification_method, relevance_note (what method, dataset, findings, limitation, link to this project)`.
  4. If no internet: write only the two Section 1 entries and fill `search_log.md` with the queries for the student to run; mark the rest `TO FIND`. **Never write a reference from memory.** No websites as substitutes for scholarly sources.
- Remind the student: similarity must be under 10%, cite everything, and write in their own words.

**Verification**
- Fact sheet exists with every number tagged with a source file; spot-check 10 numbers against the result tables (assert equal).
- Outline contains all 9 headings with correct word ranges.
- `references_verified.csv` contains only rows with a non-empty `verification_method`; the Strack paper and dataset citation are present.
- No file in `Report/` contains drafted paragraphs longer than 3 sentences outside the outline bullets.

**Agent Prompt**
```text
Execute STEP 16. Build the report fact sheet, the report outline (headings with word ranges,
points to cover, figures/tables to insert, no finished prose), copy and number figures and
tables into Report/, and run the reference-finding protocol: only add references you have
verified through a live DOI/Crossref/publisher lookup; otherwise leave them as TO FIND with the
search queries logged. Never fabricate or recall references from memory. Run Step 16
verification, save_verification(16), update progress.md, fix until it passes.
```

---

### STEP 17: Presentation (brief Sections 26-27)

**Goal:** a 15-slide, 7-10 minute deck with real results, plus a demo script.
**Deliverables:** `Presentation/ML_Project_Presentation.pptx`, `Presentation/demo_script.md`.

**Specification** (use `python-pptx`, 16:9, one consistent theme, large fonts)
Slides: 1 Title, 2 Problem Statement, 3 Objectives and Questions, 4 Dataset, 5 EDA, 6 Preprocessing, 7 ML Models, 8 Evaluation Metrics, 9 Results (table), 10 Model Comparison (chart), 11 Important Features, 12 Key Findings, 13 Limitations, 14 Future Improvements, 15 Conclusion.
- At most 5 bullets per slide, each at most 90 characters; one figure per slide where relevant (from `outputs/figures`); **speaker notes** with 3-5 talking points per slide (so the student explains rather than reads).
- All numbers pulled from the fact sheet/tables programmatically.
- `demo_script.md`: the live-demo order (open notebook, load data, show cleaning, show pipeline, run a quick prediction on a few test rows, show metrics, show one plot) with timings, plus 25 likely viva questions and where in the notebook each answer lives (cover: leakage, group split, imbalance, why PR-AUC, why recall/F2, threshold choice, each model, tuning, SHAP, limitations, sensitive attributes).

**Verification**
- Exactly 15 slides; every slide has a title and notes.
- No bullet over 90 characters; at most 5 bullets per slide; all image files exist and are embedded.
- If LibreOffice is available, convert to PDF and rasterize 2-3 slides to check there is no text overflow; otherwise log "visual check skipped".
- `demo_script.md` contains at least 25 questions.

**Agent Prompt**
```text
Execute STEP 17. Generate the 15-slide PPTX with python-pptx using real figures and numbers
from the result tables, add speaker notes, and write demo_script.md with the demo order and
25 viva questions mapped to notebook sections. Run Step 17 verification,
save_verification(17), update progress.md, fix until it passes.
```

---

### STEP 18: Reproducibility, packaging and final audit (brief Sections 17-18)

**Goal:** a ZIP the student can submit and re-run.
**Deliverables:** `requirements.txt`, `README.md`, finalized `Links.txt` and `Dataset_Information.txt`, `Code/Python_Files/run_all.py`, `Code/outputs/verification/FINAL_REPORT.md`, `<GROUP_NAME>_ML_Project.zip`.

**Specification**
1. `requirements.txt` from installed versions (`pip freeze` filtered to the libraries used, with versions).
2. `README.md`: title; author(s) (Hussnain Majeed; add partner if any); problem and dataset with link/DOI/license; folder tour; how to set up and run (`pip install -r requirements.txt`; download data; `jupyter notebook`; or `python Code/Python_Files/run_all.py`); `FAST_MODE` and `FORCE_RETRAIN` explained; approximate runtime and hardware; preprocessing steps, model parameters, evaluation procedure, results summary table; seeds; known limitations; how the ZIP maps to the brief.
3. `run_all.py` executes Steps 2-15 headlessly and writes all outputs.
4. **Clean-run test:** `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 Code/ML_Project.ipynb` with `FORCE_RETRAIN=False` completes with no error; then run once from scratch with `FORCE_RETRAIN=True` (timed) and confirm the headline metrics match the cached results within 1e-6 (determinism).
5. **Leakage audit script** (`verify.py`): grep the code and notebook for `fit(`/`fit_transform(` applied to anything derived from `X_test`; assert `patient_nbr` is not a feature; assert Section 5 cells reference only train data; assert thresholds and hyperparameters were chosen without test data.
6. **Traceability check** (`verify.py`): every item below maps to an existing artifact; the report is **not generated by the agent** and is flagged `STUDENT TO WRITE`.

| Brief section | Artifact |
|---|---|
| 3 Topic (problem, objectives, target, features, type, 2-3 questions) | Section 1 of this guide; notebook Section 1 |
| 4 Dataset requirements and source | `Dataset_Information.txt`, `Links.txt`, Step 1 checks |
| 5 Python / notebook | `ML_Project.ipynb`, `Python_Files/` |
| 6 Loading and understanding | notebook Section 2 |
| 7 EDA with interpreted graphs | notebook Section 5 |
| 8 Preprocessing and leakage | notebook Section 6, `features.py`, Step 6 leakage test |
| 9 Train-test split | notebook Section 4 (group split, reason given) |
| 10 At least 5 models | Step 8 (7 models) |
| 11 Baseline | Step 7 |
| 12 Tuning | Step 9 |
| 13-14 Evaluation, comparison, plots | Step 11 |
| 15 Feature importance | Step 13 |
| 16 Final project questions | Step 15 |
| 17 Reproducibility | `requirements.txt`, `README.md`, caches, seeds |
| 18 ZIP structure | folder tree plus ZIP check |
| 19-24 Report, IEEE references | `Report/` materials (student writes the PDF) |
| 25 Academic integrity | G5, G6, G15 |
| 26-27 Presentation and demo | Step 17 |

7. **Packaging:** zip as `<GROUP_NAME>_ML_Project.zip` preserving the Section 3 structure; exclude `__pycache__`, `.ipynb_checkpoints`, large intermediate files; keep the final ZIP under 100 MB unless the instructor says otherwise (drop `outputs/models` except the best model and note it in the README if needed). Add a placeholder note in `Report/` if `ML_Project_Report.pdf` is not present yet.
8. Write `FINAL_REPORT.md`: progress ledger summary, all check results, deviations, a list of **student to-dos** (write the report; verify and add at least 15 references including at least 3 from 2026 where available; add Google Drive presentation/video link to `Links.txt`; set `GROUP_NAME`; rehearse the demo; check similarity under 10%).

**Verification**
- Clean execution passes; metrics reproduce; leakage audit passes; every row of the traceability table is present (except the report PDF, flagged).
- ZIP opens, has the exact Section 3 tree, size reported.
- `progress.md` shows PASS (or documented FAIL/SKIPPED) for Steps 0-17.

**Agent Prompt**
```text
Execute STEP 18. Create requirements.txt from the installed versions, write README.md,
run_all.py and the leakage audit and traceability checks in verify.py, run the clean
end-to-end notebook execution and the determinism check, finalize Links.txt and
Dataset_Information.txt, build the ZIP with the exact structure in Section 3, and write
FINAL_REPORT.md with deviations and the student to-do list. Run Step 18 verification,
save_verification(18), update progress.md, fix until it passes, then print the final
traceability report.
```

---

## 6. Appendix A: Notebook cell conventions

1. Markdown cell: **What and why**, then code cell, then output, then a markdown cell starting `**Interpretation**` (for plots and tables).
2. Keep each code cell under about 25 lines; call module functions for anything longer.
3. Print shapes after every transformation.
4. Put `FAST_MODE`/`FORCE_RETRAIN` flags in the first code cell with a comment describing them.
5. The last notebook cell prints environment versions and total runtime.

## 7. Appendix B: Known pitfalls (check these first when debugging)

- Reading the CSV without `keep_default_na=False` turns the category `"None"` into NaN.
- `patient_nbr` used as a feature, or a random (non-group) split, gives inflated scores.
- Fitting the scaler/encoder/imputer before splitting is leakage; always use the pipeline.
- `class_weight` is unsupported by `MLPClassifier`; use thresholding.
- RBF `SVC` is too slow on this dataset; use calibrated `LinearSVC`.
- `diag_*` codes include `V`/`E` prefixes and decimals as strings; handle with `icd9_group`.
- Choosing the "best" model by test score is leakage; use CV PR-AUC.
- Reporting accuracy alone is misleading with about 11% positives.
- SHAP on all rows is slow; use a sample of about 3,000.
- `OneHotEncoder` parameter names changed across versions (`sparse_output` replaces `sparse`).

## 8. Appendix C: Definition of done

All steps PASS (or documented), notebook runs end to end, results reproducible with seed 42, every plot interpreted, the ZIP assembled, `FINAL_REPORT.md` printed, and the student to-do list delivered: the **student** writes the report, verifies the references and rehearses the viva.
