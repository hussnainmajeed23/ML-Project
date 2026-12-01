"""Write Step 18 handoff files using installed versions and saved results."""
from __future__ import annotations

import csv
import platform
import re
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import config

PACKAGES = [
    "numpy", "pandas", "matplotlib", "seaborn", "scipy", "scikit-learn",
    "xgboost", "imbalanced-learn", "shap", "joblib", "jupyter", "nbconvert",
    "nbformat", "python-pptx", "ipykernel",
]


def requirements_text() -> str:
    lines = []
    for package in PACKAGES:
        try:
            lines.append(f"{package}=={version(package)}")
        except PackageNotFoundError:
            raise RuntimeError(f"Required project dependency is not installed: {package}")
    return "\n".join(lines) + "\n"


def csv_rows(name: str) -> list[dict[str, str]]:
    with (config.TAB / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def make_readme() -> str:
    results = csv_rows("test_results_table_a.csv")
    params = csv_rows("best_params.csv")
    default_cv = csv_rows("default_cv.csv")
    split = csv_rows("split_summary.csv")
    env = csv_rows("environment.csv")
    env_map = {r.get("package", r.get("Package", "")): r.get("version", r.get("Version", "")) for r in env}
    fit_rows = "\n".join(
        f"| {r['model_name']} | {float(r['pr_auc']):.4f} | {float(r['roc_auc']):.4f} |" for r in results
    )
    train = next(r for r in split if r["Partition"].startswith("Train"))
    test = next(r for r in split if r["Partition"].startswith("Test"))
    top_params = next(r for r in params if r["model"] == "xgb")
    tuning_seconds = sum(float(r["tuning_time_sec"]) for r in params)
    tuning_minutes = tuning_seconds / 60
    default_cv_minutes = sum(float(r["total_time_sec"]) for r in default_cv) / 60
    os_text = f"{platform.system()} {platform.release()}"
    cpu = platform.processor() or "CPU model not reported by the operating system"
    packages_text = ", ".join(f"{name} {ver}" for name, ver in env_map.items() if name and ver)
    parameter_rows = "\n".join(
        f"| {row['model']} | {float(row['best_pr_auc']):.4f} | `{re.sub(r'np\\.float64\\(([^)]+)\\)', r'\\1', row['best_params'])}` |"
        for row in params
    )
    return f"""# Comparative Analysis of Machine Learning Models for Diabetic Readmission Prediction

**Author(s):** Hussnain Majeed (add partner name if applicable)  
**Project type:** supervised binary classification with imbalanced outcomes

## Problem and dataset

This project predicts whether an encounter in the Diabetes 130-US Hospitals dataset is followed by readmission within 30 days. The target is 1 when the source value is `<30`, and 0 for `>30` or `NO`. The prediction point is discharge.

Dataset: [UCI Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008), DOI [10.24432/C5230J](https://doi.org/10.24432/C5230J), CC BY 4.0. Retain attribution to the dataset creators.

## Folder tour

- `Code/ML_Project.ipynb`: explained, executable project notebook.
- `Code/Python_Files/`: preprocessing, models, evaluation, interpretation, verification and runner modules.
- `Code/outputs/`: figures, tables, data caches, fitted models and verification logs.
- `Dataset/`: raw data, ID mapping and dataset metadata.
- `Report/`: source-tagged fact sheet, outline, verified references and copied figures/tables. The report PDF is **STUDENT TO WRITE**.
- `Presentation/`: 15-slide presentation and timed demo/viva guide.

## Setup and run

Use Python 3.12 and install the pinned dependencies:

```powershell
python -m pip install -r requirements.txt
jupyter notebook Code/ML_Project.ipynb
```

The two dataset CSV files are included in `Dataset/`. Alternatively, obtain them from the UCI link above and place them at `Dataset/diabetic_data.csv` and `Dataset/IDS_mapping.csv`.

Run the notebook headlessly from the project root:

```powershell
python Code/Python_Files/run_all.py
```

`FAST_MODE=True` uses a patient-level 10% sample and small search budgets for smoke checks; do not report those outputs as final results. `FORCE_RETRAIN=False` (default) reuses cached artifacts. Set environment flags to change these settings in PowerShell:

```powershell
$env:ML_FAST_MODE = 'True'   # optional smoke run only
$env:ML_FORCE_RETRAIN = 'True'
python Code/Python_Files/run_all.py
```

The uncached model search is compute intensive. Recorded Step 8 default CV took {default_cv_minutes:.1f} minutes and Step 9 tuning took {tuning_minutes:.1f} minutes in total on the original run; OOF threshold selection and later analyses add time. A full rebuild can therefore take more than 80 minutes. Recorded environment: {os_text}, {cpu}, {platform.python_version()}, {packages_text}.

Before packaging, set `ML_GROUP_NAME` to the assigned group label and run `python Code/Python_Files/package_project.py`; the default archive prefix is `GroupXX`.

## Method and evaluation

Cleaning removes invalid gender rows, encounters ending in death/hospice, the encounter ID, the very high-missingness `weight` field and zero-variance columns. `patient_nbr` is used only for grouped splitting and never as a predictor. Imputation, feature engineering, winsorization, scaling, categorical encoding and variance filtering are contained in a training-only pipeline. The data are partitioned by patient, with {int(train['Encounters']):,} training encounters and {int(test['Encounters']):,} held-out test encounters. Grouped five-fold CV and average precision guide tuning; F2 thresholds are selected from training-only out-of-fold probabilities. The test set is reserved for confirmatory metrics and cluster-bootstrap uncertainty.

Seven candidate models are compared with three baselines. Their training-fold best configurations are listed below from `Code/outputs/tables/best_params.csv`. Random Forest has the highest held-out PR-AUC in this run, closely followed by XGBoost.

| Model | Best grouped-CV PR-AUC | Best parameters |
|---|---:|---|
{parameter_rows}

| Model | Test PR-AUC | Test ROC-AUC |
|---|---:|---:|
{fit_rows}

Random seed: 42 for splits, grouped folds, model searches and sampling. Scores are modest and do not establish clinical benefit.

## Limitations and student handoff

The project uses one historical U.S. dataset and has no external validation, prospective evaluation or causal analysis. Administrative fields and missing data limit clinical detail; subgroup results and small differences have uncertainty. Reassess performance and calibration before any clinical use.

Before submission, set the group name, add the presentation/video link to `Links.txt`, write the report in your own words, check that similarity is below 10%, and rehearse the demo. The report prose must be written by the student.

The ZIP root follows the brief's Section 3 layout (`Code/`, `Report/`, `Presentation/`, `Dataset/`, `README.md`, and `Links.txt`).
"""


def build() -> None:
    requirements = requirements_text()
    (config.ROOT / "requirements.txt").write_text(requirements, encoding="utf-8")
    (config.ROOT / "Code" / "requirements.txt").write_text(requirements, encoding="utf-8")
    readme = make_readme()
    (config.ROOT / "README.md").write_text(readme, encoding="utf-8")
    (config.ROOT / "Report" / "REPORT_STATUS.md").write_text(
        "# Report status\n\n**STUDENT TO WRITE:** the final report PDF. Use the supplied outline and source-tagged fact sheet; write the prose in your own words.\n",
        encoding="utf-8",
    )
    # Keep the video link as an explicit handoff item until the student has a share URL.
    links = config.ROOT / "Links.txt"
    old = links.read_text(encoding="utf-8") if links.exists() else ""
    if "Google Drive presentation/video link:" not in old:
        old += "\nGoogle Drive presentation/video link: TO BE ADDED BY STUDENT\n"
    links.write_text(old.rstrip() + "\n", encoding="utf-8")


if __name__ == "__main__":
    build()
    print("Wrote root and Code requirements, README, report status placeholder, and finalized link handoff.")
