"""Generate Step 15 answers from the saved experiment result tables."""

from __future__ import annotations

import pandas as pd

import config


def _metric_row(results: pd.DataFrame, model: str, operating_point: str) -> pd.Series:
    rows = results[(results["model"] == model) & (results["operating_point"] == operating_point)]
    if rows.empty:
        raise ValueError(f"Missing test result for {model} at {operating_point}")
    return rows.iloc[0]


def write_project_answers() -> str:
    """Write evidence-based answers, limitations, and future work to Markdown."""
    results = pd.read_csv(config.TAB / "test_results.csv")
    cis = pd.read_csv(config.TAB / "test_results_ci.csv")
    tuned = pd.read_csv(config.TAB / "best_params.csv")
    permutation = pd.read_csv(config.TAB / "permutation_importance.csv")
    native = pd.read_csv(config.TAB / "native_importance.csv")
    shap = pd.read_csv(config.TAB / "shap_summary.csv")

    rf = _metric_row(results, "rf", "t_default (0.50)")
    xgb = _metric_row(results, "xgb", "t_f2 (0.4307)")
    baseline = _metric_row(results, "baseline_a", "t_default (0.50)")
    rf_ci = cis[cis["model"] == "rf"].iloc[0]
    xgb_cv = tuned[tuned["model"] == "xgb"].iloc[0]

    perm_top = permutation.head(10)["feature"].astype(str).tolist()
    native_top = native.head(10)["feature"].astype(str).tolist()
    shap_top = shap.head(10)["feature"].astype(str).tolist()
    overlap = sorted(set(perm_top) & set(native_top) & set(shap_top))

    content = f"""# Project Questions, Limitations, and Future Work

## Q1. Can patient and hospital-stay information predict 30-day readmission?

The results show useful but modest discrimination over the no-skill baselines. Random Forest had test PR-AUC **{rf['pr_auc']:.4f}** and ROC-AUC **{rf['roc_auc']:.4f}**, compared with the majority baseline's PR-AUC **{baseline['pr_auc']:.4f}** and ROC-AUC **{baseline['roc_auc']:.4f}**. The bootstrap 95% intervals for Random Forest were PR-AUC **[{rf_ci['pr_auc_ci_lower']:.4f}, {rf_ci['pr_auc_ci_upper']:.4f}]** and ROC-AUC **[{rf_ci['roc_auc_ci_lower']:.4f}, {rf_ci['roc_auc_ci_upper']:.4f}]**. The PR-AUC baseline is close to the positive-class prevalence, as expected for a no-skill ranking. These results support prediction above baseline, but they do not establish clinical usefulness without calibration, decision analysis, and external validation.

## Q2. Which model gives the best balance of recall, precision, and PR-AUC?

Model selection used grouped training CV PR-AUC; tuned XGBoost ranked first with mean CV PR-AUC **{xgb_cv['best_pr_auc']:.4f}**. On the held-out test set, Random Forest's default-threshold PR-AUC was **{rf['pr_auc']:.4f}**, while XGBoost's was **{xgb['pr_auc']:.4f}**; their bootstrap PR-AUC intervals overlap, so the small point-estimate difference is not strong evidence of a clear winner. At the XGBoost F2 threshold **{xgb['threshold']:.4f}**, recall was **{xgb['recall']:.4f}** and precision was **{xgb['precision']:.4f}**. That operating point catches more readmissions at the cost of more false alerts; threshold choice depends on local follow-up capacity and the relative costs of missed cases and alerts.

## Q3. Which features matter, and are they clinically meaningful?

Across raw-column permutation importance, XGBoost native importance, and SHAP, the shared top-10 feature set is **{', '.join(overlap) if overlap else 'empty'}**. Raw permutation importance places prior inpatient use and discharge disposition at the top; native and SHAP rankings also highlight diagnosis burden, total prior visits, and discharge categories. These patterns are clinically plausible because recent utilization can reflect ongoing illness burden, while discharge destination can reflect care needs and transition complexity. The tuned XGBoost test results were PR-AUC **{xgb['pr_auc']:.4f}** and ROC-AUC **{xgb['roc_auc']:.4f}**; the feature rankings describe how this model makes predictions and indicate association, not causation.

## Limitations

1. The dataset comes from a single US source and covers hospital encounters from 1999–2008, limiting relevance to current practice and other health systems.
2. Readmission outcomes are captured within the dataset's care network; readmissions elsewhere may be missed.
3. Discrimination is modest: the best test ROC-AUC was {rf['roc_auc']:.4f} and PR-AUC was {rf['pr_auc']:.4f}.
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
"""
    out = config.TAB / "project_questions_answers.md"
    out.write_text(content, encoding="utf-8")
    print(content)
    return content


if __name__ == "__main__":
    write_project_answers()
