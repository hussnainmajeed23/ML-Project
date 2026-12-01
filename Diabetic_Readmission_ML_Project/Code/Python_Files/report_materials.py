"""Build Step 16 report aids from project artifacts and live-verified citations."""

from __future__ import annotations

import csv
import json
import re
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

import config


REPORT = config.ROOT / "Report"
REPORT_FIG = REPORT / "figures"
REPORT_TAB = REPORT / "tables"
VERIFIED_ON = "2026-11-15"


# Citation fields and verification URLs were checked against the live sources listed
# in search_log.md; no entries here were recalled from memory.
REFERENCES = [
    {
        "ref_no": 1,
        "ieee_citation": 'J. Clore, K. Cios, J. DeShazo, and B. Strack, “Diabetes 130-US Hospitals for Years 1999–2008,” UCI Machine Learning Repository, 2014, doi: 10.24432/C5230J.',
        "doi": "10.24432/C5230J", "year": 2014,
        "verification_method": "Live UCI repository landing page; dataset title, creator list, year, DOI, and license matched (https://archive.ics.uci.edu/dataset/296).",
        "relevance_note": "Dataset source, provenance, and license for this project; repository documentation describes the cohort and predictor fields.",
    },
    {
        "ref_no": 2,
        "ieee_citation": 'B. Strack, J. P. DeShazo, C. Gennings, J. L. Olmo, S. Ventura, K. J. Cios, and J. N. Clore, “Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records,” BioMed Research International, vol. 2014, Art. no. 781670, 2014, doi: 10.1155/2014/781670.',
        "doi": "10.1155/2014/781670", "year": 2014,
        "verification_method": "Live Wiley publisher page and PubMed record; title, seven authors, journal, year, article number, and DOI matched (https://onlinelibrary.wiley.com/doi/10.1155/2014/781670; https://pubmed.ncbi.nlm.nih.gov/24804245/).",
        "relevance_note": "Original study associated with the dataset; background on HbA1c testing, diabetes medication changes, and readmission outcomes.",
    },
    {
        "ref_no": 3,
        "ieee_citation": 'S. S. Salim and A. A. Ibrahim, “A machine learning approach for predicting 30-day hospital readmission in patients with diabetes,” Healthcare, vol. 14, no. 9, Art. no. 1185, 2026, doi: 10.3390/healthcare14091185.',
        "doi": "10.3390/healthcare14091185", "year": 2026,
        "verification_method": "Live PubMed record and MDPI publisher page; title, authors, journal, year, volume/issue/article number, and DOI matched (https://pubmed.ncbi.nlm.nih.gov/42121627/; https://www.mdpi.com/2227-9032/14/9/1185).",
        "relevance_note": "Direct comparison on the same UCI diabetes dataset; uses nested CV, calibration, bootstrap uncertainty, decision curves, and SHAP, offering a recent methodological comparator.",
    },
    {
        "ref_no": 4,
        "ieee_citation": 'H. Raman and K. Somasundaram, “Explainability in forecasting hospital readmissions with machine learning,” Hospital Topics, pp. 1–9, 2026, doi: 10.1080/00185868.2026.2725165.',
        "doi": "10.1080/00185868.2026.2725165", "year": 2026,
        "verification_method": "Live Taylor & Francis publisher page and PubMed record; title, displayed authors, journal, online publication date, and DOI matched (https://www.tandfonline.com/doi/full/10.1080/00185868.2026.2725165; https://pubmed.ncbi.nlm.nih.gov/42691955/).",
        "relevance_note": "Applies SHAP and LIME to the same Diabetes 130-US Hospitals data; relevant comparison for interpretation and label-imbalance discussion.",
    },
    {
        "ref_no": 5,
        "ieee_citation": 'T. Zhang, “Leveraging a machine learning model to predict hospital readmission risk: Integrating clinical and social determinants of health data,” Frontiers in Public Health, vol. 14, Art. no. 1754585, 2026, doi: 10.3389/fpubh.2026.1754585.',
        "doi": "10.3389/fpubh.2026.1754585", "year": 2026,
        "verification_method": "Live Frontiers publisher article and PubMed record; title, author, journal, publication date, volume/article number, and DOI matched (https://www.frontiersin.org/journals/public-health/articles/10.3389/fpubh.2026.1754585/full; https://pubmed.ncbi.nlm.nih.gov/42100518/).",
        "relevance_note": "Recent 30-day readmission study showing how social determinants may complement clinical predictors; informs this project's data limitations and future-work discussion.",
    },
    {
        "ref_no": 6,
        "ieee_citation": 'L. F. Rodrigues, R. N. Goulart, L. C. Siqueira, G. P. Messenburger, V. M. Silva, F. M. Delpino, F. S. Kremer, and B. P. Nunes, “A systematic review of machine learning models to predict hospital readmission, length of stay, and mortality,” IRBM, vol. 47, no. 5, Art. no. 100961, 2026, doi: 10.1016/j.irbm.2026.100961.',
        "doi": "10.1016/j.irbm.2026.100961", "year": 2026,
        "verification_method": "Live Elsevier ScienceDirect article metadata and article record; title, eight authors, journal, 2026 issue, article number, and DOI matched (https://www.sciencedirect.com/science/article/pii/S1959031826000345).",
        "relevance_note": "Recent review of readmission and related hospital prediction work; highlights validation, calibration, and social-feature reporting gaps relevant to limitations.",
    },
    {
        "ref_no": 7,
        "ieee_citation": 'O. G. Emi-Johnson and K. J. Nkrumah, “Predicting 30-day hospital readmission in patients with diabetes using machine learning on electronic health record data,” Cureus, vol. 17, no. 4, Art. no. e82437, 2025, doi: 10.7759/cureus.82437.',
        "doi": "10.7759/cureus.82437", "year": 2025,
        "verification_method": "Live PubMed record; title, authors, journal, date, volume/issue/article number, and DOI matched (https://pubmed.ncbi.nlm.nih.gov/40385730/).",
        "relevance_note": "Uses the same 101,766-encounter diabetes dataset and compares LR, RF, XGBoost, and neural models with SHAP; a direct prior-work comparison.",
    },
    {
        "ref_no": 8,
        "ieee_citation": 'D. Halac, C. Cocucci, and S. Camerlingo, “Predictive machine learning model for 30-day hospital readmissions in a tertiary healthcare setting,” Bioinformatics Advances, vol. 5, no. 1, Art. no. vbaf121, 2025, doi: 10.1093/bioadv/vbaf121.',
        "doi": "10.1093/bioadv/vbaf121", "year": 2025,
        "verification_method": "Live PubMed record and Oxford Academic publisher page; title, authors, journal, year, volume/article number, and DOI matched (https://pubmed.ncbi.nlm.nih.gov/40502443/; https://academic.oup.com/bioinformaticsadvances/article/5/1/vbaf121/8145567).",
        "relevance_note": "A contemporary single-center readmission model reporting calibration and decision-curve analysis; useful contrast for external validity and clinical utility.",
    },
    {
        "ref_no": 9,
        "ieee_citation": 'Y. Sharma, C. Thompson, A. A. Mangoni, R. Shahi, C. Horwood, and R. Woodman, “Performance of machine learning models in predicting 30-day general medicine readmissions compared to traditional approaches in Australian hospital setting,” Healthcare, vol. 13, no. 11, Art. no. 1223, 2025, doi: 10.3390/healthcare13111223.',
        "doi": "10.3390/healthcare13111223", "year": 2025,
        "verification_method": "Live publisher PDF; title, six authors, journal, publication date, volume/issue/article number, and DOI matched (https://www.mdpi.com/2227-9032/13/11/1223).",
        "relevance_note": "Compares ML to logistic regression and LACE for 30-day readmission in current Australian hospital data; shows results depend on cohort and ML need not always win.",
    },
    {
        "ref_no": 10,
        "ieee_citation": 'L. Lim, M. Kim, K. Cho, D. Yoo, D. Sim, H. G. Ryu, and H.-C. Lee, “Multicenter validation of a machine learning model to predict intensive care unit readmission within 48 hours after discharge,” eClinicalMedicine, vol. 81, Art. no. 103112, 2025, doi: 10.1016/j.eclinm.2025.103112.',
        "doi": "10.1016/j.eclinm.2025.103112", "year": 2025,
        "verification_method": "Live PMC full-text article; title, author list, journal, year, volume/article number, and DOI matched (https://pmc.ncbi.nlm.nih.gov/articles/PMC11872568/).",
        "relevance_note": "Demonstrates internal and external multicenter validation for ICU readmission; informs why this project's single held-out split is not external validation.",
    },
    {
        "ref_no": 11,
        "ieee_citation": 'K. G. M. Moons et al., “PROBAST+AI: An updated quality, risk of bias, and applicability assessment tool for prediction models using regression or artificial intelligence methods,” BMJ, vol. 388, Art. no. e082505, 2025, doi: 10.1136/bmj-2024-082505.',
        "doi": "10.1136/bmj-2024-082505", "year": 2025,
        "verification_method": "Live BMJ publisher record and PubMed record; title, first author/team, journal, publication date, article number, and DOI matched (https://www.bmj.com/content/388/bmj-2024-082505; https://pubmed.ncbi.nlm.nih.gov/40127903/).",
        "relevance_note": "Current appraisal framework for bias and applicability in prediction-model development/evaluation; helps frame this project's validation and subgroup limitations.",
    },
    {
        "ref_no": 12,
        "ieee_citation": 'M. Iwagami et al., “Comparison of machine-learning and logistic regression models for prediction of 30-day unplanned readmission in electronic health records: A development and validation study,” PLOS Digital Health, vol. 3, no. 8, Art. no. e0000578, 2024, doi: 10.1371/journal.pdig.0000578.',
        "doi": "10.1371/journal.pdig.0000578", "year": 2024,
        "verification_method": "Live PLOS Digital Health article and PubMed record; title, author list, journal, publication date, volume/issue/article number, and DOI matched (https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000578; https://pubmed.ncbi.nlm.nih.gov/39163277/).",
        "relevance_note": "Compares gradient boosting, RF, neural networks, and LR on 30-day readmission with a separate validation cohort; contextualizes model comparison and validation design.",
    },
    {
        "ref_no": 13,
        "ieee_citation": 'G. S. Collins et al., “TRIPOD+AI statement: Updated guidance for reporting clinical prediction models that use regression or machine learning methods,” BMJ, vol. 385, Art. no. e078378, 2024, doi: 10.1136/bmj-2023-078378.',
        "doi": "10.1136/bmj-2023-078378", "year": 2024,
        "verification_method": "Live PubMed record and BMJ publisher record; title, lead authors, journal, publication date, article number, and DOI matched (https://pubmed.ncbi.nlm.nih.gov/?term=38626948; https://www.bmj.com/content/385/bmj-2023-078378).",
        "relevance_note": "Reporting guideline for clinical prediction studies using regression or ML; informs the project report outline and reproducibility requirements.",
    },
    {
        "ref_no": 14,
        "ieee_citation": 'V. B. Liu, L. Y. Sue, and Y. Wu, “Comparison of machine learning models for predicting 30-day readmission rates for patients with diabetes,” Journal of Medical Artificial Intelligence, vol. 7, Art. no. 23, 2024, doi: 10.21037/jmai-24-70.',
        "doi": "10.21037/jmai-24-70", "year": 2024,
        "verification_method": "Live Journal of Medical Artificial Intelligence article page; title, three authors, journal, year/volume/article number, and DOI matched (https://jmai.amegroups.org/article/view/9179/html).",
        "relevance_note": "Uses the same UCI dataset and compares diabetes readmission models with feature selection and resampling; direct baseline and methodology comparison.",
    },
    {
        "ref_no": 15,
        "ieee_citation": 'S. Dafrallah and M. A. Akhloufi, “Hospital re-admission prediction using named entity recognition and explainable machine learning,” Diagnostics, vol. 14, no. 19, Art. no. 2151, 2024, doi: 10.3390/diagnostics14192151.',
        "doi": "10.3390/diagnostics14192151", "year": 2024,
        "verification_method": "Live PubMed record and journal metadata; title, authors, journal, publication date, volume/issue/article number, and DOI matched (https://pubmed.ncbi.nlm.nih.gov/39410555/).",
        "relevance_note": "Uses discharge-note NLP and explainability for readmission; motivates richer note-based features as future work while differing from this project's structured data.",
    },
    {
        "ref_no": 16,
        "ieee_citation": 'S. Davis and R. Greiner, “Survival models and longitudinal medical events for hospital readmission forecasting,” BMC Health Services Research, vol. 24, Art. no. 1394, 2024, doi: 10.1186/s12913-024-11771-w.',
        "doi": "10.1186/s12913-024-11771-w", "year": 2024,
        "verification_method": "Live PubMed record; title, two authors, journal, publication date, volume/article number, and DOI matched (https://pubmed.ncbi.nlm.nih.gov/39538197/).",
        "relevance_note": "Explores survival targets and longitudinal patient history for 30-day readmission; supports future work on event sequences and richer temporal features.",
    },
    {
        "ref_no": 17,
        "ieee_citation": 'F.-F. F. Yau et al., “Machine learning-based prediction of coronary care unit readmission: A multihospital validation study,” Digital Health, vol. 10, 2024, doi: 10.1177/20552076241277030.',
        "doi": "10.1177/20552076241277030", "year": 2024,
        "verification_method": "Live PubMed record; title, author list, journal, publication date, and DOI matched (https://pubmed.ncbi.nlm.nih.gov/39224796/).",
        "relevance_note": "Provides a multihospital readmission validation example; relevant to the project's lack of external validation, though its CCU outcome differs.",
    },
]


def _fmt(value: Any, digits: int = 4) -> str:
    if pd.isna(value):
        return "NA"
    if isinstance(value, (float, int)):
        return f"{value:.{digits}f}" if isinstance(value, float) else f"{value:,}"
    return str(value)


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines.extend("| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |" for row in rows)
    return "\n".join(lines)


def write_fact_sheet() -> str:
    """Create the source-tagged report facts from actual run artifacts."""
    overview = pd.read_csv(config.TAB / "dataset_overview.csv").set_index("Metric")["Value"]
    clean = pd.read_csv(config.TAB / "cleaning_log.csv")
    split = pd.read_csv(config.TAB / "split_summary.csv").set_index("Partition")
    missing = pd.read_csv(config.TAB / "missing_raw.csv").set_index("column")
    features = pd.read_csv(config.TAB / "feature_list.csv")
    best = pd.read_csv(config.TAB / "best_params.csv")
    cv = pd.read_csv(config.TAB / "default_vs_tuned_cv.csv")
    test = pd.read_csv(config.TAB / "test_results_table_a.csv")
    ci = pd.read_csv(config.TAB / "test_results_ci.csv")
    test_full = pd.read_csv(config.TAB / "test_results.csv")
    perm = pd.read_csv(config.TAB / "permutation_importance.csv")
    native = pd.read_csv(config.TAB / "native_importance.csv")
    shap = pd.read_csv(config.TAB / "shap_summary.csv")
    sens = pd.read_csv(config.TAB / "sensitivity.csv")
    env = pd.read_csv(config.TAB / "environment.csv")
    step6 = json.loads((config.VER / "step_06.json").read_text(encoding="utf-8"))
    feat_detail = next((r["detail"] for r in step6 if r.get("check") == "train_test_same_columns_no_nan_inf"), "feature-count check unavailable")
    feature_count_match = re.search(r"\((\d+) cols\)", feat_detail)
    model_feature_count = feature_count_match.group(1) if feature_count_match else "Not recorded"

    rows: list[str] = [
        "# Report Fact Sheet",
        "",
        "Use these verified project facts when drafting the report. Each quantitative row names its source artifact; values should be copied from the cited table rather than retyped from memory.",
        "",
        "## Dataset and cohort",
        "",
        _md_table(["Fact", "Value", "Source file"], [
            ["Raw encounters", overview["Total Encounters (Rows)"], "Code/outputs/tables/dataset_overview.csv"],
            ["Raw columns", overview["Total Columns"], "Code/outputs/tables/dataset_overview.csv"],
            ["Raw input features", overview["Input Features Count"], "Code/outputs/tables/dataset_overview.csv"],
            ["Unique patients", overview["Unique Patients"], "Code/outputs/tables/dataset_overview.csv"],
            ["Raw positive encounters", overview["Target Positive Count (<30 days)"], "Code/outputs/tables/dataset_overview.csv"],
            ["Raw positive prevalence", overview["Target Positive Prevalence (%)"], "Code/outputs/tables/dataset_overview.csv"],
            ["Dataset period / source / DOI / license", "1999–2008; UCI Diabetes 130-US Hospitals; 10.24432/C5230J; CC BY 4.0", "Dataset/Dataset_Information.txt; Dataset citation in Report/references_verified.csv"],
        ]),
        "",
        "## Cleaning, missingness, and split",
        "",
        _md_table(["Fact", "Value", "Source file"], [
            ["Cleaned cohort rows", int(clean.iloc[-1]["Remaining_Rows"]), "Code/outputs/tables/cleaning_log.csv"],
            ["Rows removed", int(overview["Total Encounters (Rows)"]) - int(clean.iloc[-1]["Remaining_Rows"]), "Code/outputs/tables/cleaning_log.csv; Code/outputs/tables/dataset_overview.csv"],
            ["Invalid gender rows dropped", int(clean.loc[clean["Rule"].str.contains("Invalid Gender"), "Rows_Affected"].iloc[0]), "Code/outputs/tables/cleaning_log.csv"],
            ["Expired/hospice rows dropped", int(clean.loc[clean["Rule"].str.contains("Expired/Hospice"), "Rows_Affected"].iloc[0]), "Code/outputs/tables/cleaning_log.csv"],
            ["Positive readmission prevalence after cleaning", split.loc["Total Cohort", "Readmission_Rate"], "Code/outputs/tables/split_summary.csv"],
            ["Training encounters / patients / prevalence", f"{int(split.loc['Train (70%)','Encounters']):,} / {int(split.loc['Train (70%)','Unique_Patients']):,} / {split.loc['Train (70%)','Readmission_Rate']}", "Code/outputs/tables/split_summary.csv"],
            ["Test encounters / patients / prevalence", f"{int(split.loc['Test (30%)','Encounters']):,} / {int(split.loc['Test (30%)','Unique_Patients']):,} / {split.loc['Test (30%)','Readmission_Rate']}", "Code/outputs/tables/split_summary.csv"],
            ["Missingness: medical_specialty", f"{int(missing.loc['medical_specialty','missing_count']):,} ({missing.loc['medical_specialty','missing_pct']:.2f}%)", "Code/outputs/tables/missing_raw.csv"],
            ["Missingness: payer_code", f"{int(missing.loc['payer_code','missing_count']):,} ({missing.loc['payer_code','missing_pct']:.2f}%)", "Code/outputs/tables/missing_raw.csv"],
            ["Missingness: weight", f"{int(missing.loc['weight','missing_count']):,} ({missing.loc['weight','missing_pct']:.2f}%)", "Code/outputs/tables/missing_raw.csv"],
        ]),
        "",
        "## Preprocessing and models",
        "",
        _md_table(["Fact", "Value", "Source file"], [
            ["Transformed model features", model_feature_count, "Code/outputs/verification/step_06.json"],
            ["Numeric / categorical input features before encoding", f"{sum(features['Type']=='Numeric')} / {sum(features['Type']=='Categorical')}", "Code/outputs/tables/feature_list.csv"],
            ["Tuning procedure", "Grouped 5-fold CV; scoring=average_precision; seed 42", "Code/Python_Files/models.py; Code/outputs/tables/best_params.csv"],
            ["Tuned model parameters (all candidates)", "See table below", "Code/outputs/tables/best_params.csv"],
        ]),
        "",
        _md_table(["Model", "Best CV PR-AUC", "Best parameters", "Tuning seconds", "Source file"], [
            [r["model"], _fmt(r["best_pr_auc"]), r["best_params"], _fmt(r["tuning_time_sec"], 2), "Code/outputs/tables/best_params.csv"]
            for _, r in best.iterrows()
        ]),
        "",
        "## Test results and uncertainty",
        "",
        _md_table(["Model", "Test PR-AUC", "Test ROC-AUC", "Source file"], [
            [r["model_name"], _fmt(r["pr_auc"]), _fmt(r["roc_auc"]), "Code/outputs/tables/test_results_table_a.csv"]
            for _, r in test.iterrows()
        ]),
        "",
        _md_table(["Model", "PR-AUC 95% CI", "ROC-AUC 95% CI", "Recall at F2 threshold (95% CI)", "F2 threshold", "Source file"], [
            [r["model"], f"[{r['pr_auc_ci_lower']:.4f}, {r['pr_auc_ci_upper']:.4f}]",
             f"[{r['roc_auc_ci_lower']:.4f}, {r['roc_auc_ci_upper']:.4f}]",
             f"{r['recall_f2_mean']:.4f} [{r['recall_f2_ci_lower']:.4f}, {r['recall_f2_ci_upper']:.4f}]",
             _fmt(r["t_f2"]), "Code/outputs/tables/test_results_ci.csv"]
            for _, r in ci.iterrows()
        ]),
        "",
        "The selected XGBoost F2 operating point and the Random Forest default operating point are in `Code/outputs/tables/test_results.csv`; cite threshold, precision/recall, and confusion counts only from those rows.",
        "",
        "## Interpretation and sensitivity",
        "",
        _md_table(["Ranking", "Top features", "Source file"], [
            ["Raw-column permutation", ", ".join(perm.head(10)["feature"].astype(str)), "Code/outputs/tables/permutation_importance.csv"],
            ["XGBoost native", ", ".join(native.head(10)["feature"].astype(str)), "Code/outputs/tables/native_importance.csv"],
            ["SHAP mean absolute", ", ".join(shap.head(10)["feature"].astype(str)), "Code/outputs/tables/shap_summary.csv"],
        ]),
        "",
        _md_table(["Sensitivity variant", "CV PR-AUC mean", "CV PR-AUC std", "Source file"], [
            [r["variant"], _fmt(r["cv_pr_auc_mean"]), _fmt(r["cv_pr_auc_std"]), "Code/outputs/tables/sensitivity.csv"]
            for _, r in sens.iterrows()
        ]),
        "",
        "## Runtime and environment",
        "",
        _md_table(["Fact", "Value", "Source file"], [
            *[[f"{'SHAP' if r['package'] == 'shap' else r['package']} version", r["version"], "Code/outputs/tables/environment.csv"] for _, r in env.iterrows()],
            ["Per-model tuning runtime", "Recorded per model in the tuning-parameter table above", "Code/outputs/tables/best_params.csv"],
            ["End-to-end wall-clock runtime", "Not recorded in the available run artifacts", "No project-wide runtime artifact was generated"],
            ["Random seed", "42", "Code/Python_Files/config.py"],
        ]),
        "",
        "## Figures and tables to insert",
        "",
        "Use `Report/figures/figure_index.csv` and `Report/tables/table_index.csv` to map the numbered copies to their source artifacts. The primary results table is `Report/tables/results_table.md`.",
        "",
        "The student writes the report prose; this fact sheet provides evidence and source locations only.",
    ]
    text = "\n".join(rows) + "\n"
    (REPORT / "report_fact_sheet.md").write_text(text, encoding="utf-8")
    return text


def write_outline() -> str:
    sections = [
        ("Title", "No word target", ["State the prediction task and dataset", "Identify the comparative model-analysis scope"], ["No figure/table", "Fact sheet: Dataset and cohort"]),
        ("Abstract", "150–250 words", ["Summarize problem, cohort, grouped split, models, primary metric, test results, and limitations", "Use only result-table numbers"], ["No figure/table", "Fact sheet: Dataset, split, test results"]),
        ("Introduction", "500–700 words", ["Explain readmission prediction context and diabetes burden", "State objective and three project questions", "Summarize contribution: patient-grouped split, training-only pipeline, thresholding, uncertainty, interpretation, subgroups"], ["No figure/table", "Fact sheet: Dataset, split, objectives"]),
        ("Related Work", "800–1,200 words", ["Compare diabetes readmission work using the same UCI dataset", "Discuss recent 2024–2026 readmission studies and external validation", "Cover imbalance metrics, explainability, and reporting guidance", "Critically compare cohorts and validation designs; avoid score-only claims"], ["Table: verified literature matrix (student to prepare from references)", "Fact sheet: model/result context"]),
        ("Methodology", "1,000–1,500 words", ["Describe dataset, cohort, target, exclusions, sensitive attributes", "Explain group split, feature engineering, imputation, encoding, winsorization, scaling, and variance filtering", "Describe baseline and seven candidate models, grouped CV tuning, F2 threshold selection", "Explain bootstrap intervals, subgroup analysis, permutation importance, odds ratios, SHAP, and sensitivity experiments"], ["Fig: target distribution, correlation, pipeline/workflow", "Tables: cleaning/split, feature inventory, tuned parameters", "Fact sheet: Dataset, cleaning, preprocessing, models"]),
        ("Evaluation", "500–800 words", ["Define PR-AUC as primary metric and explain prevalence baseline", "Explain ROC-AUC, precision, recall, F2, specificity, and confusion counts", "Describe group-aware validation and confirmatory test protocol", "Explain bootstrap intervals and threshold trade-off"], ["Table: results_table.md", "Fig: PR curve, ROC curve, confusion matrices", "Fact sheet: split, test results, uncertainty"]),
        ("Results", "800–1,200 words", ["Report cohort and EDA findings", "Compare baselines, untuned CV, tuned CV, and confirmatory test metrics", "Discuss recall/precision at chosen operating point and confidence intervals", "Describe error/subgroup findings and feature-importance agreement", "Report sensitivity results and uncertainty"], ["Figures: EDA, model comparison, subgroup, interpretation", "Tables: test metrics, error/subgroup, importance, sensitivity", "Fact sheet: cleaning/split, test, feature rankings, sensitivity"]),
        ("Conclusion and Future Improvements", "400–600 words", ["Answer all three project questions directly", "State practical limitations and avoid causal claims", "Propose external/local validation, richer data, calibration, decision analysis, and prospective evaluation"], ["No new figure required", "Fact sheet: results, limitations, future work"]),
        ("References", "At least 15 verified sources; 20+ recommended", ["Use IEEE style and cite dataset and original study", "Add recent work after independently checking relevance and bibliographic details", "Do not cite unverified items"], ["Use Report/references_verified.csv as the verified starting set", "Fact sheet: source metadata"]),
    ]
    lines = ["# Report Outline", "", "Bullet outline only; write the final report in your own words. Use the word targets from the brief.", ""]
    for title, target, points, placements in sections:
        lines += [f"## {title} — {target}", "", "Points to cover:"]
        lines += [f"- {point}" for point in points]
        lines += ["", "Figures/tables and fact-sheet rows:"]
        lines += [f"- {item}" for item in placements]
        lines.append("")
    lines += ["## Academic integrity reminders", "", "- Write all report prose in your own words.", "- Cite every borrowed idea, result, and definition.", "- Keep similarity below 10% as required by the course.", ""]
    text = "\n".join(lines)
    (REPORT / "report_outline.md").write_text(text, encoding="utf-8")
    return text


def write_references() -> None:
    path = REPORT / "references_verified.csv"
    fields = ["ref_no", "ieee_citation", "doi", "year", "verified_on", "verification_method", "relevance_note"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in REFERENCES:
            writer.writerow({**item, "verified_on": VERIFIED_ON})


def write_search_log() -> None:
    content = """# Reference Search Log

Search and verification date: 2026-11-15. Searches covered PubMed, BMJ, UCI, PLOS, publisher pages (MDPI, Elsevier, Taylor & Francis, Oxford Academic, AME), and DOI-linked records. For each included item, the title, author metadata, venue, year, and DOI (where present) were compared on a live record; verification URLs and method are stored in `references_verified.csv`.

## Queries run

- “30-day hospital readmission prediction diabetes machine learning UCI dataset 2024 2025 2026 DOI”
- “hospital readmission prediction explainability SHAP 2026 DOI”
- “machine learning readmission prediction social determinants health 2026 DOI”
- “hospital readmission systematic review machine learning 2026 DOI”
- “30-day hospital readmission prediction external validation 2024 2025 PubMed DOI”
- “TRIPOD+AI statement 2024 BMJ DOI”
- “PROBAST+AI 2025 BMJ DOI”
- “Strack Impact HbA1c measurement readmission rates 2014 DOI 781670”
- “Clore Cios DeShazo Strack Diabetes 130-US Hospitals 2014 UCI dataset DOI”

## Search outcome

- Verified items: see `references_verified.csv` (includes the dataset citation, original paper, and at least three 2026 sources).
- Search priority was topical fit, publication recency, explicit DOI or publisher record, and methodological relevance.
- Sources found only through non-scholarly summaries were not added. No unverified citations are included.
- The verified set is a starting bibliography, not the course-required final literature review; the student should continue searching for at least 15 relevant references and preferably 20 or more, with three 2026 items where available.
"""
    (REPORT / "search_log.md").write_text(content, encoding="utf-8")


def copy_assets() -> None:
    REPORT_FIG.mkdir(parents=True, exist_ok=True)
    REPORT_TAB.mkdir(parents=True, exist_ok=True)
    fig_rows = []
    figure_sources = sorted(config.FIG.glob("*.png"), key=lambda p: p.name.lower())
    for index, source in enumerate(figure_sources, start=1):
        name = f"Fig{index:02d}_{source.name}"
        shutil.copy2(source, REPORT_FIG / name)
        fig_rows.append([name, f"Code/outputs/figures/{source.name}"])
    (REPORT_FIG / "figure_index.csv").write_text(
        _csv_text(["report_figure", "source_file"], fig_rows), encoding="utf-8-sig")

    table_rows = []
    table_sources = sorted(config.TAB.glob("*.csv"), key=lambda p: p.name.lower())
    for index, source in enumerate(table_sources, start=1):
        name = f"Table{index:02d}_{source.name}"
        shutil.copy2(source, REPORT_TAB / name)
        table_rows.append([name, f"Code/outputs/tables/{source.name}"])
    (REPORT_TAB / "table_index.csv").write_text(
        _csv_text(["report_table", "source_file"], table_rows), encoding="utf-8-sig")

    # Compact comparison table suitable for Word and LaTeX, built from actual results.
    table = pd.read_csv(config.TAB / "test_results_table_a.csv")
    md_lines = [
        "# Held-out Test Model Comparison",
        "",
        "| Model | PR-AUC | ROC-AUC |",
        "|---|---:|---:|",
    ]
    latex_rows = []
    for _, row in table.iterrows():
        md_lines.append(f"| {row['model_name']} | {row['pr_auc']:.4f} | {row['roc_auc']:.4f} |")
        model_label = str(row["model_name"]).replace("&", r"\&")
        latex_rows.append(f"{model_label} & {row['pr_auc']:.4f} & {row['roc_auc']:.4f} \\")
    md_lines += ["", "LaTeX version:", "", r"\begin{table}[ht]", r"\centering", r"\begin{tabular}{lrr}",
                 r"\hline", r"Model & PR-AUC & ROC-AUC \\ ", r"\hline", *latex_rows,
                 r"\hline", r"\end{tabular}", r"\caption{Held-out test set model comparison}",
                 r"\label{tab:test-model-comparison}", r"\end{table}", ""]
    (REPORT_TAB / "results_table.md").write_text("\n".join(md_lines), encoding="utf-8")


def _csv_text(headers: list[str], rows: list[list[Any]]) -> str:
    import io
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(headers)
    writer.writerows(rows)
    return stream.getvalue()


def build_all() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    copy_assets()
    write_fact_sheet()
    write_outline()
    write_references()
    write_search_log()
    print(f"Report materials created: {REPORT}")
    print(f"Verified references: {len(REFERENCES)}; 2026 references: {sum(r['year'] == 2026 for r in REFERENCES)}")
    print(f"Figures copied: {len(list(REPORT_FIG.glob('Fig*.png')))}; source tables copied: {len(list(REPORT_TAB.glob('Table*.csv')))}")


if __name__ == "__main__":
    build_all()
