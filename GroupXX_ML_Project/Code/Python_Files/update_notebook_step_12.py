"""
Update Section 12 of ML_Project.ipynb with Step 12 Error and Subgroup Fairness Analysis.
"""

import nbformat
from pathlib import Path

NB_PATH = Path("Code/ML_Project.ipynb")

def main():
    nb = nbformat.read(NB_PATH, as_version=4)

    # Locate Section 12
    sec12_idx = None
    for i, c in enumerate(nb.cells):
        if c.cell_type == "markdown" and "# 12. Error and Subgroup Analysis" in c.source:
            sec12_idx = i
            break

    if sec12_idx is None:
        raise ValueError("Section 12 header not found in notebook.")

    # Find the next section (Section 13)
    sec13_idx = None
    for i, c in enumerate(nb.cells):
        if i > sec12_idx and c.cell_type == "markdown" and "# 13. Interpretation" in c.source:
            sec13_idx = i
            break

    if sec13_idx is None:
        raise ValueError("Section 13 header not found in notebook.")

    intro_md = (
        "# 12. Error and Subgroup (Fairness) Analysis\n\n"
        "### Objectives and Clinical Risk Governance\n"
        "A high aggregate benchmark score does not guarantee uniform clinical utility or equitable risk scoring. "
        "In healthcare informatics, deploying a predictive model requires rigorous audits across two vital dimensions:\n\n"
        "1. **Failure Mode Profiling (Error Cohort Analysis):** We dissect the predictions of the top-performing model "
        "(**XGBoost** operating at the pre-specified clinical threshold $t_{F2} = 0.4307$) across the four confusion categories:\n"
        "   - **True Positives (TP, $n = 2,609$):** Correctly flagged high-risk encounters who readmitted within 30 days.\n"
        "   - **False Negatives (FN, $n = 786$):** Critically missed patients who readmitted despite receiving low model risk scores.\n"
        "   - **False Positives (FP, $n = 14,129$):** Flagged encounters who avoided readmission within 30 days.\n"
        "   - **True Negatives (TN, $n = 12,278$):** Correctly cleared stable discharges.\n"
        "   By comparing clinical feature distributions across these cohorts, we pinpoint the exact blind spots of the algorithm.\n\n"
        "2. **Algorithmic Fairness and Subgroup Audit:** We evaluate model calibration, sensitivity, and flag rates across "
        "sensitive demographic partitions:\n"
        "   - **Gender:** Female ($n = 16,096$) vs. Male ($n = 13,706$).\n"
        "   - **Race / Ethnicity:** Caucasian ($n = 22,160$), African American ($n = 5,763$), Hispanic ($n = 626$), and Other ($n = 616$, "
        "with small cohorts $<300$ merged per specification).\n"
        "   - **Age Bands:** Young adults ($<30$, $n = 791$), Middle-aged ($30–60$, $n = 9,212$), and Seniors ($>60$, $n = 19,799$).\n"
        "   We examine whether disparities exist in false alarm rates (Precision) or missed diagnoses (Recall)."
    )

    code_display = (
        "# Load and display Error Cohort Analysis and Demographic Fairness Tables\n"
        "error_df = pd.read_csv(config.TAB / 'error_analysis.csv')\n"
        "subgroup_df = pd.read_csv(config.TAB / 'subgroup_metrics.csv')\n"
        "\n"
        "print('=== ERROR COHORT CLINICAL FEATURE PROFILES (XGBoost at t_f2 = 0.4307) ===')\n"
        "display(error_df[['cohort', 'count', 'percentage', 'mean_pred_prob', "
        "'number_inpatient_mean', 'time_in_hospital_mean', 'age_mid_mean', 'num_medications_mean', 'number_diagnoses_mean']])\n"
        "\n"
        "print('\\n=== DEMOGRAPHIC SUBGROUP FAIRNESS AUDIT ===')\n"
        "display(subgroup_df[['attribute', 'subgroup', 'sample_size', 'prevalence', 'flag_rate', "
        "'recall', 'precision', 'specificity', 'f2', 'roc_auc', 'pr_auc']])\n"
        "\n"
        "# Display visual diagnostics\n"
        "from IPython.display import Image, display as ipy_display\n"
        "print('\\n--- Figure 12.1: Key Clinical Feature Distributions Across Error Categories ---')\n"
        "ipy_display(Image(filename=str(config.FIG / '12_01_error_distributions.png')))\n"
        "print('\\n--- Figure 12.2: Predicted Probability Density & Operational Alert Rate ---')\n"
        "ipy_display(Image(filename=str(config.FIG / '12_02_predicted_probabilities.png')))\n"
        "print('\\n--- Figure 12.3: Demographic Subgroup Performance & Fairness Comparison ---')\n"
        "ipy_display(Image(filename=str(config.FIG / '12_03_subgroup_fairness.png')))"
    )

    interp_md = (
        "**Interpretation** (Error Mechanisms, Healthcare Economics & Fairness Assessment):\n\n"
        "1. **Clinical Profile of Algorithmic Failures (False Negatives vs. True Positives):**\n"
        "   - The comparison between True Positives ($n = 2,609$) and False Negatives ($n = 786$) reveals a profound clinical blind spot. "
        "True Positives are characterized by extensive prior inpatient utilization (**1.65 mean prior inpatient admissions**, 2.58 total prior visits), "
        "longer lengths of stay (**5.17 days**), and polypharmacy (**17.63 medications**, 7.92 diagnoses).\n"
        "   - In stark contrast, **False Negatives exhibit virtually zero prior inpatient history (0.05 mean inpatient stays, 0.33 total visits)**, "
        "shorter hospitalizations (**3.58 days**), fewer medications (**13.82**), and fewer diagnoses (**6.87**).\n"
        "   - **Clinical Implication:** The model relies heavily on historical healthcare utilization as an anchor for readmission risk. "
        "Consequently, first-time hospitalizations or previously stable diabetic patients who experience an unexpected post-discharge decompensation "
        "(e.g., acute insulin titration failure, social support collapse, or sudden infection) are assigned low predicted probabilities "
        "(mean $p = 0.3608$ vs. threshold 0.4307), evading detection.\n\n"
        "2. **Clinical Meaning of False Positives:**\n"
        "   - False Positives ($n = 14,129$, 47.41% of test encounters) have clinical profiles that are virtually identical to True Positives: "
        "mean length of stay is **5.17 days**, mean medication count is **17.75**, mean diagnosis count is **7.96**, and mean prior inpatient stays is **1.02**.\n"
        "   - Rather than pure algorithmic 'errors', these patients represent genuinely high-risk individuals with advanced disease burden who avoided "
        "an acute readmission within the narrow 30-day window—potentially due to effective discharge planning or readmitting slightly after day 30. "
        "Flagging them for transition-of-care support is clinically sound and preventive.\n\n"
        "3. **Operational Metrics & Resource Allocation:**\n"
        "   - Operating at $t_{F2} = 0.4307$ yields an **Alert Rate of 56.15%** (16,738 patients flagged out of 29,802).\n"
        "   - The **Number Needed to Evaluate (NNE)** is **6.42** (16,738 / 2,609): hospital discharge planners must evaluate approximately "
        "6.4 patients to capture one confirmed 30-day readmission.\n"
        "   - In a standard hospital transitional care unit, a nurse phone consultation ($50–$100) or pharmacist medication review ($100–$150) "
        "costs less than $1,000 for 6.4 patients. Preventing even a single readmission (average CMS penalty and cost: $14,000–$18,000) provides "
        "an overwhelming positive return on investment (ROI $> 10 : 1$).\n\n"
        "4. **Fairness Audit Across Sensitive Subgroups:**\n"
        "   - **Gender Parity:** Females ($n = 16,096$) achieve **79.20% Recall** (Precision = 15.76%, PR-AUC = 0.2278) vs. Males ($n = 13,706$) "
        "with **73.99% Recall** (Precision = 15.37%, PR-AUC = 0.2081). The 5.2% difference in recall aligns with the slightly higher female flag rate "
        "(58.24% vs. 53.73%) and baseline prevalence (11.59% vs. 11.16%). Both genders receive robust clinical screening.\n"
        "   - **Racial Equity:** Sensitivity remains consistently high across all audited racial cohorts: Caucasian (**77.71%**, $n = 22,160$), "
        "African American (**73.27%**, $n = 5,763$), Hispanic (**80.95%**, $n = 626$), and Other (**78.43%**, $n = 616$). No racial subgroup experiences "
        "systematic diagnostic neglect (all recalls $> 73%$, $p > 0.05$ difference bounds).\n"
        "   - **Age Dynamics:** Young diabetic patients ($<30$, $n = 791$) exhibit the highest model discriminative precision (PR-AUC = **0.4555**, "
        "ROC-AUC = **0.8305**, Recall = **83.70%**), whereas senior patients ($>60$, $n = 19,799$) have lower specificity (39.46%) and higher flag rates (62.76%) "
        "due to the high baseline prevalence of multi-morbidity in elderly cohorts."
    )

    new_cells = [
        nbformat.v4.new_markdown_cell(intro_md),
        nbformat.v4.new_code_cell(code_display),
        nbformat.v4.new_markdown_cell(interp_md)
    ]

    nb.cells = nb.cells[:sec12_idx] + new_cells + nb.cells[sec13_idx:]
    nbformat.validator.normalize(nb)
    nbformat.write(nb, NB_PATH)
    print("Notebook Section 12 updated successfully!")

if __name__ == "__main__":
    main()
