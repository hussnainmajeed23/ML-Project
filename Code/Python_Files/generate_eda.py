"""
Exploratory Data Analysis script for generating all Step 5 figures and tables strictly on df_train.
"""

import sys
from pathlib import Path

# Add Python_Files to sys.path
py_files_dir = str(Path(__file__).resolve().parent)
if py_files_dir not in sys.path:
    sys.path.insert(0, py_files_dir)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from scipy import stats

import config
import utils
import features

# Set seaborn style
sns.set_theme(style="whitegrid", font_scale=0.9)


def run_eda():
    train_path = config.DAT / "train.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Missing {train_path}. Run Step 4 first.")

    df_train = pd.read_csv(train_path, low_memory=False)
    target_col = config.TARGET
    base_rate = df_train[target_col].mean() * 100.0

    print(f"Running EDA on df_train: {df_train.shape[0]} rows, {df_train.shape[1]} columns. Baseline rate: {base_rate:.2f}%")

    # 1. 05_01_missing.png
    missing = df_train.isna().sum()
    missing_pct = (missing[missing > 0] / len(df_train) * 100).sort_values(ascending=False)
    plt.figure(figsize=(8, 4.5))
    ax = sns.barplot(x=missing_pct.values, y=missing_pct.index, palette="Blues_r")
    for i, v in enumerate(missing_pct.values):
        ax.text(v + 0.5, i, f"{v:.2f}% ({missing[missing_pct.index[i]]:,})", va="center", fontsize=9)
    plt.title("Proportion of Missing Values by Feature (Training Set)", fontsize=12, fontweight="bold")
    plt.xlabel("Missing Percentage (%)")
    plt.ylabel("Feature")
    plt.xlim(0, max(missing_pct.values) + 12)
    utils.savefig("05_01_missing.png")
    print("Saved 05_01_missing.png")

    # 2. 05_02_encounters_per_patient.png
    enc_counts = df_train[config.GROUP_COL].value_counts()
    enc_dist = pd.Series({
        "1 Encounter": (enc_counts == 1).sum(),
        "2 Encounters": (enc_counts == 2).sum(),
        "3 Encounters": (enc_counts == 3).sum(),
        "4 Encounters": (enc_counts == 4).sum(),
        "5+ Encounters": (enc_counts >= 5).sum()
    })
    enc_pcts = (enc_dist / enc_dist.sum()) * 100.0
    plt.figure(figsize=(8, 4.5))
    ax = sns.barplot(x=enc_dist.index, y=enc_dist.values, palette="crest")
    for i, v in enumerate(enc_dist.values):
        ax.text(i, v + 500, f"{v:,}\n({enc_pcts.iloc[i]:.1f}%)", ha="center", fontsize=9)
    plt.title("Patient Frequency Distribution by Total Inpatient Encounters", fontsize=12, fontweight="bold")
    plt.xlabel("Number of Encounters per Patient")
    plt.ylabel("Unique Patients Count")
    plt.ylim(0, max(enc_dist.values) * 1.15)
    utils.savefig("05_02_encounters_per_patient.png")
    print("Saved 05_02_encounters_per_patient.png")

    # 3. 05_03_target_distribution.png
    t_counts = df_train[target_col].value_counts().sort_index()
    t_pcts = (t_counts / len(df_train)) * 100.0
    labels = ["No 30-Day Readmit (0)", "30-Day Readmit (1)"]
    plt.figure(figsize=(7, 4.5))
    ax = sns.barplot(x=labels, y=t_counts.values, palette=["#4c72b0", "#c44e52"])
    for i, v in enumerate(t_counts.values):
        ax.text(i, v + 800, f"{v:,} ({t_pcts.iloc[i]:.2f}%)", ha="center", fontsize=10, fontweight="bold")
    plt.title(f"Target Distribution: readmit_30d (Imbalance Ratio: {t_counts.iloc[0]/t_counts.iloc[1]:.2f}:1)", fontsize=12, fontweight="bold")
    plt.xlabel("Binary Outcome")
    plt.ylabel("Encounter Count")
    plt.ylim(0, max(t_counts.values) * 1.12)
    utils.savefig("05_03_target_distribution.png")
    print("Saved 05_03_target_distribution.png")

    # 4. 05_04_numeric_histograms.png
    num_cols = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
                "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    axes = axes.flatten()
    skew_dict = {}
    for i, col in enumerate(num_cols):
        sk = stats.skew(df_train[col].dropna())
        skew_dict[col] = sk
        sns.histplot(df_train[col], kde=True, ax=axes[i], color="#3b528b", bins=20)
        axes[i].set_title(f"{col}\n(Skewness: {sk:.2f})", fontsize=10, fontweight="bold")
        axes[i].set_xlabel("")
        axes[i].set_ylabel("Count")
    plt.suptitle("Distribution Histograms of Numeric Predictors (Training Set)", fontsize=14, fontweight="bold")
    utils.savefig("05_04_numeric_histograms.png")
    print("Saved 05_04_numeric_histograms.png")

    # 5. 05_05_outlier_boxplots.png
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    axes = axes.flatten()
    outlier_summary = []
    for i, col in enumerate(num_cols):
        sns.boxplot(y=df_train[col], ax=axes[i], color="#709ae1", width=0.4)
        q1 = df_train[col].quantile(0.25)
        q3 = df_train[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_outliers = int(((df_train[col] < lower) | (df_train[col] > upper)).sum())
        outlier_summary.append({
            "Feature": col,
            "Q1": round(q1, 2),
            "Median": round(df_train[col].median(), 2),
            "Q3": round(q3, 2),
            "IQR": round(iqr, 2),
            "Outlier_Count": n_outliers,
            "Outlier_Pct": round(n_outliers / len(df_train) * 100, 2)
        })
        axes[i].set_title(f"{col}\n(Outliers: {n_outliers:,} | {n_outliers/len(df_train)*100:.1f}%)", fontsize=10, fontweight="bold")
        axes[i].set_ylabel("")
    plt.suptitle("Outlier Boxplots for Numeric Features (1.5 x IQR Rule)", fontsize=14, fontweight="bold")
    utils.savefig("05_05_outlier_boxplots.png")
    pd.DataFrame(outlier_summary).to_csv(config.TAB / "outliers_iqr.csv", index=False)
    print("Saved 05_05_outlier_boxplots.png and outliers_iqr.csv")

    # 6. 05_06_numeric_by_target.png
    key_num = ["time_in_hospital", "num_medications", "num_lab_procedures", "number_inpatient", "number_diagnoses"]
    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    for i, col in enumerate(key_num):
        sns.boxplot(x=target_col, y=col, data=df_train, ax=axes[i], palette=["#4c72b0", "#c44e52"], width=0.4)
        axes[i].set_title(col, fontsize=11, fontweight="bold")
        axes[i].set_xlabel("readmit_30d")
        axes[i].set_xticklabels(["No (0)", "Yes (1)"])
    plt.suptitle("Key Inpatient Features Stratified by 30-Day Readmission", fontsize=13, fontweight="bold")
    utils.savefig("05_06_numeric_by_target.png")
    print("Saved 05_06_numeric_by_target.png")

    # 7. 05_07_correlation_heatmap.png
    corr_cols = num_cols + [target_col]
    corr_matrix = df_train[corr_cols].corr(method="spearman")
    plt.figure(figsize=(9, 7.5))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", vmin=-0.15, vmax=0.6,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title("Spearman Rank Correlation Matrix (Numeric Predictors & Target)", fontsize=12, fontweight="bold")
    utils.savefig("05_07_correlation_heatmap.png")
    corr_matrix.to_csv(config.TAB / "correlation_matrix.csv")
    print("Saved 05_07_correlation_heatmap.png")

    # 8. 05_08_readmit_by_demographics.png
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    # Age
    age_order = sorted(df_train["age"].dropna().unique())
    age_grp = df_train.groupby("age")[target_col].agg(["mean", "count"]).reindex(age_order)
    sns.barplot(x=age_grp.index, y=age_grp["mean"] * 100, ax=axes[0], palette="Blues")
    axes[0].axhline(base_rate, color="red", linestyle="--", label=f"Baseline ({base_rate:.1f}%)")
    axes[0].set_title("Readmission Rate by Age Bracket", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Readmission Rate (%)")
    axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=45)
    axes[0].legend(loc="upper left")

    # Gender
    gen_grp = df_train.groupby("gender")[target_col].agg(["mean", "count"])
    sns.barplot(x=gen_grp.index, y=gen_grp["mean"] * 100, ax=axes[1], palette="Purples")
    axes[1].axhline(base_rate, color="red", linestyle="--")
    axes[1].set_title("Readmission Rate by Gender", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("")

    # Race
    race_grp = df_train.groupby("race")[target_col].agg(["mean", "count"]).sort_values("mean", ascending=False)
    sns.barplot(x=race_grp.index, y=race_grp["mean"] * 100, ax=axes[2], palette="Greens_r")
    axes[2].axhline(base_rate, color="red", linestyle="--")
    axes[2].set_title("Readmission Rate by Race", fontsize=11, fontweight="bold")
    axes[2].set_ylabel("")
    axes[2].set_xticklabels(axes[2].get_xticklabels(), rotation=30)
    plt.suptitle("30-Day Readmission Rates Across Demographic Attributes", fontsize=13, fontweight="bold")
    utils.savefig("05_08_readmit_by_demographics.png")
    print("Saved 05_08_readmit_by_demographics.png")

    # 9. 05_09_readmit_by_clinical.png
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    clin_cols = ["A1Cresult", "max_glu_serum", "insulin", "change", "diabetesMed"]
    for i, col in enumerate(clin_cols):
        grp = df_train.groupby(col)[target_col].agg(["mean", "count"]).sort_values("mean", ascending=False)
        sns.barplot(x=grp.index, y=grp["mean"] * 100, ax=axes[i], palette="viridis")
        axes[i].axhline(base_rate, color="red", linestyle="--", label="Baseline" if i == 0 else "")
        axes[i].set_title(f"{col}", fontsize=11, fontweight="bold")
        axes[i].set_ylabel("Readmission Rate (%)" if i == 0 else "")
        axes[i].set_xlabel("")
        if col in ["A1Cresult", "max_glu_serum", "insulin"]:
            axes[i].set_xticklabels(axes[i].get_xticklabels(), rotation=30)
    axes[0].legend(loc="upper left")
    plt.suptitle("Readmission Rates by Glycemic Measurements and Medication Regimen", fontsize=13, fontweight="bold")
    utils.savefig("05_09_readmit_by_clinical.png")
    print("Saved 05_09_readmit_by_clinical.png")

    # 10. 05_10_readmit_by_admission.png
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    adm_cols = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
    titles = ["Admission Type", "Discharge Disposition", "Admission Source"]
    for i, (col, title) in enumerate(zip(adm_cols, titles)):
        grp = df_train.groupby(col)[target_col].agg(["mean", "count"]).sort_values("mean", ascending=False)
        sns.barplot(x=grp.index, y=grp["mean"] * 100, ax=axes[i], palette="magma")
        axes[i].axhline(base_rate, color="red", linestyle="--", label="Baseline" if i == 0 else "")
        axes[i].set_title(title, fontsize=11, fontweight="bold")
        axes[i].set_ylabel("Readmission Rate (%)" if i == 0 else "")
        axes[i].set_xlabel("")
        axes[i].set_xticklabels(axes[i].get_xticklabels(), rotation=30)
    axes[0].legend(loc="upper left")
    plt.suptitle("Readmission Rates across Admission and Discharge Pathways", fontsize=13, fontweight="bold")
    utils.savefig("05_10_readmit_by_admission.png")
    print("Saved 05_10_readmit_by_admission.png")

    # 11. 05_11_readmit_by_diagnosis.png
    diag1_grp = df_train["diag_1"].map(features.icd9_group)
    df_train_diag = df_train.copy()
    df_train_diag["diag_1_category"] = diag1_grp
    d_rates = df_train_diag.groupby("diag_1_category")[target_col].agg(["mean", "count"]).sort_values("mean", ascending=False)

    spec_top10 = df_train["medical_specialty"].value_counts().head(10).index
    spec_df = df_train[df_train["medical_specialty"].isin(spec_top10)]
    s_rates = spec_df.groupby("medical_specialty")[target_col].agg(["mean", "count"]).sort_values("mean", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(18, 5))
    sns.barplot(x=d_rates.index, y=d_rates["mean"] * 100, ax=axes[0], palette="rocket")
    axes[0].axhline(base_rate, color="red", linestyle="--", label=f"Baseline ({base_rate:.1f}%)")
    axes[0].set_title("Readmission Rate by Primary ICD-9 Diagnosis Group", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Readmission Rate (%)")
    axes[0].set_xlabel("")
    axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=35, ha="right")
    axes[0].legend(loc="upper right")

    sns.barplot(x=s_rates.index, y=s_rates["mean"] * 100, ax=axes[1], palette="mako")
    axes[1].axhline(base_rate, color="red", linestyle="--")
    axes[1].set_title("Readmission Rate by Top 10 Admitting Specialties", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("")
    axes[1].set_xlabel("")
    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=35, ha="right")

    plt.suptitle("Primary Diagnosis Category and Medical Specialty vs Readmission Risk", fontsize=13, fontweight="bold")
    utils.savefig("05_11_readmit_by_diagnosis.png")
    print("Saved 05_11_readmit_by_diagnosis.png")

    # 12. 05_12_readmit_by_prior_visits.png
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    # number_inpatient
    inp_binned = df_train["number_inpatient"].clip(upper=4).astype(str).replace({"4": "4+"})
    inp_rates = df_train.groupby(inp_binned)[target_col].agg(["mean", "count"]).reindex(["0", "1", "2", "3", "4+"])
    sns.barplot(x=inp_rates.index, y=inp_rates["mean"] * 100, ax=axes[0], palette="Reds")
    axes[0].axhline(base_rate, color="black", linestyle="--", label="Overall Baseline")
    for j, val in enumerate(inp_rates["mean"] * 100):
        axes[0].text(j, val + 1, f"{val:.1f}%\n(n={inp_rates['count'].iloc[j]:,})", ha="center", fontsize=8)
    axes[0].set_title("Prior Inpatient Admissions", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Readmission Rate (%)")
    axes[0].set_ylim(0, max(inp_rates["mean"] * 100) * 1.25)
    axes[0].legend(loc="upper left")

    # number_emergency
    em_binned = df_train["number_emergency"].clip(upper=3).astype(str).replace({"3": "3+"})
    em_rates = df_train.groupby(em_binned)[target_col].agg(["mean", "count"]).reindex(["0", "1", "2", "3+"])
    sns.barplot(x=em_rates.index, y=em_rates["mean"] * 100, ax=axes[1], palette="Oranges")
    axes[1].axhline(base_rate, color="black", linestyle="--")
    for j, val in enumerate(em_rates["mean"] * 100):
        axes[1].text(j, val + 1, f"{val:.1f}%\n(n={em_rates['count'].iloc[j]:,})", ha="center", fontsize=8)
    axes[1].set_title("Prior Emergency Visits", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("")
    axes[1].set_ylim(0, max(em_rates["mean"] * 100) * 1.25)

    # number_outpatient
    out_binned = df_train["number_outpatient"].clip(upper=3).astype(str).replace({"3": "3+"})
    out_rates = df_train.groupby(out_binned)[target_col].agg(["mean", "count"]).reindex(["0", "1", "2", "3+"])
    sns.barplot(x=out_rates.index, y=out_rates["mean"] * 100, ax=axes[2], palette="Greens")
    axes[2].axhline(base_rate, color="black", linestyle="--")
    for j, val in enumerate(out_rates["mean"] * 100):
        axes[2].text(j, val + 1, f"{val:.1f}%\n(n={out_rates['count'].iloc[j]:,})", ha="center", fontsize=8)
    axes[2].set_title("Prior Outpatient Visits", fontsize=11, fontweight="bold")
    axes[2].set_ylabel("")
    axes[2].set_ylim(0, max(out_rates["mean"] * 100) * 1.25)

    plt.suptitle("Dose-Response Effect of Prior Healthcare Utilization on 30-Day Readmission", fontsize=13, fontweight="bold")
    utils.savefig("05_12_readmit_by_prior_visits.png")
    print("Saved 05_12_readmit_by_prior_visits.png")

    # 13. 05_13_cramers_v.png
    def cramers_v(x, y):
        confusion_matrix = pd.crosstab(x, y)
        chi2 = stats.chi2_contingency(confusion_matrix)[0]
        n = confusion_matrix.sum().sum()
        phi2 = chi2 / n
        r, k = confusion_matrix.shape
        phi2corr = max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
        rcorr = r - ((r - 1) ** 2) / (n - 1)
        kcorr = k - ((k - 1) ** 2) / (n - 1)
        denominator = min((kcorr - 1), (rcorr - 1))
        if denominator <= 0:
            return 0.0
        return np.sqrt(phi2corr / denominator)

    cat_cols_for_v = [
        "discharge_disposition_id", "admission_source_id", "admission_type_id",
        "age", "race", "gender", "A1Cresult", "max_glu_serum", "insulin",
        "change", "diabetesMed"
    ]
    df_train_diag["diag_1_grp"] = diag1_grp
    cat_cols_for_v.append("diag_1_grp")

    cramer_results = []
    for c in cat_cols_for_v:
        valid = df_train_diag[[c, target_col]].dropna()
        cv = cramers_v(valid[c], valid[target_col])
        cramer_results.append({"Feature": c, "Cramers_V": cv})

    cv_df = pd.DataFrame(cramer_results).sort_values("Cramers_V", ascending=False)
    cv_df.to_csv(config.TAB / "cramers_v.csv", index=False)

    plt.figure(figsize=(9, 5))
    ax = sns.barplot(x="Cramers_V", y="Feature", data=cv_df, palette="plasma")
    for i, v in enumerate(cv_df["Cramers_V"].values):
        ax.text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=9)
    plt.title("Cramer's V Association with 30-Day Readmission Target", fontsize=12, fontweight="bold")
    plt.xlabel("Cramer's V (Bias-Corrected)")
    plt.xlim(0, max(cv_df["Cramers_V"].values) * 1.18)
    utils.savefig("05_13_cramers_v.png")
    print("Saved 05_13_cramers_v.png and cramers_v.csv")

    print("All 13 EDA figures and tables generated successfully!")

if __name__ == "__main__":
    run_eda()
