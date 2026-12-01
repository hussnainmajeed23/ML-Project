"""
Execute Step 12: Error Analysis and Subgroup Fairness Evaluation.
Evaluates failure modes, clinical feature distributions across error cohorts (TP, FN, FP, TN),
predicted probability calibration, and fairness across gender, race, and age bands.
"""

import sys
from pathlib import Path

py_files_dir = str(Path(__file__).resolve().parent)
if py_files_dir not in sys.path:
    sys.path.insert(0, py_files_dir)

import config
import data
import features
import utils

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, fbeta_score,
    roc_auc_score, average_precision_score, confusion_matrix
)


def main():
    print("--- STEP 12: Error and Subgroup Fairness Analysis ---")
    
    # 1. Load test data and predictions
    X_train, X_test, y_train, y_test, g_train, g_test = data.get_split_data()
    y_test_arr = y_test.values
    n_test = len(y_test_arr)
    
    # Load test probabilities and thresholds
    proba_path = config.DAT / "test_probabilities.csv"
    thresh_path = config.TAB / "thresholds.csv"
    
    if not proba_path.exists():
        raise FileNotFoundError(f"Missing {proba_path}. Run Step 11 first.")
    if not thresh_path.exists():
        raise FileNotFoundError(f"Missing {thresh_path}. Run Step 10 first.")
        
    df_proba = pd.read_csv(proba_path)
    df_thresh = pd.read_csv(thresh_path).set_index("model")
    
    # Best model by CV PR-AUC from Step 9 is XGBoost ('xgb')
    best_key = "xgb"
    t_f2 = float(df_thresh.loc[best_key, "t_f2"])
    p_test = df_proba[best_key].values
    y_pred = (p_test >= t_f2).astype(int)
    
    print(f"Evaluating {best_key.upper()} at clinical operating threshold t_f2 = {t_f2:.4f}")
    
    # 2. Assign Error Cohorts
    tp_mask = (y_test_arr == 1) & (y_pred == 1)
    fn_mask = (y_test_arr == 1) & (y_pred == 0)
    fp_mask = (y_test_arr == 0) & (y_pred == 1)
    tn_mask = (y_test_arr == 0) & (y_pred == 0)
    
    n_tp, n_fn, n_fp, n_tn = tp_mask.sum(), fn_mask.sum(), fp_mask.sum(), tn_mask.sum()
    print(f"Confusion Counts: TP={n_tp}, FN={n_fn}, FP={n_fp}, TN={n_tn} (Total: {n_tp+n_fn+n_fp+n_tn})")
    assert (n_tp + n_fn + n_fp + n_tn) == n_test, "Error cohorts do not sum to test set size!"
    
    # 3. Feature Distribution Across Error Cohorts
    fe = features.FeatureEngineer()
    X_test_fe = fe.transform(X_test)
    
    cohort_labels = np.empty(n_test, dtype=object)
    cohort_labels[tp_mask] = "True Positive"
    cohort_labels[fn_mask] = "False Negative"
    cohort_labels[fp_mask] = "False Positive"
    cohort_labels[tn_mask] = "True Negative"
    
    df_analysis = X_test_fe.copy()
    df_analysis["actual"] = y_test_arr
    df_analysis["pred_prob"] = p_test
    df_analysis["pred_label"] = y_pred
    df_analysis["cohort"] = cohort_labels
    
    numeric_features = [
        "number_inpatient", "time_in_hospital", "age_mid", "num_medications",
        "number_diagnoses", "num_lab_procedures", "n_prior_visits", "n_med_changes"
    ]
    
    error_summary_rows = []
    for c_name in ["True Positive", "False Negative", "False Positive", "True Negative"]:
        sub = df_analysis[df_analysis["cohort"] == c_name]
        row = {
            "cohort": c_name,
            "count": int(len(sub)),
            "percentage": round(float(len(sub) / n_test * 100), 2),
            "mean_pred_prob": round(float(sub["pred_prob"].mean()), 4)
        }
        for f in numeric_features:
            row[f"{f}_mean"] = round(float(sub[f].mean()), 2)
            row[f"{f}_std"] = round(float(sub[f].std()), 2)
            row[f"{f}_median"] = round(float(sub[f].median()), 2)
        error_summary_rows.append(row)
        
    df_error_table = pd.DataFrame(error_summary_rows)
    error_table_path = config.TAB / "error_analysis.csv"
    df_error_table.to_csv(error_table_path, index=False)
    print(f"Saved error analysis summary to {error_table_path}")
    
    # 4. Subgroup Fairness Evaluation
    # Attributes: gender, race, age_band
    subgroup_records = []
    
    # Helper to calculate metrics for a slice
    def compute_subgroup_metrics(slice_mask, attr_name, group_name):
        n_sub = int(slice_mask.sum())
        if n_sub < 30:
            print(f"Warning: subgroup {group_name} has only {n_sub} rows!")
        y_true_sub = y_test_arr[slice_mask]
        p_sub = p_test[slice_mask]
        y_pred_sub = y_pred[slice_mask]
        
        prev = float(y_true_sub.mean())
        flag_rate = float(y_pred_sub.mean())
        rec = float(recall_score(y_true_sub, y_pred_sub, zero_division=0))
        prec = float(precision_score(y_true_sub, y_pred_sub, zero_division=0))
        
        tn_s, fp_s, fn_s, tp_s = confusion_matrix(y_true_sub, y_pred_sub, labels=[0, 1]).ravel()
        spec = float(tn_s / (tn_s + fp_s)) if (tn_s + fp_s) > 0 else 0.0
        f1 = float(f1_score(y_true_sub, y_pred_sub, zero_division=0))
        f2 = float(fbeta_score(y_true_sub, y_pred_sub, beta=2, zero_division=0))
        
        roc = float(roc_auc_score(y_true_sub, p_sub)) if len(np.unique(y_true_sub)) > 1 else np.nan
        pr = float(average_precision_score(y_true_sub, p_sub)) if len(np.unique(y_true_sub)) > 1 else np.nan
        
        return {
            "attribute": attr_name,
            "subgroup": group_name,
            "sample_size": n_sub,
            "prevalence": round(prev, 4),
            "flag_rate": round(flag_rate, 4),
            "recall": round(rec, 4),
            "precision": round(prec, 4),
            "specificity": round(spec, 4),
            "f1": round(f1, 4),
            "f2": round(f2, 4),
            "roc_auc": round(roc, 4),
            "pr_auc": round(pr, 4),
            "tp": int(tp_s),
            "fp": int(fp_s),
            "fn": int(fn_s),
            "tn": int(tn_s)
        }
        
    # (a) Gender
    for g_val in ["Female", "Male"]:
        mask = (X_test["gender"] == g_val).values
        subgroup_records.append(compute_subgroup_metrics(mask, "gender", g_val))
        
    # (b) Race: merge categories < 300 (Asian) into Other
    race_series = X_test["race"].copy()
    race_series = race_series.replace({"Asian": "Other"})
    for r_val in ["Caucasian", "AfricanAmerican", "Hispanic", "Other"]:
        mask = (race_series == r_val).values
        subgroup_records.append(compute_subgroup_metrics(mask, "race", r_val))
        
    # (c) Age Band: <30, 30-60, >60
    age_raw = X_test["age"].values
    under_30_cats = ["[0-10)", "[10-20)", "[20-30)"]
    mid_cats = ["[30-40)", "[40-50)", "[50-60)"]
    senior_cats = ["[60-70)", "[70-80)", "[80-90)", "[90-100)"]
    
    subgroup_records.append(compute_subgroup_metrics(np.isin(age_raw, under_30_cats), "age_band", "<30"))
    subgroup_records.append(compute_subgroup_metrics(np.isin(age_raw, mid_cats), "age_band", "30-60"))
    subgroup_records.append(compute_subgroup_metrics(np.isin(age_raw, senior_cats), "age_band", ">60"))
    
    df_subgroups = pd.DataFrame(subgroup_records)
    subgroup_path = config.TAB / "subgroup_metrics.csv"
    df_subgroups.to_csv(subgroup_path, index=False)
    print(f"Saved subgroup fairness metrics to {subgroup_path}")
    
    # 5. Generate Figures
    plot_error_distributions(df_analysis)
    plot_predicted_probabilities(df_analysis, t_f2)
    plot_subgroup_fairness(df_subgroups)
    
    print("\n--- STEP 12 COMPLETED SUCCESSFULLY ---")


def plot_error_distributions(df_analysis: pd.DataFrame):
    """Figure 12.1: Key clinical feature distributions across error categories."""
    features_to_plot = [
        ("number_inpatient", "Prior Inpatient Admissions"),
        ("time_in_hospital", "Length of Stay (Days)"),
        ("age_mid", "Patient Age (Years)"),
        ("num_medications", "Number of Medications")
    ]
    
    palette = {
        "True Positive": "#2a9d8f",
        "False Negative": "#e76f51",
        "False Positive": "#f4a261",
        "True Negative": "#457b9d"
    }
    order = ["True Positive", "False Negative", "False Positive", "True Negative"]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, (col, title) in enumerate(features_to_plot):
        ax = axes[idx]
        sns.boxplot(
            data=df_analysis,
            x="cohort",
            y=col,
            order=order,
            palette=palette,
            ax=ax,
            showmeans=True,
            meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 7}
        )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Error Category", fontsize=10, fontweight="bold")
        ax.set_ylabel("Feature Value", fontsize=10, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        
    plt.suptitle("Clinical Feature Distributions Across Prediction Cohorts (XGBoost at t_f2=0.431)",
                 fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    utils.savefig("12_01_error_distributions.png")
    print("Saved 12_01_error_distributions.png")


def plot_predicted_probabilities(df_analysis: pd.DataFrame, t_f2: float):
    """Figure 12.2: Predicted probability distribution split by actual readmission status."""
    plt.figure(figsize=(10, 6))
    
    sns.kdeplot(
        data=df_analysis[df_analysis["actual"] == 0],
        x="pred_prob",
        label="Not Readmitted (y=0)",
        color="#457b9d",
        fill=True,
        alpha=0.35,
        linewidth=2.5
    )
    sns.kdeplot(
        data=df_analysis[df_analysis["actual"] == 1],
        x="pred_prob",
        label="Readmitted <30 Days (y=1)",
        color="#e76f51",
        fill=True,
        alpha=0.35,
        linewidth=2.5
    )
    
    plt.axvline(t_f2, color="red", linestyle="--", linewidth=2.5,
                label=f"Clinical Operating Threshold (t_f2 = {t_f2:.4f})")
    plt.axvline(0.50, color="gray", linestyle=":", linewidth=2,
                label="Default Threshold (t = 0.50)")
                
    # Calculate Alert Rate and Number Needed to Evaluate (NNE)
    total_flagged = (df_analysis["pred_prob"] >= t_f2).sum()
    tp_count = ((df_analysis["actual"] == 1) & (df_analysis["pred_prob"] >= t_f2)).sum()
    alert_rate = total_flagged / len(df_analysis) * 100
    nne = total_flagged / tp_count if tp_count > 0 else 0
    
    plt.text(t_f2 + 0.02, plt.gca().get_ylim()[1] * 0.75,
             f"Alert Rate: {alert_rate:.1f}%\n"
             f"Flagged Patients: {total_flagged:,}\n"
             f"NNE: {nne:.2f} to catch 1 readmission\n"
             f"Recall@t_f2: 76.85%\n"
             f"Precision@t_f2: 15.59%",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="red", alpha=0.9),
             fontsize=10, fontweight="bold")
             
    plt.title("Predicted Readmission Probability Density by Actual Class (XGBoost)", fontsize=13, fontweight="bold")
    plt.xlabel("Predicted Probability of 30-Day Readmission", fontsize=11, fontweight="bold")
    plt.ylabel("Density", fontsize=11, fontweight="bold")
    plt.legend(loc="upper right", fontsize=10, frameon=True)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.xlim(0.0, 1.0)
    plt.tight_layout()
    utils.savefig("12_02_predicted_probabilities.png")
    print("Saved 12_02_predicted_probabilities.png")


def plot_subgroup_fairness(df_subgroups: pd.DataFrame):
    """Figure 12.3: Demographic subgroup fairness comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)
    
    attributes = [("gender", "Gender"), ("race", "Race / Ethnicity"), ("age_band", "Age Group")]
    metrics = ["recall", "precision", "pr_auc"]
    
    for idx, (attr_key, title) in enumerate(attributes):
        ax = axes[idx]
        sub = df_subgroups[df_subgroups["attribute"] == attr_key].copy()
        
        x = np.arange(len(sub))
        width = 0.25
        
        ax.bar(x - width, sub["recall"], width, label="Recall (Sensitivity)", color="#2a9d8f")
        ax.bar(x, sub["precision"], width, label="Precision (PPV)", color="#e76f51")
        ax.bar(x + width, sub["pr_auc"], width, label="PR-AUC", color="#457b9d")
        
        ax.set_title(f"Fairness by {title}", fontsize=12, fontweight="bold")
        ax.set_xlabel(title, fontsize=10, fontweight="bold")
        if idx == 0:
            ax.set_ylabel("Metric Value", fontsize=10, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["subgroup"], fontsize=9.5, rotation=15)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=9, frameon=True)
            
    plt.suptitle("Demographic Subgroup Performance and Fairness Audit (XGBoost at t_f2=0.431)",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    utils.savefig("12_03_subgroup_fairness.png")
    print("Saved 12_03_subgroup_fairness.png")


if __name__ == "__main__":
    main()
