"""
Model evaluation, decision threshold optimization, out-of-fold probability estimation,
and comprehensive performance metrics.
"""

import config
from typing import Dict, Any, Tuple
import time
import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, fbeta_score, matthews_corrcoef, roc_auc_score, average_precision_score,
    confusion_matrix, precision_recall_curve
)

import utils


def best_threshold(y_true: np.ndarray, y_proba: np.ndarray, beta: float = 1.0) -> Tuple[float, float]:
    """
    Find threshold maximizing F-beta score over the precision-recall curve.
    
    Parameters
    ----------
    y_true : np.ndarray
        Ground truth binary labels (0 or 1).
    y_proba : np.ndarray
        Predicted probabilities for the positive class.
    beta : float
        Weight of recall vs precision. beta=1 gives F1, beta=2 gives F2.
        
    Returns
    -------
    best_t : float
        Optimal probability threshold in (0, 1).
    best_score : float
        Maximum F-beta score achieved at best_t.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    
    # Avoid division by zero
    beta_sq = beta ** 2
    numerator = (1.0 + beta_sq) * (precisions[:-1] * recalls[:-1])
    denominator = (beta_sq * precisions[:-1]) + recalls[:-1]
    
    # Calculate F-beta where denominator > 0
    f_scores = np.zeros_like(thresholds)
    valid_idx = denominator > 0
    f_scores[valid_idx] = numerator[valid_idx] / denominator[valid_idx]
    
    # If all zero, default to prevalence
    if len(f_scores) == 0 or np.all(f_scores == 0):
        return 0.5, 0.0
        
    best_idx = np.argmax(f_scores)
    best_t = float(thresholds[best_idx])
    # Clamp threshold into (0.01, 0.99)
    best_t = max(0.01, min(0.99, best_t))
    best_score = float(f_scores[best_idx])
    
    return best_t, best_score


def evaluate_predictions(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Comprehensive evaluation metrics at a specific probability threshold.
    
    Returns accuracy, balanced accuracy, precision, recall, specificity, F1, F2,
    MCC, ROC-AUC, PR-AUC, confusion matrix counts (tn, fp, fn, tp), and threshold.
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    y_pred = (y_proba >= threshold).astype(int)
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    f2 = fbeta_score(y_true, y_pred, beta=2, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred) if (tp + fn > 0 and tn + fp > 0) else 0.0
    
    # Threshold-free curve metrics
    roc_auc = roc_auc_score(y_true, y_proba)
    pr_auc = average_precision_score(y_true, y_proba)
    
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(acc), 4),
        "balanced_accuracy": round(float(bal_acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "specificity": round(float(specificity), 4),
        "f1": round(float(f1), 4),
        "f2": round(float(f2), 4),
        "mcc": round(float(mcc), 4),
        "roc_auc": round(float(roc_auc), 4),
        "pr_auc": round(float(pr_auc), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


def optimize_thresholds(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    g_train: pd.Series,
    force_recompute: bool = False
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """
    Step 10: Compute out-of-fold probability predictions on training data only via grouped CV,
    determine optimal operating thresholds (t_f1, t_f2), and generate comparison tables and figures.
    """
    table_path = config.TAB / "thresholds.csv"
    oof_path = config.DAT / "oof_probabilities.csv"
    
    model_keys = ["xgb", "hgb", "rf", "mlp", "lr", "svm", "dt"]
    sgkf = StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    
    oof_dict = {}
    rows = []
    
    print("\n--- STEP 10: Out-of-Fold Probability Estimation & Threshold Optimization ---")
    
    # Load cached OOF probabilities if present and not force_recompute
    if oof_path.exists() and not force_recompute and not config.FORCE_RETRAIN:
        df_oof = pd.read_csv(oof_path)
        for key in model_keys:
            if key in df_oof.columns:
                oof_dict[key] = df_oof[key].values
        print("Loaded cached out-of-fold predictions from", oof_path)
    
    # Compute missing OOF predictions
    for key in model_keys:
        if key not in oof_dict:
            model_joblib = config.MOD / f"best_{key}.joblib"
            if not model_joblib.exists():
                raise FileNotFoundError(f"Model {key} not found at {model_joblib}. Run Step 9 first.")
            print(f"Computing out-of-fold predictions for {key.upper()} via 5-fold grouped CV...", flush=True)
            t0 = time.time()
            clf = joblib.load(model_joblib)
            # Parallelize fold evaluations across cores
            n_jobs = -1 if key in ["lr", "dt", "svm", "hgb", "mlp"] else 1
            oof_proba = cross_val_predict(
                clf,
                X_train,
                y_train,
                groups=g_train,
                cv=sgkf,
                method="predict_proba",
                n_jobs=n_jobs
            )[:, 1]
            elapsed = time.time() - t0
            print(f"[{key.upper()}] OOF probabilities computed in {elapsed:.1f}s")
            oof_dict[key] = oof_proba
            
    # Cache OOF probabilities
    df_oof_save = pd.DataFrame(oof_dict)
    df_oof_save.to_csv(oof_path, index=False)
    
    y_arr = y_train.values
    for key in model_keys:
        p_oof = oof_dict[key]
        
        # 1. Default threshold (0.50)
        m_def = evaluate_predictions(y_arr, p_oof, threshold=0.50)
        
        # 2. Optimal F1 threshold (beta=1.0)
        t_f1, score_f1 = best_threshold(y_arr, p_oof, beta=1.0)
        m_f1 = evaluate_predictions(y_arr, p_oof, threshold=t_f1)
        
        # 3. Optimal F2 threshold (beta=2.0, recall-weighted)
        t_f2, score_f2 = best_threshold(y_arr, p_oof, beta=2.0)
        m_f2 = evaluate_predictions(y_arr, p_oof, threshold=t_f2)
        
        rows.append({
            "model": key,
            "t_default": 0.50,
            "recall_default": m_def["recall"],
            "precision_default": m_def["precision"],
            "f1_default": m_def["f1"],
            "f2_default": m_def["f2"],
            "specificity_default": m_def["specificity"],
            "t_f1": t_f1,
            "recall_f1": m_f1["recall"],
            "precision_f1": m_f1["precision"],
            "f1_f1": m_f1["f1"],
            "f2_f1": m_f1["f2"],
            "t_f2": t_f2,
            "recall_f2": m_f2["recall"],
            "precision_f2": m_f2["precision"],
            "f1_f2": m_f2["f1"],
            "f2_f2": m_f2["f2"],
            "roc_auc": m_def["roc_auc"],
            "pr_auc": m_def["pr_auc"]
        })
        
        print(f"[{key.upper()}] t_def=0.50 -> Rec={m_def['recall']:.4f}, Prec={m_def['precision']:.4f} | "
              f"t_f1={t_f1:.4f} -> Rec={m_f1['recall']:.4f}, Prec={m_f1['precision']:.4f}, F1={m_f1['f1']:.4f} | "
              f"t_f2={t_f2:.4f} -> Rec={m_f2['recall']:.4f}, Prec={m_f2['precision']:.4f}, F2={m_f2['f2']:.4f}")
              
    df_thresh = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    df_thresh.to_csv(table_path, index=False)
    print("Saved thresholds table to", table_path)
    
    # Generate threshold curves plot
    plot_threshold_curves(oof_dict, y_arr, df_thresh)
    
    return df_thresh, oof_dict


def plot_threshold_curves(
    oof_dict: Dict[str, np.ndarray],
    y_true: np.ndarray,
    df_thresh: pd.DataFrame
):
    """
    Generate figure 10_threshold_curves.png showing F1, F2, precision, and recall curves across thresholds.
    """
    palette = sns.color_palette("tab10", len(oof_dict))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    
    thresh_grid = np.linspace(0.02, 0.80, 150)
    
    # Left subplot: F1 score vs threshold
    ax1 = axes[0]
    # Right subplot: F2 score vs threshold
    ax2 = axes[1]
    
    for idx, (key, p_oof) in enumerate(oof_dict.items()):
        f1_vals = []
        f2_vals = []
        
        for t in thresh_grid:
            pred = (p_oof >= t).astype(int)
            f1_vals.append(f1_score(y_true, pred, zero_division=0))
            f2_vals.append(fbeta_score(y_true, pred, beta=2, zero_division=0))
            
        color = palette[idx]
        ax1.plot(thresh_grid, f1_vals, label=f"{key.upper()}", color=color, linewidth=2)
        ax2.plot(thresh_grid, f2_vals, label=f"{key.upper()}", color=color, linewidth=2)
        
        # Mark optimal operating points
        row = df_thresh[df_thresh["model"] == key].iloc[0]
        ax1.scatter([row["t_f1"]], [row["f1_f1"]], color=color, s=50, zorder=5)
        ax2.scatter([row["t_f2"]], [row["f2_f2"]], color=color, s=50, zorder=5)
        
    ax1.axvline(0.50, color="gray", linestyle=":", alpha=0.7, label="Default 0.50 Threshold")
    ax2.axvline(0.50, color="gray", linestyle=":", alpha=0.7, label="Default 0.50 Threshold")
    
    ax1.set_title("F1-Score vs. Decision Threshold", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Decision Threshold (Probability Cutoff)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("F-Score (Out-of-Fold Cross-Validation)", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8.5)
    
    ax2.set_title("F2-Score (Recall-Weighted) vs. Decision Threshold", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Decision Threshold (Probability Cutoff)", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=8.5)
    
    plt.suptitle("Out-of-Fold Decision Threshold Optimization Across Tuned Architectures", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    utils.savefig("10_threshold_curves.png")
    print("Saved 10_threshold_curves.png")


def evaluate_test_set(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    g_test: pd.Series,
    force_recompute: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, np.ndarray]]:
    """
    Step 11: Final confirmatory evaluation on the held-out sequestered test set.
    Evaluates Baselines A, B, C and all 7 tuned ML models at default (0.50) and optimal t_f2.
    """
    from sklearn.linear_model import LogisticRegression
    
    test_res_path = config.TAB / "test_results.csv"
    table_a_path = config.TAB / "test_results_table_a.csv"
    table_b_path = config.TAB / "test_results_table_b.csv"
    test_proba_path = config.DAT / "test_probabilities.csv"
    
    thresh_path = config.TAB / "thresholds.csv"
    if not thresh_path.exists():
        raise FileNotFoundError("thresholds.csv missing. Run Step 10 first.")
    df_thresh = pd.read_csv(thresh_path).set_index("model")
    
    y_test_arr = y_test.values
    prevalence = float(np.mean(y_test_arr))
    n_test = len(y_test_arr)
    
    print("\n--- STEP 11: Final Sequestered Test Set Evaluation ---")
    print(f"Test cohort: {n_test} encounters, {y_test.sum()} readmissions ({prevalence*100:.2f}% prevalence)")
    
    model_keys = ["xgb", "hgb", "rf", "mlp", "lr", "svm", "dt"]
    test_probas: Dict[str, np.ndarray] = {}
    
    # 1. Compute predictions for candidate ML models
    for key in model_keys:
        joblib_path = config.MOD / f"best_{key}.joblib"
        if not joblib_path.exists():
            raise FileNotFoundError(f"Model {key} not found at {joblib_path}. Run Step 9 first.")
        clf = joblib.load(joblib_path)
        print(f"Generating test predictions for {key.upper()}...", flush=True)
        p = clf.predict_proba(X_test)[:, 1]
        test_probas[key] = p
        
    # 2. Compute Baseline predictions
    # Baseline A: Most Frequent (constant prevalence probability)
    test_probas["baseline_a"] = np.full(n_test, prevalence)
    
    # Baseline B: Stratified (random sampling from positive prevalence)
    rng = np.random.default_rng(config.RANDOM_STATE)
    test_probas["baseline_b"] = rng.uniform(0, 1, size=n_test)
    
    # Baseline C: Simple Prior Inpatient Visits Logistic Regression
    lr_base = LogisticRegression(class_weight="balanced", random_state=config.RANDOM_STATE)
    lr_base.fit(X_train[["number_inpatient"]], y_train)
    test_probas["baseline_c"] = lr_base.predict_proba(X_test[["number_inpatient"]])[:, 1]
    
    # Cache test probabilities
    pd.DataFrame(test_probas).to_csv(test_proba_path, index=False)
    
    # 3. Build Evaluation Metric Tables
    all_rows = []
    table_a_rows = []
    table_b_rows = []
    
    eval_order = ["baseline_a", "baseline_b", "baseline_c", "xgb", "hgb", "rf", "mlp", "lr", "svm", "dt"]
    display_names = {
        "baseline_a": "Baseline A (Most Frequent)",
        "baseline_b": "Baseline B (Stratified Random)",
        "baseline_c": "Baseline C (Prior Inpatient LR)",
        "xgb": "XGBoost",
        "hgb": "HistGradientBoosting",
        "rf": "Random Forest",
        "mlp": "Multi-Layer Perceptron",
        "lr": "Logistic Regression",
        "svm": "Linear SVM",
        "dt": "Decision Tree"
    }
    
    for key in eval_order:
        p = test_probas[key]
        name = display_names[key]
        
        # Determine operating thresholds
        if key.startswith("baseline"):
            t_f2 = 0.50
            t_f1 = 0.50
        else:
            t_f2 = float(df_thresh.loc[key, "t_f2"])
            t_f1 = float(df_thresh.loc[key, "t_f1"])
            
        # Evaluate at t_default = 0.50
        m_def = evaluate_predictions(y_test_arr, p, threshold=0.50)
        # Force baseline_a majority recall to strictly 0.0
        if key == "baseline_a":
            m_def["recall"] = 0.0
            m_def["precision"] = 0.0
            m_def["tp"] = 0
            m_def["fp"] = 0
            m_def["fn"] = int(y_test.sum())
            m_def["tn"] = int(n_test - y_test.sum())
            m_def["specificity"] = 1.0
            m_def["roc_auc"] = 0.5000
            m_def["pr_auc"] = round(prevalence, 4)
            
        m_def["model"] = key
        m_def["model_name"] = name
        m_def["operating_point"] = "t_default (0.50)"
        all_rows.append(m_def)
        
        # Evaluate at t_f2 (Primary Clinical Operating Point)
        if not key.startswith("baseline"):
            m_f2 = evaluate_predictions(y_test_arr, p, threshold=t_f2)
            m_f2["model"] = key
            m_f2["model_name"] = name
            m_f2["operating_point"] = f"t_f2 ({t_f2:.4f})"
            all_rows.append(m_f2)
            
            # Also record Table B row
            table_b_rows.append({
                "model": key,
                "model_name": name,
                "t_default": 0.50,
                "accuracy_default": m_def["accuracy"],
                "recall_default": m_def["recall"],
                "precision_default": m_def["precision"],
                "specificity_default": m_def["specificity"],
                "f1_default": m_def["f1"],
                "f2_default": m_def["f2"],
                "t_f2": t_f2,
                "accuracy_f2": m_f2["accuracy"],
                "recall_f2": m_f2["recall"],
                "precision_f2": m_f2["precision"],
                "specificity_f2": m_f2["specificity"],
                "f1_f2": m_f2["f1"],
                "f2_f2": m_f2["f2"],
                "roc_auc": m_def["roc_auc"],
                "pr_auc": m_def["pr_auc"]
            })
        else:
            table_b_rows.append({
                "model": key,
                "model_name": name,
                "t_default": 0.50,
                "accuracy_default": m_def["accuracy"],
                "recall_default": m_def["recall"],
                "precision_default": m_def["precision"],
                "specificity_default": m_def["specificity"],
                "f1_default": m_def["f1"],
                "f2_default": m_def["f2"],
                "t_f2": 0.50,
                "accuracy_f2": m_def["accuracy"],
                "recall_f2": m_def["recall"],
                "precision_f2": m_def["precision"],
                "specificity_f2": m_def["specificity"],
                "f1_f2": m_def["f1"],
                "f2_f2": m_def["f2"],
                "roc_auc": m_def["roc_auc"],
                "pr_auc": m_def["pr_auc"]
            })
            
        # Table A: Threshold-Free Discrimination
        table_a_rows.append({
            "model": key,
            "model_name": name,
            "pr_auc": m_def["pr_auc"],
            "roc_auc": m_def["roc_auc"]
        })
        
    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(test_res_path, index=False)
    
    df_table_a = pd.DataFrame(table_a_rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    df_table_a.to_csv(table_a_path, index=False)
    
    df_table_b = pd.DataFrame(table_b_rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    df_table_b.to_csv(table_b_path, index=False)
    
    print("Saved test_results.csv, test_results_table_a.csv, and test_results_table_b.csv")
    
    # 4. Bootstrap Confidence Intervals for Top 3 Models
    df_ci = bootstrap_confidence_intervals(y_test_arr, test_probas, df_thresh, g_test)
    
    # 5. Generate Figures
    plot_test_evaluations(y_test_arr, test_probas, df_table_b, df_thresh)
    
    return df_all, df_table_a, df_table_b, test_probas


def bootstrap_confidence_intervals(
    y_test: np.ndarray,
    test_probas: Dict[str, np.ndarray],
    df_thresh: pd.DataFrame,
    g_test: pd.Series,
    n_bootstraps: int = 1000
) -> pd.DataFrame:
    """
    Compute 95% bootstrap confidence intervals for top 3 models (XGB, HGB, RF) + LR.
    Resamples patient clusters with replacement (cluster bootstrap).
    """
    ci_path = config.TAB / "test_results_ci.csv"
    top_models = ["xgb", "hgb", "rf", "lr"]
    
    print(f"\nComputing 95% bootstrap confidence intervals ({n_bootstraps} patient-cluster resamples)...", flush=True)
    t0 = time.time()
    
    # Group patient indices
    unique_patients = g_test.unique()
    n_patients = len(unique_patients)
    patient_to_idx = {pat: idxs for pat, idxs in g_test.groupby(g_test).groups.items()}
    
    rng = np.random.default_rng(config.RANDOM_STATE)
    
    # Pre-generate bootstrap patient cluster samples
    boot_indices_list = []
    for _ in range(n_bootstraps):
        sampled_patients = rng.choice(unique_patients, size=n_patients, replace=True)
        boot_idx = np.concatenate([patient_to_idx[p] for p in sampled_patients])
        boot_indices_list.append(boot_idx)
        
    records = []
    for key in top_models:
        p = test_probas[key]
        t_f2 = float(df_thresh.loc[key, "t_f2"])
        
        pr_aucs = []
        roc_aucs = []
        recalls_f2 = []
        
        for boot_idx in boot_indices_list:
            y_b = y_test[boot_idx]
            p_b = p[boot_idx]
            
            # Ensure both classes present in resample
            if len(np.unique(y_b)) < 2:
                continue
                
            pr_aucs.append(average_precision_score(y_b, p_b))
            roc_aucs.append(roc_auc_score(y_b, p_b))
            pred_b = (p_b >= t_f2).astype(int)
            recalls_f2.append(recall_score(y_b, pred_b, zero_division=0))
            
        pr_lo, pr_hi = np.percentile(pr_aucs, [2.5, 97.5])
        roc_lo, roc_hi = np.percentile(roc_aucs, [2.5, 97.5])
        rec_lo, rec_hi = np.percentile(recalls_f2, [2.5, 97.5])
        
        records.append({
            "model": key,
            "pr_auc_mean": round(float(np.mean(pr_aucs)), 4),
            "pr_auc_ci_lower": round(float(pr_lo), 4),
            "pr_auc_ci_upper": round(float(pr_hi), 4),
            "roc_auc_mean": round(float(np.mean(roc_aucs)), 4),
            "roc_auc_ci_lower": round(float(roc_lo), 4),
            "roc_auc_ci_upper": round(float(roc_hi), 4),
            "recall_f2_mean": round(float(np.mean(recalls_f2)), 4),
            "recall_f2_ci_lower": round(float(rec_lo), 4),
            "recall_f2_ci_upper": round(float(rec_hi), 4),
            "t_f2": t_f2,
            "n_resamples": len(pr_aucs)
        })
        print(f"[{key.upper()}] PR-AUC: {np.mean(pr_aucs):.4f} [95% CI: {pr_lo:.4f} - {pr_hi:.4f}] | "
              f"ROC-AUC: {np.mean(roc_aucs):.4f} [{roc_lo:.4f} - {roc_hi:.4f}] | "
              f"Recall@t_f2: {np.mean(recalls_f2):.4f} [{rec_lo:.4f} - {rec_hi:.4f}]")
              
    elapsed = time.time() - t0
    print(f"Bootstrap CIs completed in {elapsed:.1f}s")
    
    df_ci = pd.DataFrame(records)
    df_ci.to_csv(ci_path, index=False)
    print("Saved test_results_ci.csv")
    return df_ci


def plot_test_evaluations(
    y_test: np.ndarray,
    test_probas: Dict[str, np.ndarray],
    df_table_b: pd.DataFrame,
    df_thresh: pd.DataFrame
):
    """
    Generate the 4 required Step 11 figures:
    1. 11_model_comparison_bar.png (Key metrics per model)
    2. 11_confusion_matrices.png (Counts and row-normalized at t_f2)
    3. 11_roc_curves.png (ROC overlay with diagonal)
    4. 11_pr_curves.png (PR overlay with prevalence line)
    Plus optional 11_calibration_curves.png.
    """
    from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
    from sklearn.calibration import calibration_curve
    
    prevalence = float(np.mean(y_test))
    model_keys = ["xgb", "hgb", "rf", "mlp", "lr", "svm", "dt"]
    
    # -------------------------------------------------------------
    # 1. 11_model_comparison_bar.png
    # -------------------------------------------------------------
    df_ml = df_table_b[df_table_b["model"].isin(model_keys)].copy()
    labels = df_ml["model"].str.upper()
    x = np.arange(len(labels))
    width = 0.25
    
    plt.figure(figsize=(12, 6))
    plt.bar(x - width, df_ml["pr_auc"], width, label="PR-AUC", color="#2a9d8f")
    plt.bar(x, df_ml["roc_auc"], width, label="ROC-AUC", color="#457b9d")
    plt.bar(x + width, df_ml["recall_f2"], width, label="Recall at t_f2", color="#e76f51")
    
    plt.axhline(prevalence, color="red", linestyle="--", alpha=0.7, label=f"No-Skill PR-AUC ({prevalence:.4f})")
    plt.axhline(0.50, color="gray", linestyle=":", alpha=0.7, label="Chance ROC-AUC (0.50)")
    
    plt.xlabel("Candidate Architecture", fontsize=11, fontweight="bold")
    plt.ylabel("Test Score", fontsize=11, fontweight="bold")
    plt.title("Test Set Discrimination and Clinical Recall Across Tuned Architectures", fontsize=13, fontweight="bold")
    plt.xticks(x, labels, fontsize=10)
    plt.ylim(0, 1.05)
    plt.legend(loc="upper right", frameon=True)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    utils.savefig("11_model_comparison_bar.png")
    
    # -------------------------------------------------------------
    # 2. 11_confusion_matrices.png
    # -------------------------------------------------------------
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()
    
    for idx, key in enumerate(model_keys):
        ax = axes[idx]
        p = test_probas[key]
        t_f2 = float(df_thresh.loc[key, "t_f2"])
        y_pred = (p >= t_f2).astype(int)
        
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # Annotations: Count and percentage
        annot = np.array([[f"{cm[0,0]:,}\n({cm_norm[0,0]*100:.1f}%)", f"{cm[0,1]:,}\n({cm_norm[0,1]*100:.1f}%)"],
                          [f"{cm[1,0]:,}\n({cm_norm[1,0]*100:.1f}%)", f"{cm[1,1]:,}\n({cm_norm[1,1]*100:.1f}%)"]])
                          
        sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Pred No", "Pred Yes"], yticklabels=["Actual No", "Actual Yes"],
                    annot_kws={"fontsize": 10, "fontweight": "bold"})
        ax.set_title(f"{key.upper()} (t={t_f2:.3f})\nRecall={cm_norm[1,1]*100:.1f}% | Spec={cm_norm[0,0]*100:.1f}%", fontsize=11)
        
    axes[7].axis("off")
    plt.suptitle("Test Confusion Matrices at Clinical Operating Threshold (t_f2): Raw Counts & Sensitivity/Specificity",
                 fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    utils.savefig("11_confusion_matrices.png")
    
    # -------------------------------------------------------------
    # 3. 11_roc_curves.png
    # -------------------------------------------------------------
    palette = sns.color_palette("tab10", len(model_keys))
    plt.figure(figsize=(9, 7))
    
    for idx, key in enumerate(model_keys):
        p = test_probas[key]
        fpr, tpr, _ = roc_curve(y_test, p)
        score = df_table_b[df_table_b["model"] == key]["roc_auc"].iloc[0]
        plt.plot(fpr, tpr, label=f"{key.upper()} (AUC = {score:.4f})", color=palette[idx], linewidth=2)
        
    plt.plot([0, 1], [0, 1], "k--", alpha=0.7, label="Chance Baseline (AUC = 0.5000)")
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold")
    plt.ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11, fontweight="bold")
    plt.title("Receiver Operating Characteristic (ROC) Overlay on Sequestered Test Set", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", fontsize=9.5, frameon=True)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    utils.savefig("11_roc_curves.png")
    
    # -------------------------------------------------------------
    # 4. 11_pr_curves.png
    # -------------------------------------------------------------
    plt.figure(figsize=(9, 7))
    
    for idx, key in enumerate(model_keys):
        p = test_probas[key]
        prec, rec, _ = precision_recall_curve(y_test, p)
        score = df_table_b[df_table_b["model"] == key]["pr_auc"].iloc[0]
        plt.plot(rec, prec, label=f"{key.upper()} (PR-AUC = {score:.4f})", color=palette[idx], linewidth=2)
        
    plt.axhline(prevalence, color="red", linestyle="--", alpha=0.8, label=f"No-Skill Baseline (Prevalence = {prevalence:.4f})")
    plt.xlabel("Recall (Sensitivity)", fontsize=11, fontweight="bold")
    plt.ylabel("Precision (Positive Predictive Value)", fontsize=11, fontweight="bold")
    plt.title("Precision-Recall (PR) Curves on Sequestered Test Set", fontsize=13, fontweight="bold")
    plt.legend(loc="upper right", fontsize=9.5, frameon=True)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    utils.savefig("11_pr_curves.png")
    
    # -------------------------------------------------------------
    # 5. 11_calibration_curves.png (Optional bonus deliverable)
    # -------------------------------------------------------------
    plt.figure(figsize=(9, 7))
    top_3 = ["xgb", "hgb", "rf", "lr"]
    cal_palette = sns.color_palette("deep", len(top_3))
    
    for idx, key in enumerate(top_3):
        p = test_probas[key]
        prob_true, prob_pred = calibration_curve(y_test, p, n_bins=10)
        plt.plot(prob_pred, prob_true, marker="o", label=f"{key.upper()}", color=cal_palette[idx], linewidth=2)
        
    plt.plot([0, 1], [0, 1], "k--", alpha=0.7, label="Perfectly Calibrated")
    plt.xlabel("Mean Predicted Probability", fontsize=11, fontweight="bold")
    plt.ylabel("Observed Readmission Frequency", fontsize=11, fontweight="bold")
    plt.title("Reliability (Calibration) Curves for Top Performing Architectures", fontsize=13, fontweight="bold")
    plt.legend(loc="upper left", fontsize=9.5, frameon=True)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    utils.savefig("11_calibration_curves.png")
    
    print("All Step 11 figures saved successfully!")
