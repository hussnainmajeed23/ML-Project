"""
Model registry, baseline definition, hyperparameter search spaces, and default cross-validation.
"""

from typing import Dict, Any, Tuple
import time
import pandas as pd
import numpy as np
from scipy.stats import loguniform

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

import config
import features


def get_models(y_train: pd.Series = None) -> Dict[str, Pipeline]:
    """
    Construct the 7 candidate model pipelines.
    
    Each model is wrapped in a Pipeline with build_preprocessor() as its first step.
    
    Parameters
    ----------
    y_train : pd.Series, optional
        Training target series used strictly to calculate scale_pos_weight for XGBoost.
        
    Returns
    -------
    Dict[str, Pipeline]
        Dictionary of model pipelines keyed by shorthand names ('lr', 'dt', 'rf', 'hgb', 'xgb', 'svm', 'mlp').
    """
    if y_train is not None:
        neg_count = (y_train == 0).sum()
        pos_count = (y_train == 1).sum()
        scale_pos_weight = float(neg_count / pos_count) if pos_count > 0 else 1.0
    else:
        # Fallback to training set ratio if not passed
        train_path = config.DAT / "train.csv"
        df_train = pd.read_csv(train_path, usecols=[config.TARGET], low_memory=False)
        neg_count = (df_train[config.TARGET] == 0).sum()
        pos_count = (df_train[config.TARGET] == 1).sum()
        scale_pos_weight = float(neg_count / pos_count) if pos_count > 0 else 1.0

    raw_models = {
        "lr": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=config.RANDOM_STATE
        ),
        "dt": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=config.RANDOM_STATE
        ),
        "rf": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=config.RANDOM_STATE
        ),
        "hgb": HistGradientBoostingClassifier(
            class_weight="balanced",
            random_state=config.RANDOM_STATE
        ),
        "xgb": XGBClassifier(
            tree_method="hist",
            eval_metric="aucpr",
            scale_pos_weight=scale_pos_weight,
            n_jobs=-1,
            random_state=config.RANDOM_STATE
        ),
        "svm": CalibratedClassifierCV(
            estimator=LinearSVC(
                class_weight="balanced",
                dual="auto",
                max_iter=2000,
                random_state=config.RANDOM_STATE
            ),
            cv=3
        ),
        "mlp": MLPClassifier(
            hidden_layer_sizes=(64,),
            early_stopping=True,
            random_state=config.RANDOM_STATE
        )
    }

    # Wrap each in full Pipeline with preprocessor
    pipelines = {
        key: Pipeline([
            ("pre", features.build_preprocessor()),
            ("model", clf)
        ])
        for key, clf in raw_models.items()
    }
    return pipelines


def get_search_spaces() -> Dict[str, Dict[str, Any]]:
    """
    Return hyperparameter search distributions for each model (used in Step 9).
    """
    spaces = {
        "lr": {
            "model__C": loguniform(1e-3, 1e2)
        },
        "dt": {
            "model__max_depth": [3, 5, 7, 10, 15],
            "model__min_samples_leaf": [10, 20, 50, 100],
            "model__criterion": ["gini", "entropy"]
        },
        "rf": {
            "model__n_estimators": [200, 400],
            "model__max_depth": [8, 12, 16, None],
            "model__min_samples_leaf": [5, 10, 20],
            "model__max_features": ["sqrt", 0.3]
        },
        "hgb": {
            "model__learning_rate": loguniform(0.01, 0.2),
            "model__max_leaf_nodes": [15, 31, 63],
            "model__min_samples_leaf": [20, 50, 100],
            "model__l2_regularization": loguniform(1e-3, 10),
            "model__max_iter": [200, 400]
        },
        "xgb": {
            "model__n_estimators": [300, 500, 800],
            "model__learning_rate": loguniform(0.01, 0.2),
            "model__max_depth": [3, 4, 5, 6, 8],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.6, 0.8, 1.0],
            "model__min_child_weight": [1, 5, 10],
            "model__reg_lambda": loguniform(0.1, 10)
        },
        "svm": {
            "model__estimator__C": loguniform(1e-3, 1)
        },
        "mlp": {
            "model__hidden_layer_sizes": [(64,), (128,), (128, 64)],
            "model__alpha": loguniform(1e-5, 1e-2),
            "model__learning_rate_init": loguniform(1e-4, 1e-2)
        }
    }
    return spaces


def tune_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    g_train: pd.Series,
    force_retrain: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Execute RandomizedSearchCV with 5-fold StratifiedGroupKFold for all 7 models.
    Caches best estimators to outputs/models/best_<key>.joblib and generates tuning tables.
    """
    import joblib
    from sklearn.model_selection import RandomizedSearchCV

    default_cv_path = config.TAB / "default_cv.csv"
    if not default_cv_path.exists():
        raise FileNotFoundError("default_cv.csv missing. Run Step 8 first.")
    df_default = pd.read_csv(default_cv_path).set_index("model")

    comp_path = config.TAB / "default_vs_tuned_cv.csv"
    best_params_path = config.TAB / "best_params.csv"
    tuning_res_path = config.TAB / "tuning_results.csv"

    all_models = get_models(y_train)
    spaces = get_search_spaces()
    sgkf = StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    # Budget allocation: reduce RF slightly to stay within time budget while thoroughly exploring parameters
    n_iters = {
        "lr": 15 if not config.FAST_MODE else 2,
        "dt": 20 if not config.FAST_MODE else 2,
        "rf": 6 if not config.FAST_MODE else 2,   # 6 iters * 5 folds * 300 trees ~ 15 mins
        "hgb": 15 if not config.FAST_MODE else 2,
        "xgb": 15 if not config.FAST_MODE else 2,
        "svm": 8 if not config.FAST_MODE else 2,
        "mlp": 8 if not config.FAST_MODE else 2
    }

    all_tuning_records = []
    best_params_records = []
    comparison_records = []

    print(f"Starting Step 9 hyperparameter tuning (FAST_MODE={config.FAST_MODE})...")

    for key, pipe in all_models.items():
        joblib_path = config.MOD / f"best_{key}.joblib"
        n_it = n_iters[key]
        print(f"\n--- Tuning {key.upper()} ({n_it} iterations, 5 folds) ---")
        t0 = time.time()

        # Parallelize at search level for single-threaded models, internal level for ensembles
        search_n_jobs = -1 if key in ["lr", "dt", "svm", "hgb", "mlp"] else 1

        search = RandomizedSearchCV(
            pipe,
            param_distributions=spaces[key],
            n_iter=n_it,
            scoring="average_precision",
            cv=sgkf,
            n_jobs=search_n_jobs,
            refit=True,
            random_state=config.RANDOM_STATE,
            verbose=1
        )
        search.fit(X_train, y_train, groups=g_train)
        elapsed = time.time() - t0

        # Cache best model
        joblib.dump(search.best_estimator_, joblib_path)
        best_score = float(search.best_score_)
        best_params_clean = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        print(f"[{key.upper()}] Best PR-AUC: {best_score:.4f} in {elapsed:.1f}s | Params: {best_params_clean}")

        # Record cv_results_
        cv_res = pd.DataFrame(search.cv_results_)
        cv_res["model"] = key
        all_tuning_records.append(cv_res)

        best_params_records.append({
            "model": key,
            "best_pr_auc": round(best_score, 4),
            "best_params": str(best_params_clean),
            "tuning_time_sec": round(elapsed, 2)
        })

        def_score = float(df_default.loc[key, "pr_auc_mean"])
        diff = best_score - def_score
        pct_imp = (diff / def_score) * 100.0 if def_score > 0 else 0.0

        comparison_records.append({
            "model": key,
            "default_pr_auc": round(def_score, 4),
            "tuned_pr_auc": round(best_score, 4),
            "pr_auc_diff": round(diff, 4),
            "pct_improvement": round(pct_imp, 2)
        })

    # Save tables
    df_comp = pd.DataFrame(comparison_records).sort_values("tuned_pr_auc", ascending=False).reset_index(drop=True)
    df_comp.to_csv(comp_path, index=False)

    df_best = pd.DataFrame(best_params_records).sort_values("best_pr_auc", ascending=False).reset_index(drop=True)
    df_best.to_csv(best_params_path, index=False)

    df_all_tuning = pd.concat(all_tuning_records, ignore_index=True)
    df_all_tuning.to_csv(tuning_res_path, index=False)

    # Plot tuning effect
    plot_tuning_effect(df_comp)

    return df_comp, df_best, df_all_tuning


def plot_tuning_effect(df_comp: pd.DataFrame):
    """
    Generate 09_tuning_effect.png comparing default vs tuned PR-AUC.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    import utils

    df_plot = df_comp.copy()
    labels = df_plot["model"].str.upper()
    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(10, 5.5))
    bars1 = plt.bar(x - width/2, df_plot["default_pr_auc"], width, label="Default CV PR-AUC", color="#5c768d")
    bars2 = plt.bar(x + width/2, df_plot["tuned_pr_auc"], width, label="Tuned CV PR-AUC", color="#2a9d8f")

    # Add no-skill baseline line
    plt.axhline(0.1139, color="red", linestyle="--", alpha=0.7, label="No-Skill Baseline (0.1139)")

    # Annotate values above bars
    for bar in bars1:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, h + 0.003, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, h + 0.003, f"{h:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    plt.xlabel("Model Archetype", fontsize=11, fontweight="bold")
    plt.ylabel("5-Fold CV PR-AUC (Average Precision)", fontsize=11, fontweight="bold")
    plt.title("Default vs. Tuned Cross-Validated PR-AUC Across Candidate Models", fontsize=13, fontweight="bold")
    plt.xticks(x, labels, fontsize=10)
    plt.ylim(0, max(df_plot["tuned_pr_auc"].max(), df_plot["default_pr_auc"].max()) * 1.15)
    plt.legend(loc="upper right", frameon=True)
    utils.savefig("09_tuning_effect.png")
    print("Saved 09_tuning_effect.png")


def evaluate_default_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    g_train: pd.Series,
    force_retrain: bool = False
) -> pd.DataFrame:
    """
    Run 5-fold StratifiedGroupKFold cross-validation on all 7 default models and cache default_cv.csv.
    """
    out_csv = config.TAB / "default_cv.csv"
    if out_csv.exists() and not force_retrain and not config.FORCE_RETRAIN:
        return pd.read_csv(out_csv)

    models_dict = get_models(y_train)
    sgkf = StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision"
    }

    records = []
    for key, pipe in models_dict.items():
        t0 = time.time()
        cv_res = cross_validate(
            pipe,
            X_train,
            y_train,
            groups=g_train,
            cv=sgkf,
            scoring=scoring,
            n_jobs=1,  # RF and XGB use internal n_jobs=-1
            error_score="raise"
        )
        elapsed = time.time() - t0

        row = {
            "model": key,
            "fit_time_mean": round(float(cv_res["fit_time"].mean()), 2),
            "fit_time_std": round(float(cv_res["fit_time"].std()), 2),
            "total_time_sec": round(elapsed, 2),
            "pr_auc_mean": round(float(cv_res["test_pr_auc"].mean()), 4),
            "pr_auc_std": round(float(cv_res["test_pr_auc"].std()), 4),
            "roc_auc_mean": round(float(cv_res["test_roc_auc"].mean()), 4),
            "roc_auc_std": round(float(cv_res["test_roc_auc"].std()), 4),
            "recall_mean": round(float(cv_res["test_recall"].mean()), 4),
            "recall_std": round(float(cv_res["test_recall"].std()), 4),
            "precision_mean": round(float(cv_res["test_precision"].mean()), 4),
            "precision_std": round(float(cv_res["test_precision"].std()), 4),
            "f1_mean": round(float(cv_res["test_f1"].mean()), 4),
            "f1_std": round(float(cv_res["test_f1"].std()), 4),
            "accuracy_mean": round(float(cv_res["test_accuracy"].mean()), 4),
            "accuracy_std": round(float(cv_res["test_accuracy"].std()), 4)
        }
        records.append(row)
        print(f"[{key.upper()}] PR-AUC: {row['pr_auc_mean']:.4f} +/- {row['pr_auc_std']:.4f} | ROC-AUC: {row['roc_auc_mean']:.4f} | Recall: {row['recall_mean']:.4f} | Time: {elapsed:.1f}s")

    df_results = pd.DataFrame(records).sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)
    df_results.to_csv(out_csv, index=False)
    return df_results
