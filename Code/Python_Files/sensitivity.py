"""Training-only cross-validated sensitivity experiments for Step 14."""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.model_selection import StratifiedGroupKFold, cross_validate

import config
import features
import utils


def _score_variant(name: str, estimator: Any, X: pd.DataFrame,
                   y: pd.Series, groups: pd.Series) -> dict[str, Any]:
    """Evaluate one model variant using grouped CV on training rows."""
    cv = StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True,
                              random_state=config.RANDOM_STATE)
    scores = cross_validate(estimator, X, y, groups=groups, cv=cv,
                            scoring="average_precision", n_jobs=1,
                            error_score="raise", return_train_score=False)
    return {
        "variant": name,
        "cv_pr_auc_mean": float(scores["test_score"].mean()),
        "cv_pr_auc_std": float(scores["test_score"].std(ddof=1)),
        "cv_folds": len(scores["test_score"]),
        "n_train_rows": len(X),
        "n_train_patients": groups.nunique(),
    }


def _pipeline_for_features(model: Any, X: pd.DataFrame):
    """Create a fresh raw-feature preprocessing pipeline for an ablation schema."""
    return SkPipeline([("pre", features.build_preprocessor(X)), ("model", clone(model))])


def run_sensitivity(force: bool = False) -> pd.DataFrame:
    """Run class-weight/SMOTE, patient-level, and feature-ablation CV variants."""
    out_path = config.TAB / "sensitivity.csv"

    train = pd.read_csv(config.DAT / "train.csv", low_memory=False)
    y = train[config.TARGET]
    groups = train[config.GROUP_COL]
    X = train.drop(columns=[config.TARGET, config.GROUP_COL])
    best_path = config.MOD / "best_xgb.joblib"
    if not best_path.exists():
        raise FileNotFoundError("Step 9 best_xgb.joblib cache is required")
    best_pipeline = joblib.load(best_path)
    best_model = best_pipeline.named_steps["model"]

    feature_list_path = config.TAB / "feature_list.csv"
    original_feature_list = feature_list_path.read_bytes() if feature_list_path.exists() else None
    records: list[dict[str, Any]] = []
    completed = (pd.read_csv(out_path).to_dict("records")
                 if out_path.exists() and not (force or config.FORCE_RETRAIN) else [])
    completed_names = {row["variant"] for row in completed}

    def run_and_save(name: str, estimator: Any, Xv: pd.DataFrame,
                     yv: pd.Series, gv: pd.Series) -> None:
        if name not in completed_names:
            row = _score_variant(name, estimator, Xv, yv, gv)
            completed.append(row)
            completed_names.add(name)
            pd.DataFrame(completed).to_csv(out_path, index=False)
            print(f"{name}: PR-AUC {row['cv_pr_auc_mean']:.4f} +/- {row['cv_pr_auc_std']:.4f}", flush=True)

    # Main imbalance-aware approach from the tuned model.
    main = _pipeline_for_features(best_model, X)
    run_and_save("all_encounters_class_weight", main, X, y, groups)

    # Resampling occurs after preprocessing inside an imbalanced-learn Pipeline,
    # so each CV training fold is resampled independently and validation is untouched.
    smote_model = clone(best_model).set_params(scale_pos_weight=1.0)
    preprocessor = features.build_preprocessor(X)
    smote = ImbPipeline([
        ("fe", preprocessor.named_steps["fe"]),
        ("prep", preprocessor.named_steps["prep"]),
        ("var", preprocessor.named_steps["var"]),
        ("smote", SMOTE(random_state=config.RANDOM_STATE)),
        ("model", smote_model),
    ])
    assert isinstance(smote, ImbPipeline)
    assert isinstance(smote.named_steps["smote"], SMOTE)
    run_and_save("all_encounters_smote", smote, X, y, groups)

    # Keep the first training encounter for each patient to expose the effect of repeats.
    one = train.drop_duplicates(subset=config.GROUP_COL, keep="first").copy()
    one_y = one[config.TARGET]
    one_groups = one[config.GROUP_COL]
    one_X = one.drop(columns=[config.TARGET, config.GROUP_COL])
    run_and_save("one_encounter_per_patient", _pipeline_for_features(best_model, one_X),
                 one_X, one_y, one_groups)

    # Ablate discharge destination and prior-year utilization fields separately.
    discharge_X = X.drop(columns=["discharge_disposition_id"])
    run_and_save("without_discharge_group", _pipeline_for_features(best_model, discharge_X),
                 discharge_X, y, groups)

    prior_cols = ["number_outpatient", "number_emergency", "number_inpatient"]
    prior_X = X.drop(columns=prior_cols)
    run_and_save("without_prior_visit_features", _pipeline_for_features(best_model, prior_X),
                 prior_X, y, groups)

    results = pd.DataFrame(completed)
    order = ["all_encounters_class_weight", "all_encounters_smote",
             "one_encounter_per_patient", "without_discharge_group",
             "without_prior_visit_features"]
    results["variant"] = pd.Categorical(results["variant"], categories=order, ordered=True)
    results = results.sort_values("variant").reset_index(drop=True)
    results["variant"] = results["variant"].astype(str)
    results.to_csv(out_path, index=False)
    if original_feature_list is not None:
        feature_list_path.write_bytes(original_feature_list)

    main_score = results.loc[results["variant"] == "all_encounters_class_weight", "cv_pr_auc_mean"].iloc[0]
    def score_of(variant: str) -> float:
        return float(results.loc[results["variant"] == variant, "cv_pr_auc_mean"].iloc[0])
    def std_of(variant: str) -> float:
        return float(results.loc[results["variant"] == variant, "cv_pr_auc_std"].iloc[0])
    summary = (
        "## Step 14 sensitivity findings\n\n"
        "All values below are grouped five-fold cross-validation PR-AUC means on the training partition. "
        "SMOTE is applied inside the imbalanced-learn pipeline, separately within each training fold.\n\n"
        f"- Main class-weighted XGBoost: {main_score:.4f} +/- {std_of('all_encounters_class_weight'):.4f}.\n"
        f"- SMOTE variant: {score_of('all_encounters_smote'):.4f} +/- {std_of('all_encounters_smote'):.4f}.\n"
        f"- One encounter per patient: {score_of('one_encounter_per_patient'):.4f} +/- {std_of('one_encounter_per_patient'):.4f}.\n"
        f"- Without discharge group: {score_of('without_discharge_group'):.4f} +/- {std_of('without_discharge_group'):.4f}.\n"
        f"- Without prior-visit features: {score_of('without_prior_visit_features'):.4f} +/- {std_of('without_prior_visit_features'):.4f}.\n\n"
        f"The main class-weighted model has the highest mean among these variants. Removing prior-visit "
        f"features lowers mean PR-AUC by {main_score - score_of('without_prior_visit_features'):.4f}; "
        f"removing discharge group lowers it by {main_score - score_of('without_discharge_group'):.4f}. "
        f"SMOTE and using one encounter per patient also lower the mean by "
        f"{main_score - score_of('all_encounters_smote'):.4f} and "
        f"{main_score - score_of('one_encounter_per_patient'):.4f}, respectively. This supports "
        "the main model ranking and indicates that prior utilization and repeated encounters affect performance, "
        "while the sizes of these effects should be judged against the fold standard deviations. These are "
        "descriptive sensitivity results, not additional test-set evaluations.\n"
    )
    (config.TAB / "sensitivity_interpretation.md").write_text(summary, encoding="utf-8")
    print(results.to_string(index=False))
    return results


if __name__ == "__main__":
    run_sensitivity()
