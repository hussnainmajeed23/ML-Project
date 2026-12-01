"""Post-hoc feature interpretation for the final readmission models.

All importance calculations use the held-out test set only after model selection.
The fitted pipelines are loaded from Step 9 caches and are never refitted here.
"""

from __future__ import annotations

import traceback
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

import config
import data
import utils


def _feature_names(preprocessor: Any) -> list[str]:
    """Return post-preprocessing feature names in model column order."""
    prep = preprocessor.named_steps["prep"]
    pieces = []
    for name, transformer, columns in prep.transformers_:
        if name == "num":
            pieces.extend(transformer.named_steps["scale"].get_feature_names_out(columns))
        elif name == "cat":
            pieces.extend(transformer.named_steps["ohe"].get_feature_names_out(columns))
    names = np.asarray(pieces, dtype=object)
    mask = preprocessor.named_steps["var"].get_support()
    return names[mask].astype(str).tolist()


def _rank_overlap(permutation: pd.DataFrame, native: pd.DataFrame,
                  shap_table: pd.DataFrame) -> dict[str, list[str]]:
    """Return top-10 raw/engineered feature name sets for overlap reporting."""
    return {
        "permutation": permutation.head(10)["feature"].astype(str).tolist(),
        "native": native.head(10)["feature"].astype(str).tolist(),
        "shap": shap_table.head(10)["feature"].astype(str).tolist(),
    }


def _save_bar(table: pd.DataFrame, value_col: str, title: str, xlabel: str,
              filename: str, errors: str | None = None, top_n: int = 15) -> None:
    """Save a horizontal importance plot using a descending-ranked table."""
    shown = table.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, max(5, 0.32 * len(shown))))
    xerr = shown[errors] if errors else None
    ax.barh(shown["feature"], shown[value_col], xerr=xerr, color="#2878a5", alpha=0.9,
            capsize=2 if errors else 0)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Feature")
    utils.savefig(filename)


def run_interpretation() -> dict[str, Any]:
    """Generate permutation, native, logistic odds-ratio, and SHAP artifacts."""
    X_train, X_test, y_train, y_test, _, _ = data.get_split_data()
    del X_train, y_train  # test-only, post-hoc analysis from this point onward
    x_sample = X_test.sample(n=min(10_000, len(X_test)), random_state=config.RANDOM_STATE).sort_index().copy()
    y_sample = y_test.loc[x_sample.index].copy()

    xgb_path = config.MOD / "best_xgb.joblib"
    lr_path = config.MOD / "best_lr.joblib"
    if not xgb_path.exists() or not lr_path.exists():
        raise FileNotFoundError("Step 9 best_xgb.joblib and best_lr.joblib caches are required")
    best_pipeline = joblib.load(xgb_path)
    lr_pipeline = joblib.load(lr_path)
    print("Loaded cached XGBoost and logistic pipelines", flush=True)
    if not hasattr(best_pipeline.named_steps["model"], "feature_importances_"):
        raise TypeError("Cached best_xgb model does not expose feature_importances_")

    # Permutation importance is computed on raw columns through the fitted pipeline.
    perm_path = config.TAB / "permutation_importance.csv"
    sample_index_path = config.TAB / "permutation_importance_sample_indices.csv"
    if perm_path.exists() and not config.FORCE_RETRAIN:
        permutation = pd.read_csv(perm_path)
        cached_indices = (pd.read_csv(sample_index_path)["index"].tolist()
                          if sample_index_path.exists() else [])
        if set(permutation["feature"]) != set(x_sample.columns) or cached_indices != x_sample.index.tolist():
            permutation = pd.DataFrame()
    else:
        permutation = pd.DataFrame()
    if permutation.empty:
        perm = permutation_importance(
            best_pipeline, x_sample, y_sample, scoring="average_precision", n_repeats=5,
            random_state=config.RANDOM_STATE, n_jobs=-1
        )
        permutation = pd.DataFrame({
            "feature": x_sample.columns,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
        permutation.to_csv(perm_path, index=False)
        pd.DataFrame({"index": x_sample.index}).to_csv(sample_index_path, index=False)
    print(f"Loaded/computed raw-column permutation results ({len(permutation)} features)", flush=True)
    _save_bar(permutation, "importance_mean", "Top 15 Raw-Feature Permutation Importances",
              "Decrease in average precision", "13_01_permutation_importance.png",
              "importance_std")

    # Model-native XGBoost importance uses transformed names from the fitted preprocessor.
    pre = best_pipeline.named_steps["pre"]
    transformed_names = _feature_names(pre)
    model = best_pipeline.named_steps["model"]
    native = pd.DataFrame({"feature": transformed_names,
                           "importance": model.feature_importances_})
    native = native.sort_values("importance", ascending=False).reset_index(drop=True)
    native.to_csv(config.TAB / "native_importance.csv", index=False)
    print(f"Saved native importance ({len(native)} transformed features)", flush=True)
    _save_bar(native, "importance", "Top 20 XGBoost Native Importances",
              "Gain-based feature importance", "13_02_native_importance.png", top_n=20)

    # Logistic odds ratios are reported with signed coefficients for direction/context.
    lr_pre = lr_pipeline.named_steps["pre"]
    lr_names = _feature_names(lr_pre)
    lr_coef = np.asarray(lr_pipeline.named_steps["model"].coef_).reshape(-1)
    odds = pd.DataFrame({"feature": lr_names, "coefficient": lr_coef,
                         "odds_ratio": np.exp(np.clip(lr_coef, -700, 700))})
    odds["direction"] = np.where(odds["coefficient"] >= 0, "positive", "negative")
    odds = odds.sort_values("coefficient", ascending=False).reset_index(drop=True)
    odds.to_csv(config.TAB / "lr_odds_ratios.csv", index=False)
    print(f"Saved logistic odds ratios ({len(odds)} transformed features)", flush=True)
    odds_pos = odds.head(15).copy()
    odds_neg = odds.tail(15).sort_values("coefficient").copy()
    odds_plot = pd.concat([odds_neg, odds_pos]).sort_values("coefficient")
    fig, ax = plt.subplots(figsize=(9, 9))
    colors = np.where(odds_plot["coefficient"] >= 0, "#c44e52", "#4c72b0")
    ax.barh(odds_plot["feature"], odds_plot["odds_ratio"], color=colors)
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_title("Logistic Regression Odds Ratios: 15 Largest Effects by Direction")
    ax.set_xlabel("Odds ratio per transformed feature unit")
    ax.set_ylabel("One-hot or numeric feature")
    utils.savefig("13_03_lr_odds_ratios.png")

    # SHAP on about 3,000 transformed held-out rows, with a local high-risk case.
    shap_status = "PASS"
    shap_error = ""
    shap_table = pd.DataFrame(columns=["feature", "mean_abs_shap"])
    try:
        print("Starting SHAP explanation", flush=True)
        shap_raw = X_test.sample(n=min(3_000, len(X_test)), random_state=config.RANDOM_STATE).sort_index().copy()
        transformed = pre.transform(shap_raw)
        names = _feature_names(pre)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(transformed)
        if isinstance(shap_values, list):
            shap_values = shap_values[-1]
        shap_values = np.asarray(shap_values)
        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, -1]
        shap_table = pd.DataFrame({"feature": names,
                                   "mean_abs_shap": np.abs(shap_values).mean(axis=0)})
        shap_table = shap_table.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        shap_table.to_csv(config.TAB / "shap_summary.csv", index=False)
        print(f"Saved SHAP values ({len(shap_table)} transformed features)", flush=True)

        shap.summary_plot(shap_values, transformed, feature_names=names,
                          max_display=20, show=False)
        plt.title("SHAP Summary: XGBoost on Held-Out Test Sample")
        utils.savefig("13_04_shap_beeswarm.png")
        shap.summary_plot(shap_values, transformed, feature_names=names,
                          plot_type="bar", max_display=20, show=False)
        plt.title("Mean Absolute SHAP Importance: XGBoost")
        utils.savefig("13_05_shap_bar.png")

        probabilities = best_pipeline.predict_proba(shap_raw)[:, 1]
        local_idx = int(np.argmax(probabilities))
        expected = explainer.expected_value
        base_value = float(np.asarray(expected).reshape(-1)[-1])
        local_exp = shap.Explanation(values=shap_values[local_idx],
                                     base_values=base_value,
                                     data=np.asarray(transformed.iloc[local_idx]),
                                     feature_names=names)
        shap.plots.waterfall(local_exp, max_display=15, show=False)
        plt.title(f"Local SHAP Explanation: Highest-Risk Sampled Test Case (p={probabilities[local_idx]:.3f})")
        utils.savefig("13_06_shap_local.png")
        (config.TAB / "shap_fallback.md").unlink(missing_ok=True)
    except Exception as exc:  # SHAP compatibility varies by installed dependency versions.
        shap_status = "FALLBACK"
        shap_error = f"{type(exc).__name__}: {exc}"
        shap_table.to_csv(config.TAB / "shap_summary.csv", index=False)
        (config.TAB / "shap_fallback.md").write_text(
            "# SHAP fallback\n\nSHAP could not be completed in this environment. "
            "Permutation importance and model-native importance remain available.\n\n"
            f"Observed error: `{shap_error}`\n", encoding="utf-8")
        traceback.print_exc()

    overlap = _rank_overlap(permutation, native, shap_table)
    pset, nset, sset = (set(overlap[k]) for k in ("permutation", "native", "shap"))
    agreements = {
        "permutation_native": sorted(pset & nset),
        "permutation_shap": sorted(pset & sset),
        "native_shap": sorted(nset & sset),
        "all_three": sorted(pset & nset & sset),
    }
    overlap_text = "\n".join(f"- {k}: {v}" for k, v in agreements.items())
    (config.TAB / "importance_agreement.md").write_text(
        "# Top-10 importance agreement\n\n"
        f"- Permutation top 10: {overlap['permutation']}\n"
        f"- XGBoost native top 10: {overlap['native']}\n"
        f"- SHAP top 10: {overlap['shap']}\n\n{overlap_text}\n",
        encoding="utf-8")

    print("Top-10 overlap across permutation, native, and SHAP rankings:")
    print(overlap_text)
    print("Permutation top features:", permutation.head(10)["feature"].tolist())
    print("Native top features:", native.head(10)["feature"].tolist())
    print("SHAP top features:", shap_table.head(10)["feature"].tolist())
    return {"permutation": permutation, "native": native, "odds_ratios": odds,
            "shap": shap_table, "shap_status": shap_status,
            "shap_error": shap_error, "overlap": agreements}


if __name__ == "__main__":
    run_interpretation()
