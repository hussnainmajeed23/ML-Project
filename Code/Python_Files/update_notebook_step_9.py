"""
Update Section 9 of ML_Project.ipynb with Step 9 hyperparameter tuning details, tables, figures, and interpretation.
"""

import nbformat
from pathlib import Path
import json

NB_PATH = Path("Code/ML_Project.ipynb")

def main():
    nb = nbformat.read(NB_PATH, as_version=4)

    # Locate Section 9
    sec9_idx = None
    for i, c in enumerate(nb.cells):
        if c.cell_type == "markdown" and "# 9. Tuning" in c.source:
            sec9_idx = i
            break

    if sec9_idx is None:
        raise ValueError("Section 9 header not found in notebook.")

    # Find the next section (Section 10)
    sec10_idx = None
    for i, c in enumerate(nb.cells):
        if i > sec9_idx and c.cell_type == "markdown" and "# 10. Thresholds" in c.source:
            sec10_idx = i
            break

    if sec10_idx is None:
        raise ValueError("Section 10 header not found in notebook.")

    intro_md = (
        "# 9. Systematic Hyperparameter Tuning\n\n"
        "### Optimization Strategy and Zero-Leakage Protocol\n"
        "To maximize predictive utility under severe class imbalance (11.39% positive prevalence), we systematically "
        "tune all seven candidate model architectures using `RandomizedSearchCV` guided strictly by **Precision-Recall "
        "Area Under Curve (`average_precision` / PR-AUC)**.\n\n"
        "- **Group Cross-Validation:** Hyperparameter optimization is performed strictly within a 5-fold "
        "`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` splitting protocol grouped on `patient_nbr`. "
        "This completely isolates multiple admissions for the same individual to a single fold during parameter selection, "
        "preventing optimistic bias from inter-encounter patient identity leakage.\n"
        "- **Zero Test Leakage:** Tuning is restricted entirely to the training cohort (`X_train`, `y_train`, `g_train`). "
        "The test set (`X_test`, `y_test`) remains completely quarantined and unobserved.\n"
        "- **Reproducibility & Persistence:** All random states are seeded with `RANDOM_STATE = 42`. The best estimators "
        "are persisted to `Code/outputs/models/best_<key>.joblib` using `joblib`.\n\n"
        "### Hyperparameter Search Distributions and Clinical Rationale\n"
        "The hyperparameter search spaces target the key regularizers and architectural controls for each model family:\n\n"
        "1. **Logistic Regression (`lr`):**\n"
        "   - `C` $\\sim \\text{loguniform}(10^{-3}, 10^{2})$: Controls the inverse L2 regularization strength. "
        "Because our preprocessor generates 125 features including one-hot medication indicators and diagnosis chapters, "
        "heavy L2 penalization (small $C$) shrinks non-informative coefficients toward zero and stabilizes correlated clinical features.\n"
        "2. **Decision Tree (`dt`):**\n"
        "   - `max_depth` $\\in [3, 5, 7, 10, 15]$, `min_samples_leaf` $\\in [10, 20, 50, 100]$, `criterion` $\\in [\\text{'gini'}, \\text{'entropy'}]$: "
        "Default decision trees suffer catastrophic overfitting on imbalanced tabular data by expanding deep leaves with single-instance support. "
        "Constraining depth and demanding large leaf sizes enforces subtree generalization across high-risk patient cohorts.\n"
        "3. **Random Forest (`rf`):**\n"
        "   - `n_estimators` $\\in [200, 400]$, `max_depth` $\\in [8, 12, 16, \\text{None}]$, `min_samples_leaf` $\\in [5, 10, 20]$, `max_features` $\\in [\\text{'sqrt'}, 0.3]$: "
        "Balances tree diversity and ensemble variance. Subsampling features (`max_features=0.3`) prevents dominant utilization variables "
        "(`number_inpatient`) from masking subtle medication change signals across individual trees.\n"
        "4. **HistGradientBoosting (`hgb`):**\n"
        "   - `learning_rate` $\\sim \\text{loguniform}(0.01, 0.2)$, `max_leaf_nodes` $\\in [15, 31, 63]$, `min_samples_leaf` $\\in [20, 50, 100]$, "
        "`l2_regularization` $\\sim \\text{loguniform}(10^{-3}, 10)$, `max_iter` $\\in [200, 400]$: "
        "Regulates shrinkage step size against boosting iteration count, controlling leaf node complexity and L2 smoothing on binned histograms.\n"
        "5. **XGBoost (`xgb`):**\n"
        "   - `n_estimators` $\\in [300, 500, 800]$, `learning_rate` $\\sim \\text{loguniform}(0.01, 0.2)$, `max_depth` $\\in [3, 4, 5, 6, 8]$, "
        "`subsample` $\\in [0.7, 0.85, 1.0]$, `colsample_bytree` $\\in [0.6, 0.8, 1.0]$, `min_child_weight` $\\in [1, 5, 10]$, `reg_lambda` $\\sim \\text{loguniform}(0.1, 10)$: "
        "Optimizes gradient step size, stochastic row and column subsampling (feature bagging), tree depth, minimum leaf hessian sum, and L2 regularization "
        "under positive class weighting (`scale_pos_weight = 7.78`).\n"
        "6. **Linear SVM (`svm`):**\n"
        "   - `estimator__C` $\\sim \\text{loguniform}(10^{-3}, 1.0)$: Calibrated via 3-fold sigmoid scaling. Regularization strength $C$ "
        "controls the soft-margin penalty for misclassified clinical encounters.\n"
        "7. **Multi-Layer Perceptron (`mlp`):**\n"
        "   - `hidden_layer_sizes` $\\in [(64,), (128,), (128, 64)]$, `alpha` $\\sim \\text{loguniform}(10^{-5}, 10^{-2})$, `learning_rate_init` $\\sim \\text{loguniform}(10^{-4}, 10^{-2})$: "
        "Controls non-linear capacity, weight decay penalization, and Adam initial step size under early stopping."
    )

    code_display = (
        "# Load and display hyperparameter tuning results and best parameter configurations\n"
        "tuned_comp_df = pd.read_csv(config.TAB / 'default_vs_tuned_cv.csv')\n"
        "best_params_df = pd.read_csv(config.TAB / 'best_params.csv')\n"
        "\n"
        "print('=== CROSS-VALIDATION PR-AUC: DEFAULT VS. TUNED ===')\n"
        "display(tuned_comp_df)\n"
        "\n"
        "print('\\n=== OPTIMAL HYPERPARAMETER CONFIGURATIONS ===')\n"
        "display(best_params_df[['model', 'best_pr_auc', 'best_params', 'tuning_time_sec']])\n"
        "\n"
        "# Display tuning effect comparison visualization\n"
        "from IPython.display import Image, display as ipy_display\n"
        "ipy_display(Image(filename=str(config.FIG / '09_tuning_effect.png')))"
    )

    interp_md = (
        "**Interpretation** (Hyperparameter Tuning Impact & Cross-Validated Findings):\n\n"
        "The systematic hyperparameter search across all seven candidate models produced measurable performance gains "
        "and revealed critical architectural behaviors on the 11.39% readmission cohort:\n\n"
        "- **XGBoost Emerges as the Top Overall Architecture (`xgb`):** Hyperparameter tuning elevated XGBoost from "
        "a default CV PR-AUC of **0.1847** to **0.2127**—a dramatic **+15.18% relative improvement** (+0.0280 absolute gain). "
        "The default XGBoost configuration suffered from slight aggressive tree growth under class weighting. The tuned configuration "
        "(`colsample_bytree=0.8`, `learning_rate=0.0131`, `max_depth=5`, `min_child_weight=10`, `n_estimators=300`, `reg_lambda=0.1239`) "
        "substantially reduced variance through feature subsampling and conservative learning rates, yielding the highest cross-validated "
        "PR-AUC in the entire benchmark.\n"
        "- **HistGradientBoosting Confirms Robust Baseline Superiority (`hgb`):** HistGradientBoosting achieved a tuned "
        "CV PR-AUC of **0.2121** (vs. default **0.2107**, +0.67% gain) with `learning_rate=0.0331`, `max_leaf_nodes=63`, `min_samples_leaf=50`, "
        "and `l2_regularization=0.1256`. The marginal gain demonstrates that HGB's default histogram-based binning and leaf-wise splitting "
        "were already near-optimal, requiring only minor shrinkage refinement to achieve top-tier discrimination.\n"
        "- **Random Forest Substantially Improves with Leaf Regularization (`rf`):** Random Forest advanced from **0.1945** to **0.2104** "
        "(**+8.18% relative gain**, +0.0159 absolute), moving into third position overall. Crucially, the optimal parameters selected "
        "`min_samples_leaf=20` and `max_features='sqrt'` (with 200 trees). Constraining minimum leaf size prevented individual decision trees "
        "from overfitting to rare noisy combinations of diagnosis codes, stabilizing ensemble probability estimates.\n"
        "- **Decision Tree Achieves Massive Regularization Recovery (`dt`):** Decision Tree exhibited the largest relative gain of any model "
        "(**+63.03%**, rising from default **0.1191** to tuned **0.1942**). The unconstrained default tree had severely overfit (default PR-AUC was near "
        "the 0.1139 baseline floor). Constraining `max_depth=7`, `min_samples_leaf=100`, and selecting `criterion='entropy'` forced the single tree "
        "to partition only on the highest-signal clinical splits (`number_inpatient`, `discharge_disposition_id`, `age_mid`).\n"
        "- **Multi-Layer Perceptron Captures Complex Representations (`mlp`):** MLP improved from **0.2041** to **0.2075** (+1.65% gain) "
        "with `alpha=0.00068`, `hidden_layer_sizes=(64,)`, and `learning_rate_init=0.00073`. Early stopping coupled with L2 weight decay "
        "allowed the neural network to maintain strong discrimination without overfitting the 125-dimensional preprocessed input.\n"
        "- **Linear Models Exhibit Parameter Saturation (`lr` & `svm`):** Logistic Regression (`C=0.00195`, PR-AUC **0.2009** vs. default **0.2005**, +0.20%) "
        "and Linear SVM (`C=0.00149`, PR-AUC **0.1992** vs. default **0.1988**, +0.18%) demonstrated negligible performance shifts. Both models preferred "
        "strong regularization ($C \\approx 10^{-3}$), confirming that linear hyperplanes on this feature space are fully saturated; further non-linear "
        "separation is solely captured by tree-based ensemble methods.\n\n"
        "**Conclusion for Downstream Steps:** All seven tuned pipelines have been verified and cached. XGBoost (`xgb`, PR-AUC = 0.2127) and "
        "HistGradientBoosting (`hgb`, PR-AUC = 0.2121) enter Step 10 (Decision Threshold Selection) as the primary candidate models for clinical deployment."
    )

    new_cells = [
        nbformat.v4.new_markdown_cell(intro_md),
        nbformat.v4.new_code_cell(code_display),
        nbformat.v4.new_markdown_cell(interp_md)
    ]

    nb.cells = nb.cells[:sec9_idx] + new_cells + nb.cells[sec10_idx:]
    nbformat.validator.normalize(nb)
    nbformat.write(nb, NB_PATH)
    print("Notebook Section 9 updated successfully!")

if __name__ == "__main__":
    main()
