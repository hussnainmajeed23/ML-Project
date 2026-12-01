# Live Demo Script (7–10 minutes)

## Demo order and timing

| Time | Action | Notebook location |
|---|---|---|
| 0:00–0:45 | Open notebook and introduce the task | Section 1 |
| 0:45–1:30 | Load data and show cohort shape | Section 2 |
| 1:30–2:15 | Show target and cleaning decisions | Section 3 |
| 2:15–3:00 | Explain patient-grouped split | Section 4 |
| 3:00–4:00 | Show preprocessing pipeline | Section 6 |
| 4:00–5:15 | Run a quick prediction on a few test rows | Sections 11 and 16; load saved model/cache |
| 5:15–6:15 | Show PR-AUC and threshold metrics | Sections 10–11 |
| 6:15–7:00 | Show one comparison or interpretation plot | Section 11 or 13 |
| 7:00–8:00 | Summarize limitations and answer questions | Section 15 |

For the quick prediction, use the saved fitted pipeline and a few held-out feature rows; do not refit or tune during the demo.

## Likely viva questions

1. **What is the target?** — Section 3: target definition and structural cleaning
2. **Why predict 30-day readmission?** — Section 1: problem and objectives
3. **What does patient leakage mean here?** — Section 4: grouped train/test split; Section 6: pipeline
4. **Why split by patient rather than encounter?** — Section 4: Train/Test Split
5. **How do you know patient IDs are not predictors?** — Section 6: preprocessing feature list and leakage checks
6. **How was class imbalance handled?** — Sections 7–9: baselines, models and tuning
7. **Why is PR-AUC the primary metric?** — Section 8: evaluation metrics and prevalence
8. **Why report ROC-AUC too?** — Section 8: evaluation metrics
9. **Why focus on recall and F2?** — Section 10: threshold selection
10. **How was the decision threshold selected?** — Section 10: training-only out-of-fold thresholding
11. **What is the precision-recall trade-off?** — Sections 10–11: threshold and test metrics
12. **Which models were compared?** — Sections 7–8: baselines and candidate models
13. **Why include a simple baseline?** — Section 7: Baseline Models
14. **How was hyperparameter tuning performed?** — Section 9: grouped five-fold search
15. **Did the test set influence tuning?** — Sections 9–11: tuning then confirmatory test
16. **What does grouped cross-validation do?** — Sections 8–9: group-aware folds
17. **How were missing values handled?** — Section 6: preprocessing pipeline
18. **Why drop weight?** — Section 6: missingness and feature filtering
19. **What is permutation importance?** — Section 13: interpretation
20. **What does SHAP explain?** — Section 13: interpretation
21. **Are important features causal?** — Section 13 and Section 15: interpretation limits
22. **What are the main limitations?** — Section 15: limitations
23. **Were sensitive attributes assessed?** — Section 12: subgroup analysis; Section 15: limitations
24. **Why is external validation needed?** — Section 15: limitations and future improvements
25. **What would be required before deployment?** — Section 15: future work and clinical validation
