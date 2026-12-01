## Step 14 sensitivity findings

All values below are grouped five-fold cross-validation PR-AUC means on the training partition. SMOTE is applied inside the imbalanced-learn pipeline, separately within each training fold.

- Main class-weighted XGBoost: 0.2127 +/- 0.0047.
- SMOTE variant: 0.1946 +/- 0.0046.
- One encounter per patient: 0.1578 +/- 0.0113.
- Without discharge group: 0.2030 +/- 0.0059.
- Without prior-visit features: 0.1701 +/- 0.0045.

The main class-weighted model has the highest mean among these variants. Removing prior-visit features lowers mean PR-AUC by 0.0426; removing discharge group lowers it by 0.0098. SMOTE and using one encounter per patient also lower the mean by 0.0181 and 0.0550, respectively. This supports the main model ranking and indicates that prior utilization and repeated encounters affect performance, while the sizes of these effects should be judged against the fold standard deviations. These are descriptive sensitivity results, not additional test-set evaluations.
