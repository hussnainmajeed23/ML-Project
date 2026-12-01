# Project Build Verification Progress

- 2026-11-12 16:26 | STEP 00 | PASS | Environment and scaffolding initialized
- 2026-11-12 16:40 | STEP 01 | PASS | Dataset acquired, validated and provenance documented
- 2026-11-12 16:45 | STEP 02 | PASS | Data loading, schema audit, dictionary, and statistics verified
- 2026-11-12 16:48 | STEP 03 | PASS | Cleaned dataset verified: 99340 rows, prevalence: 11.39%
- 2026-11-12 16:52 | STEP 04 | PASS | Group split verified: 69538 train, 29802 test, 0 patient overlap
- 2026-11-12 16:58 | STEP 05 | PASS | EDA completed on df_train with 13 figures and zero test leakage
- 2026-11-12 17:04 | STEP 06 | PASS | Pipeline verified: 125 features, zero leakage, robust to unseen categories
- 2026-11-12 17:08 | STEP 07 | PASS | Baselines verified: Majority acc=0.8861, PR-AUC=0.1139
- 2026-11-14 23:08 | STEP 08 | PASS | 7 models verified: Top PR-AUC (hgb)=0.2107
- 2026-11-15 01:12 | STEP 09 | PASS | Top model: xgb (Tuned PR-AUC=0.2127)
- 2026-11-15 01:15 | STEP 09 | PASS | Top model: xgb (Tuned PR-AUC=0.2127)
- 2026-11-15 15:35 | STEP 10 | PASS | Thresholds optimized: xgb t_f2=0.431 (Recall=0.755)
- 2026-11-15 15:36 | STEP 10 | PASS | Thresholds optimized: xgb t_f2=0.431 (Recall=0.755)
- 2026-11-15 15:44 | STEP 11 | PASS | Test evaluation verified: Top model=rf (PR-AUC=0.2185, ROC-AUC=0.6717)
- 2026-11-15 15:45 | STEP 11 | PASS | Test evaluation verified: Top model=rf (PR-AUC=0.2185, ROC-AUC=0.6717)
- 2026-11-15 15:48 | STEP 12 | PASS | Error & Subgroup Analysis verified: XGB Recall=76.85% (NNE=6.42, 9 subgroups audited)
