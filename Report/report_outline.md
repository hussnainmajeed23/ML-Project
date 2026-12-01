# Report Outline

Bullet outline only; write the final report in your own words. Use the word targets from the brief.

## Title — No word target

Points to cover:
- State the prediction task and dataset
- Identify the comparative model-analysis scope

Figures/tables and fact-sheet rows:
- No figure/table
- Fact sheet: Dataset and cohort

## Abstract — 150–250 words

Points to cover:
- Summarize problem, cohort, grouped split, models, primary metric, test results, and limitations
- Use only result-table numbers

Figures/tables and fact-sheet rows:
- No figure/table
- Fact sheet: Dataset, split, test results

## Introduction — 500–700 words

Points to cover:
- Explain readmission prediction context and diabetes burden
- State objective and three project questions
- Summarize contribution: patient-grouped split, training-only pipeline, thresholding, uncertainty, interpretation, subgroups

Figures/tables and fact-sheet rows:
- No figure/table
- Fact sheet: Dataset, split, objectives

## Related Work — 800–1,200 words

Points to cover:
- Compare diabetes readmission work using the same UCI dataset
- Discuss recent 2024–2026 readmission studies and external validation
- Cover imbalance metrics, explainability, and reporting guidance
- Critically compare cohorts and validation designs; avoid score-only claims

Figures/tables and fact-sheet rows:
- Table: verified literature matrix (student to prepare from references)
- Fact sheet: model/result context

## Methodology — 1,000–1,500 words

Points to cover:
- Describe dataset, cohort, target, exclusions, sensitive attributes
- Explain group split, feature engineering, imputation, encoding, winsorization, scaling, and variance filtering
- Describe baseline and seven candidate models, grouped CV tuning, F2 threshold selection
- Explain bootstrap intervals, subgroup analysis, permutation importance, odds ratios, SHAP, and sensitivity experiments

Figures/tables and fact-sheet rows:
- Fig: target distribution, correlation, pipeline/workflow
- Tables: cleaning/split, feature inventory, tuned parameters
- Fact sheet: Dataset, cleaning, preprocessing, models

## Evaluation — 500–800 words

Points to cover:
- Define PR-AUC as primary metric and explain prevalence baseline
- Explain ROC-AUC, precision, recall, F2, specificity, and confusion counts
- Describe group-aware validation and confirmatory test protocol
- Explain bootstrap intervals and threshold trade-off

Figures/tables and fact-sheet rows:
- Table: results_table.md
- Fig: PR curve, ROC curve, confusion matrices
- Fact sheet: split, test results, uncertainty

## Results — 800–1,200 words

Points to cover:
- Report cohort and EDA findings
- Compare baselines, untuned CV, tuned CV, and confirmatory test metrics
- Discuss recall/precision at chosen operating point and confidence intervals
- Describe error/subgroup findings and feature-importance agreement
- Report sensitivity results and uncertainty

Figures/tables and fact-sheet rows:
- Figures: EDA, model comparison, subgroup, interpretation
- Tables: test metrics, error/subgroup, importance, sensitivity
- Fact sheet: cleaning/split, test, feature rankings, sensitivity

## Conclusion and Future Improvements — 400–600 words

Points to cover:
- Answer all three project questions directly
- State practical limitations and avoid causal claims
- Propose external/local validation, richer data, calibration, decision analysis, and prospective evaluation

Figures/tables and fact-sheet rows:
- No new figure required
- Fact sheet: results, limitations, future work

## References — At least 15 verified sources; 20+ recommended

Points to cover:
- Use IEEE style and cite dataset and original study
- Add recent work after independently checking relevance and bibliographic details
- Do not cite unverified items

Figures/tables and fact-sheet rows:
- Use Report/references_verified.csv as the verified starting set
- Fact sheet: source metadata

## Academic integrity reminders

- Write all report prose in your own words.
- Cite every borrowed idea, result, and definition.
- Keep similarity below 10% as required by the course.
