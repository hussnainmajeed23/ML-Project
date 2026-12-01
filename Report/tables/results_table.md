# Held-out Test Model Comparison

| Model | PR-AUC | ROC-AUC |
|---|---:|---:|
| Random Forest | 0.2185 | 0.6717 |
| XGBoost | 0.2183 | 0.6702 |
| HistGradientBoosting | 0.2175 | 0.6691 |
| Multi-Layer Perceptron | 0.2083 | 0.6603 |
| Logistic Regression | 0.2046 | 0.6630 |
| Linear SVM | 0.2028 | 0.6625 |
| Decision Tree | 0.1970 | 0.6483 |
| Baseline C (Prior Inpatient LR) | 0.1787 | 0.6065 |
| Baseline A (Most Frequent) | 0.1139 | 0.5000 |
| Baseline B (Stratified Random) | 0.1109 | 0.4916 |

LaTeX version:

\begin{table}[ht]
\centering
\begin{tabular}{lrr}
\hline
Model & PR-AUC & ROC-AUC \\ 
\hline
Random Forest & 0.2185 & 0.6717 \
XGBoost & 0.2183 & 0.6702 \
HistGradientBoosting & 0.2175 & 0.6691 \
Multi-Layer Perceptron & 0.2083 & 0.6603 \
Logistic Regression & 0.2046 & 0.6630 \
Linear SVM & 0.2028 & 0.6625 \
Decision Tree & 0.1970 & 0.6483 \
Baseline C (Prior Inpatient LR) & 0.1787 & 0.6065 \
Baseline A (Most Frequent) & 0.1139 & 0.5000 \
Baseline B (Stratified Random) & 0.1109 & 0.4916 \
\hline
\end{tabular}
\caption{Held-out test set model comparison}
\label{tab:test-model-comparison}
\end{table}
