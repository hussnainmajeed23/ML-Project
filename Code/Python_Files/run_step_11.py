"""
Execute Step 11: Final Test Evaluation and Model Comparison on sequestered test set.
"""

import sys
from pathlib import Path

py_files_dir = str(Path(__file__).resolve().parent)
if py_files_dir not in sys.path:
    sys.path.insert(0, py_files_dir)

import config
import data
import evaluate

def main():
    print("Loading sequestered dataset for the one-time final test evaluation...")
    X_train, X_test, y_train, y_test, g_train, g_test = data.get_split_data()
    print(f"X_test shape: {X_test.shape}, y_test: {y_test.shape}, g_test: {g_test.shape}")

    # Final confirmatory evaluation on held-out test partition
    df_all, df_table_a, df_table_b, test_probas = evaluate.evaluate_test_set(
        X_train, y_train, X_test, y_test, g_test, force_recompute=True
    )

    print("\n=== TABLE A: THRESHOLD-FREE DISCRIMINATION (TEST SET) ===")
    print(df_table_a.to_string(index=False))

    print("\n=== TABLE B: CLINICAL OPERATING POINTS (TEST SET) ===")
    print(df_table_b[["model", "t_default", "recall_default", "precision_default", "t_f2", "recall_f2", "precision_f2", "f2_f2", "pr_auc"]].to_string(index=False))

if __name__ == "__main__":
    main()
