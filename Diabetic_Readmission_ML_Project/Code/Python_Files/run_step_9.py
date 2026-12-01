"""
Execute Step 9 hyperparameter tuning across all 7 models.
"""

import sys
from pathlib import Path

py_files_dir = str(Path(__file__).resolve().parent)
if py_files_dir not in sys.path:
    sys.path.insert(0, py_files_dir)

import config
import data
import models

def main():
    print("Loading training data for hyperparameter tuning...")
    X_train, X_test, y_train, y_test, g_train, g_test = data.get_split_data()
    print(f"X_train: {X_train.shape}, y_train: {y_train.shape}, g_train: {g_train.shape}")

    df_comp, df_best, df_all = models.tune_models(X_train, y_train, g_train, force_retrain=True)

    print("\n--- Tuning Comparison Summary ---")
    print(df_comp.to_string(index=False))

    print("\n--- Best Parameters ---")
    print(df_best[["model", "best_pr_auc", "best_params"]].to_string(index=False))

if __name__ == "__main__":
    main()
