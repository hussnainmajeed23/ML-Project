"""
Execute Step 10: Decision Threshold Optimization on training data out-of-fold predictions.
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
    print("Loading training data for threshold optimization (test set remains quarantined)...")
    X_train, X_test, y_train, y_test, g_train, g_test = data.get_split_data()
    print(f"X_train: {X_train.shape}, y_train: {y_train.shape}, g_train: {g_train.shape}")

    # Optimize thresholds exclusively on training data
    df_thresh, oof_dict = evaluate.optimize_thresholds(X_train, y_train, g_train, force_recompute=True)

    print("\n--- THRESHOLD OPTIMIZATION SUMMARY ---")
    print(df_thresh[["model", "t_default", "recall_default", "t_f1", "recall_f1", "t_f2", "recall_f2", "f2_f2"]].to_string(index=False))

if __name__ == "__main__":
    main()
