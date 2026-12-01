"""Run the Steps 2–15 notebook, with optional cache-bypassing model retraining.

Usage from the project root::

    python Code/Python_Files/run_all.py
    ML_FORCE_RETRAIN=True python Code/Python_Files/run_all.py

The full retraining mode performs grouped CV tuning and OOF threshold selection and
can take over an hour on a typical workstation. No test data is used for selection.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

PY_DIR = Path(__file__).resolve().parent
ROOT = PY_DIR.parents[1]
if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

import config


def _run_verifiers(steps: range | list[int], env: dict[str, str]) -> None:
    verifier = PY_DIR / "verify.py"
    for step in steps:
        subprocess.run([sys.executable, str(verifier), str(step)], cwd=ROOT, env=env, check=True)


def _verify_thresholds_before_test(env: dict[str, str]) -> None:
    """Run Step 10's pre-test invariant while preserving any old Step 11 output."""
    test_results = config.TAB / "test_results.csv"
    backup = config.VER / ".step_10_test_results_backup.csv"
    moved = test_results.exists()
    if moved:
        os.replace(test_results, backup)
    try:
        _run_verifiers([10], env)
    finally:
        if moved and backup.exists():
            os.replace(backup, test_results)


def _force_retrain_models(env: dict[str, str]) -> None:
    """Recompute default/tuned CV, OOF thresholds, and held-out test metrics."""
    import data
    import evaluate
    import models

    print("FORCE_RETRAIN=True: rebuilding split and all seven model pipelines", flush=True)
    raw = data.load_raw()
    data.generate_step_2_tables(raw)
    cleaned, _ = data.clean_structural(raw)
    X_train, X_test, y_train, y_test, g_train, g_test = data.get_split_data(cleaned)
    models.evaluate_default_models(X_train, y_train, g_train, force_retrain=True)
    models.tune_models(X_train, y_train, g_train, force_retrain=True)
    evaluate.optimize_thresholds(X_train, y_train, g_train, force_recompute=True)
    _run_verifiers(list(range(2, 10)), env)
    _verify_thresholds_before_test(env)
    evaluate.evaluate_test_set(
        X_train, y_train, X_test, y_test, g_test, force_recompute=True
    )
    subprocess.run([sys.executable, str(PY_DIR / "run_step_12.py")], cwd=ROOT, check=True)


def main() -> int:
    os.chdir(ROOT)
    out = config.OUT
    # Keep Jupyter/IPython's writable state inside the project workspace.
    env = os.environ.copy()
    for key, folder in {
        "IPYTHONDIR": out / ".ipython",
        "JUPYTER_RUNTIME_DIR": out / ".jupyter_runtime",
        "JUPYTER_CONFIG_DIR": out / ".jupyter_config",
        "MPLCONFIGDIR": out / ".mplconfig",
    }.items():
        Path(folder).mkdir(parents=True, exist_ok=True)
        env[key] = str(folder)
    env["ML_FAST_MODE"] = str(config.FAST_MODE)
    env["ML_FORCE_RETRAIN"] = str(config.FORCE_RETRAIN)

    started = time.perf_counter()
    if config.FORCE_RETRAIN:
        _force_retrain_models(env)
    else:
        # The Step 10 check is an invariant at the point before Step 11 begins.
        _run_verifiers(list(range(2, 10)), env)
        _verify_thresholds_before_test(env)

    notebook = ROOT / "Code" / "ML_Project.ipynb"
    command = [
        "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
        "--ExecutePreprocessor.timeout=-1", str(notebook.relative_to(ROOT)),
    ]
    subprocess.run(command, cwd=ROOT, env=env, check=True)

    # Persist the per-step verification records after successful execution.
    _run_verifiers(list(range(11, 16)), env)

    print(f"Steps 2–15 completed in {(time.perf_counter() - started) / 60:.1f} minutes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
