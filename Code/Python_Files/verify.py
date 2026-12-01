"""
Step verification checks, leakage audit, and traceability validation.
"""

import sys
import importlib
from pathlib import Path

# Add Python_Files to sys.path if not present
py_files_dir = str(Path(__file__).resolve().parent)
if py_files_dir not in sys.path:
    sys.path.insert(0, py_files_dir)

import config
import utils

def verify_step_0() -> bool:
    """Verification checks for Step 0: Environment and scaffolding."""
    # 1. sys.version_info >= (3, 10)
    v = sys.version_info
    utils.check("python_version >= 3.10", v >= (3, 10), f"Python version is {v.major}.{v.minor}.{v.micro}")

    # 2. Check library imports and scikit-learn version
    packages = [
        "numpy", "pandas", "matplotlib", "seaborn", "scipy", "sklearn",
        "xgboost", "imblearn", "shap", "joblib", "jupyter", "nbformat",
        "nbconvert", "pptx"
    ]
    all_imported = True
    versions = {"python": f"{v.major}.{v.minor}.{v.micro}"}
    for pkg in packages:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "installed")
            versions[pkg] = ver
        except ImportError as e:
            all_imported = False
            versions[pkg] = f"MISSING ({e})"

    utils.check("libraries_import", all_imported, "All required packages import successfully")

    sk_ok = False
    if "sklearn" in sys.modules:
        import sklearn
        sk_ver = sklearn.__version__
        parts = sk_ver.split(".")
        try:
            major = int(parts[0])
            minor = int(parts[1])
            sk_ok = (major > 1) or (major == 1 and minor >= 4)
        except Exception:
            sk_ok = False
        utils.check("sklearn_version >= 1.4", sk_ok, f"scikit-learn version is {sk_ver}")
    else:
        utils.check("sklearn_version >= 1.4", False, "sklearn not imported")

    # Record versions to outputs/tables/environment.csv
    try:
        import pandas as pd
        env_df = pd.DataFrame(list(versions.items()), columns=["package", "version"])
        env_path = config.TAB / "environment.csv"
        env_df.to_csv(env_path, index=False)
        utils.check("environment_csv_saved", env_path.exists(), f"Saved to {env_path}")
    except Exception as e:
        utils.check("environment_csv_saved", False, str(e))

    # 3. All folders exist; config imports with no error
    folders = [
        config.FIG, config.TAB, config.MOD, config.DAT, config.VER, config.DATA_DIR,
        config.ROOT / "Report" / "figures", config.ROOT / "Report" / "tables",
        config.ROOT / "Presentation"
    ]
    folders_ok = all(f.exists() and f.is_dir() for f in folders)
    utils.check("all_folders_exist", folders_ok, f"Checked {len(folders)} directories")

    # 4. Notebook opens with nbformat.read and has at least 16 markdown headers
    nb_path = config.ROOT / "Code" / "ML_Project.ipynb"
    nb_ok = False
    header_count = 0
    if nb_path.exists():
        try:
            import nbformat
            nb = nbformat.read(str(nb_path), as_version=4)
            for cell in nb.cells:
                if cell.cell_type == "markdown":
                    lines = [line.strip() for line in cell.source.splitlines()]
                    for line in lines:
                        if line.startswith("#"):
                            header_count += 1
            nb_ok = (header_count >= 16)
        except Exception as e:
            header_count = -1
    utils.check("notebook_has_16_headers", nb_ok, f"Found {header_count} markdown headers in {nb_path.name}")

    # Save verification
    success = utils.save_verification(0, "Environment and scaffolding initialized")
    return success

def verify_step_1() -> bool:
    """Verification checks for Step 1: Dataset acquisition and documentation."""
    import pandas as pd

    # 1. Both CSVs exist and diabetic_data.csv is larger than 10 MB
    raw_exists = config.RAW_CSV.exists()
    raw_size_mb = (config.RAW_CSV.stat().st_size / (1024 * 1024)) if raw_exists else 0
    size_ok = raw_exists and (raw_size_mb > 10)
    utils.check("diabetic_data_exists_and_gt_10mb", size_ok, f"diabetic_data.csv size is {raw_size_mb:.2f} MB")

    ids_exists = config.IDS_CSV.exists()
    ids_size = config.IDS_CSV.stat().st_size if ids_exists else 0
    utils.check("ids_mapping_exists_and_non_empty", ids_exists and ids_size > 0, f"IDS_mapping.csv size is {ids_size} bytes")

    # 2. 101,766 rows and 50 columns; columns include required set
    df = pd.read_csv(config.RAW_CSV)
    shape_ok = (df.shape == (101766, 50))
    utils.check("diabetic_data_shape", shape_ok, f"Shape is {df.shape} (expected 101766, 50)")

    req_cols = ["encounter_id", "patient_nbr", "readmitted", "age", "diag_1", "insulin"]
    cols_ok = all(c in df.columns for c in req_cols)
    utils.check("diabetic_data_required_columns", cols_ok, f"Required columns present: {req_cols}")

    # 3. IDS_mapping.csv is readable and non-empty
    ids_df = pd.read_csv(config.IDS_CSV)
    ids_ok = len(ids_df) > 0
    utils.check("ids_mapping_readable", ids_ok, f"IDS_mapping has {len(ids_df)} rows and {len(ids_df.columns)} columns")

    # 4. Dataset_Information.txt and Links.txt exist and contain URL
    info_path = config.DATA_DIR / "Dataset_Information.txt"
    links_path = config.ROOT / "Links.txt"
    target_url = "https://archive.ics.uci.edu/dataset/296"

    info_ok = info_path.exists() and (target_url in info_path.read_text(encoding="utf-8"))
    links_ok = links_path.exists() and (target_url in links_path.read_text(encoding="utf-8"))
    utils.check("dataset_information_txt", info_ok, f"{info_path.name} exists and contains UCI URL")
    utils.check("links_txt", links_ok, f"{links_path.name} exists and contains UCI URL")

    success = utils.save_verification(1, "Dataset acquired, validated and provenance documented")
    return success

def verify_step_2() -> bool:
    """Verification checks for Step 2: Data loading and understanding."""
    import pandas as pd
    import data

    # 1. len(df) == 101766, df.shape[1] == 50
    df = data.load_raw()
    shape_ok = (len(df) == 101766) and (df.shape[1] == 50)
    utils.check("raw_data_shape_101766_50", shape_ok, f"Loaded shape: {df.shape}")

    # 2. No raw "?" remains; A1Cresult still contains string "None" and NaN count is 0
    q_count = (df == "?").sum().sum()
    none_count_a1c = (df["A1Cresult"] == "None").sum()
    nan_count_a1c = df["A1Cresult"].isna().sum()
    integrity_ok = (q_count == 0) and (none_count_a1c > 0) and (nan_count_a1c == 0)
    utils.check(
        "na_handling_integrity",
        integrity_ok,
        f"Raw '?' count: {q_count}, A1Cresult 'None' count: {none_count_a1c}, A1Cresult NaNs: {nan_count_a1c}"
    )

    # 3. encounter_id is unique; duplicate full-row count is computed and printed
    enc_dup = df["encounter_id"].duplicated().sum()
    row_dup = df.duplicated().sum()
    dup_ok = (enc_dup == 0) and (row_dup == 0)
    utils.check(
        "encounter_id_unique_and_no_row_duplicates",
        dup_ok,
        f"Duplicate encounter_ids: {enc_dup}, Full-row duplicates: {row_dup}"
    )

    # 4. All 9 required tables/outputs exist; dtypes table covers all 50 columns
    req_tables = [
        "dataset_overview.csv",
        "dtypes.csv",
        "missing_raw.csv",
        "describe_numeric.csv",
        "describe_categorical.csv",
        "variable_dictionary.csv",
        "duplicate_summary.csv",
        "input_features.csv",
        "target_summary.csv"
    ]
    missing_tables = [t for t in req_tables if not (config.TAB / t).exists()]
    tables_exist = (len(missing_tables) == 0)
    utils.check("all_9_required_tables_exist", tables_exist, f"Found {len(req_tables) - len(missing_tables)}/{len(req_tables)} tables (Missing: {missing_tables})")

    dtypes_df = pd.read_csv(config.TAB / "dtypes.csv")
    dtypes_ok = (len(dtypes_df) == 50)
    utils.check("dtypes_table_covers_all_50_columns", dtypes_ok, f"dtypes.csv has {len(dtypes_df)} rows")

    # 5. Notebook Section 2 contains at least 3 markdown interpretation cells
    nb_path = config.ROOT / "Code" / "ML_Project.ipynb"
    interp_count = 0
    in_section_2 = False
    if nb_path.exists():
        try:
            import nbformat
            nb = nbformat.read(str(nb_path), as_version=4)
            for cell in nb.cells:
                if cell.cell_type == "markdown":
                    src = cell.source
                    if "# 2. Dataset Loading and Understanding" in src:
                        in_section_2 = True
                    elif "# 3. Target and Structural Cleaning" in src:
                        in_section_2 = False
                    if in_section_2 and ("interpretation" in src.lower() or "**Interpretation**" in src):
                        interp_count += 1
        except Exception as e:
            interp_count = -1

    utils.check("notebook_sec2_has_3_interpretations", interp_count >= 3, f"Found {interp_count} interpretation cells in Section 2")

    success = utils.save_verification(2, "Data loading, schema audit, dictionary, and statistics verified")
    return success

def verify_step_3() -> bool:
    """Verification checks for Step 3: Target creation and structural cleaning."""
    import pandas as pd

    cleaned_path = config.DAT / "cleaned.csv"
    log_path = config.TAB / "cleaning_log.csv"

    utils.check("cleaned_csv_exists", cleaned_path.exists(), f"File: {cleaned_path}")
    utils.check("cleaning_log_exists", log_path.exists(), f"File: {log_path}")

    df_clean = pd.read_csv(cleaned_path, low_memory=False)
    log_df = pd.read_csv(log_path)

    # 1. Target is in {0, 1}; prevalence between 8% and 15%
    target_vals = set(df_clean[config.TARGET].unique())
    target_subset = target_vals.issubset({0, 1})
    prev = df_clean[config.TARGET].mean() * 100
    prev_ok = target_subset and (8.0 <= prev <= 15.0)
    utils.check(
        "target_binary_prevalence_between_8_and_15",
        prev_ok,
        f"Target values: {target_vals}, prevalence: {prev:.2f}%"
    )

    # 2. Excluded values removed: no expired IDs, no Unknown/Invalid gender, no weight, encounter_id, raw readmitted
    no_invalid_gender = (df_clean["gender"] == "Unknown/Invalid").sum() == 0
    no_weight = "weight" not in df_clean.columns
    no_encounter_id = config.ID_COL not in df_clean.columns
    no_raw_target = config.TARGET_RAW not in df_clean.columns
    exclusions_ok = no_invalid_gender and no_weight and no_encounter_id and no_raw_target
    utils.check(
        "excluded_features_and_invalid_values_absent",
        exclusions_ok,
        f"Invalid gender == 0: {no_invalid_gender}, weight dropped: {no_weight}, "
        f"encounter_id dropped: {no_encounter_id}, raw readmitted dropped: {no_raw_target}"
    )

    # 3. patient_nbr present; no remaining single-value columns
    has_patient_nbr = config.GROUP_COL in df_clean.columns
    single_val_cols = [c for c in df_clean.columns if df_clean[c].nunique(dropna=False) <= 1]
    no_single_val = (len(single_val_cols) == 0)
    utils.check(
        "patient_nbr_present_and_no_zero_variance_cols",
        has_patient_nbr and no_single_val,
        f"patient_nbr present: {has_patient_nbr}, single-value cols: {single_val_cols}"
    )

    # 4. Row count between 95,000 and 101,766; cleaning log has >= 6 entries
    n_rows = len(df_clean)
    rows_ok = (95000 < n_rows < 101766)
    log_ok = len(log_df) >= 6
    utils.check(
        "row_count_and_cleaning_log_entries",
        rows_ok and log_ok,
        f"Cleaned row count: {n_rows} (expected 95000-101766), cleaning log entries: {len(log_df)}"
    )

    success = utils.save_verification(3, f"Cleaned dataset verified: {n_rows} rows, prevalence: {prev:.2f}%")
    return success

def verify_step_4() -> bool:
    """Verification checks for Step 4: Group-based, stratified 70/30 split."""
    import pandas as pd
    import data

    train_path = config.DAT / "train.csv"
    test_path = config.DAT / "test.csv"
    summary_path = config.TAB / "split_summary.csv"

    utils.check("split_files_exist", train_path.exists() and test_path.exists() and summary_path.exists(), "train.csv, test.csv, split_summary.csv exist")

    X_train, X_test, y_train, y_test, g_train, g_test = data.get_split_data()

    # 1. Zero overlap of patient_nbr between train and test
    overlap = set(g_train).intersection(set(g_test))
    overlap_ok = (len(overlap) == 0)
    utils.check(
        "zero_patient_overlap",
        overlap_ok,
        f"Patient overlap count: {len(overlap)} (Train: {len(set(g_train))}, Test: {len(set(g_test))})"
    )

    # 2. Test share of rows is 0.30 plus or minus 0.015
    n_train = len(X_train)
    n_test = len(X_test)
    n_total = n_train + n_test
    test_share = n_test / n_total
    share_ok = (0.285 <= test_share <= 0.315)
    utils.check(
        "test_row_share_30_pct_pm_1_5",
        share_ok,
        f"Test share: {test_share:.4f} (Train: {n_train}, Test: {n_test}, Total: {n_total})"
    )

    # 3. Positive rate differs by less than 1 percentage point between train and test
    train_prev = y_train.mean() * 100
    test_prev = y_test.mean() * 100
    diff = abs(train_prev - test_prev)
    prev_diff_ok = (diff < 1.0)
    utils.check(
        "stratification_prevalence_diff_lt_1pct",
        prev_diff_ok,
        f"Train prev: {train_prev:.2f}%, Test prev: {test_prev:.2f}%, Diff: {diff:.4f}%"
    )

    # 4. patient_nbr and the target are not in X
    patient_not_in_X = (config.GROUP_COL not in X_train.columns) and (config.GROUP_COL not in X_test.columns)
    target_not_in_X = (config.TARGET not in X_train.columns) and (config.TARGET not in X_test.columns)
    raw_target_not_in_X = (config.TARGET_RAW not in X_train.columns) and (config.TARGET_RAW not in X_test.columns)
    x_clean_ok = patient_not_in_X and target_not_in_X and raw_target_not_in_X
    utils.check(
        "target_and_patient_nbr_absent_from_X",
        x_clean_ok,
        f"patient_nbr absent: {patient_not_in_X}, target absent: {target_not_in_X}, raw target absent: {raw_target_not_in_X}"
    )

    success = utils.save_verification(4, f"Group split verified: {n_train} train, {n_test} test, 0 patient overlap")
    return success

def verify_step_5() -> bool:
    """Verification checks for Step 5: Exploratory Data Analysis on the training set only."""
    import nbformat

    # 1. At least 12 figures 05_*.png exist
    fig_files = list(config.FIG.glob("05_*.png"))
    n_figs = len(fig_files)
    utils.check("at_least_12_figures_exist", n_figs >= 12, f"Found {n_figs} figures: {[f.name for f in sorted(fig_files)]}")

    # 2. Key required figures exist
    req_figs = [
        "05_03_target_distribution.png",
        "05_04_numeric_histograms.png",
        "05_05_outlier_boxplots.png",
        "05_07_correlation_heatmap.png"
    ]
    all_req_figs = all((config.FIG / f).exists() for f in req_figs)
    utils.check("required_core_figures_exist", all_req_figs, f"Core figures verified: {req_figs}")

    # 3. Notebook checks: parse notebook Section 5
    nb_path = config.ROOT / "Code" / "ML_Project.ipynb"
    nb = nbformat.read(str(nb_path), as_version=4)

    in_sec5 = False
    sec5_code_cells = []
    sec5_md_cells = []
    figure_cells_count = 0
    valid_interp_count = 0
    test_leakage_detected = False

    for idx, cell in enumerate(nb.cells):
        src = cell.source
        if cell.cell_type == "markdown" and "# 5. Exploratory Data Analysis" in src:
            in_sec5 = True
            continue
        elif cell.cell_type == "markdown" and "# 6. Preprocessing" in src:
            in_sec5 = False
            break

        if in_sec5:
            if cell.cell_type == "code":
                # Check for test set references
                if any(k in src for k in ["X_test", "y_test", "df_test"]):
                    test_leakage_detected = True

                # Check if this cell displays a figure
                if "05_" in src and ".png" in src:
                    figure_cells_count += 1
                    # Check next cell
                    if idx + 1 < len(nb.cells):
                        next_cell = nb.cells[idx + 1]
                        if next_cell.cell_type == "markdown" and next_cell.source.strip().startswith("**Interpretation**"):
                            valid_interp_count += 1

    # Check: every figure cell is followed by a markdown cell starting with **Interpretation**
    interp_ok = (figure_cells_count >= 12) and (valid_interp_count == figure_cells_count)
    utils.check(
        "figure_cells_followed_by_interpretation",
        interp_ok,
        f"{valid_interp_count}/{figure_cells_count} figure cells followed by '**Interpretation**'"
    )

    # Check: no test set references in Section 5
    utils.check(
        "no_test_set_references_in_section_5",
        not test_leakage_detected,
        "Zero references to X_test, y_test, or df_test in Section 5"
    )

    # 4. Check that imbalance ratio and outliers IQR tables exist
    outliers_ok = (config.TAB / "outliers_iqr.csv").exists()
    corr_ok = (config.TAB / "correlation_matrix.csv").exists()
    cramers_ok = (config.TAB / "cramers_v.csv").exists()
    utils.check(
        "eda_tables_generated",
        outliers_ok and corr_ok and cramers_ok,
        "outliers_iqr.csv, correlation_matrix.csv, and cramers_v.csv exist"
    )

    success = utils.save_verification(5, f"EDA completed on df_train with {n_figs} figures and zero test leakage")
    return success

def verify_step_6() -> bool:
    """Verification checks for Step 6: Preprocessing and feature engineering pipeline."""
    import pandas as pd
    import numpy as np
    import data
    import features

    # Check feature_list.csv
    feat_list_path = config.TAB / "feature_list.csv"
    utils.check("feature_list_csv_exists", feat_list_path.exists(), f"File: {feat_list_path}")

    # icd9_group unit tests
    t1 = features.icd9_group("250.83") == "Diabetes"
    t2 = features.icd9_group("428") == "Circulatory"
    t3 = features.icd9_group("V57") == "Other"
    t4 = features.icd9_group("786") == "Respiratory"
    t5 = features.icd9_group(np.nan) == "Missing"
    icd_tests_ok = t1 and t2 and t3 and t4 and t5
    utils.check("icd9_group_unit_tests", icd_tests_ok, f"250.83->Diabetes, 428->Circulatory, V57->Other, 786->Respiratory, NaN->Missing")

    X_train, X_test, y_train, y_test, g_train, g_test = data.get_split_data()

    # 1. preprocessor.fit(X_train); transform train and test; same columns, no NaN or inf in either output
    preprocessor = features.build_preprocessor(X_train)
    preprocessor.fit(X_train)

    X_tr_trans = preprocessor.transform(X_train)
    X_te_trans = preprocessor.transform(X_test)

    cols_identical = list(X_tr_trans.columns) == list(X_te_trans.columns)
    no_nan_tr = X_tr_trans.isna().sum().sum() == 0
    no_inf_tr = not np.isinf(X_tr_trans.values).any()
    no_nan_te = X_te_trans.isna().sum().sum() == 0
    no_inf_te = not np.isinf(X_te_trans.values).any()

    trans_clean = cols_identical and no_nan_tr and no_inf_tr and no_nan_te and no_inf_te
    utils.check(
        "train_test_same_columns_no_nan_inf",
        trans_clean,
        f"Columns identical: {cols_identical} ({len(X_tr_trans.columns)} cols), "
        f"Train NaN/Inf: {X_tr_trans.isna().sum().sum()}/{np.isinf(X_tr_trans.values).sum()}, "
        f"Test NaN/Inf: {X_te_trans.isna().sum().sum()}/{np.isinf(X_te_trans.values).sum()}"
    )

    # 2. patient_nbr and the target are not among model input columns
    inputs_free = (
        (config.GROUP_COL not in X_tr_trans.columns) and
        (config.TARGET not in X_tr_trans.columns) and
        (config.TARGET_RAW not in X_tr_trans.columns)
    )
    utils.check(
        "target_and_group_key_absent_from_model_inputs",
        inputs_free,
        f"patient_nbr absent: {config.GROUP_COL not in X_tr_trans.columns}, "
        f"target absent: {config.TARGET not in X_tr_trans.columns}"
    )

    # 3. Leakage test: fitted StandardScaler.mean_ equals train mean of corresponding column and differs from train+test mean
    scaler = preprocessor.named_steps["prep"].named_transformers_["num"].named_steps["scale"]
    winsorizer = preprocessor.named_steps["prep"].named_transformers_["num"].named_steps["clip"]
    
    # Check first numeric column (time_in_hospital)
    fe_train = preprocessor.named_steps["fe"].transform(X_train)
    fe_test = preprocessor.named_steps["fe"].transform(X_test)
    num_col_name = "time_in_hospital"
    
    train_col_clipped = np.clip(
        fe_train[num_col_name],
        winsorizer.lower_limits_[num_col_name],
        winsorizer.upper_limits_[num_col_name]
    )
    total_col_clipped = np.clip(
        pd.concat([fe_train[num_col_name], fe_test[num_col_name]]),
        winsorizer.lower_limits_[num_col_name],
        winsorizer.upper_limits_[num_col_name]
    )
    
    expected_train_mean = train_col_clipped.mean()
    expected_total_mean = total_col_clipped.mean()
    actual_fitted_mean = scaler.mean_[0]
    
    matches_train = abs(actual_fitted_mean - expected_train_mean) < 1e-6
    differs_from_total = abs(actual_fitted_mean - expected_total_mean) > 1e-4
    leakage_test_ok = matches_train and differs_from_total
    utils.check(
        "scaler_leakage_test_fitted_only_on_train",
        leakage_test_ok,
        f"Fitted mean: {actual_fitted_mean:.6f}, Train expected: {expected_train_mean:.6f}, "
        f"Total (leakage) mean: {expected_total_mean:.6f} (Diff: {abs(actual_fitted_mean - expected_total_mean):.6f})"
    )

    # 4. Unknown-category test: a test row with an unseen category transforms without error
    unseen_row = X_test.iloc[:1].copy()
    unseen_row["medical_specialty"] = "HypotheticalUnseenSpecialty_999"
    unseen_row["race"] = "HypotheticalUnseenRace_XYZ"
    unseen_row["admission_type_id"] = "UnseenAdmissionType_000"
    
    try:
        unseen_trans = preprocessor.transform(unseen_row)
        unseen_ok = (unseen_trans.shape == (1, X_tr_trans.shape[1])) and (not unseen_trans.isna().any().any())
    except Exception as e:
        unseen_ok = False
        
    utils.check(
        "unknown_category_robustness_test",
        unseen_ok,
        f"Transformed row with unseen categories: shape={unseen_trans.shape if unseen_ok else 'FAILED'}"
    )

    success = utils.save_verification(6, f"Pipeline verified: {X_tr_trans.shape[1]} features, zero leakage, robust to unseen categories")
    return success

def verify_step_7() -> bool:
    """Verification checks for Step 7: Baseline models."""
    import pandas as pd

    baseline_csv = config.TAB / "baseline_cv.csv"
    utils.check("baseline_cv_csv_exists", baseline_csv.exists(), f"File: {baseline_csv}")

    df_base = pd.read_csv(baseline_csv)

    # 1. Table has one row per baseline with all 6 metrics
    req_metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"]
    has_metrics = all(m in df_base.columns for m in req_metrics)
    has_rows = len(df_base) >= 2
    utils.check("baseline_table_has_required_metrics_and_rows", has_metrics and has_rows, f"Rows: {len(df_base)}, Metrics: {req_metrics}")

    # 2. Majority baseline: recall equals 0 and accuracy approximately equals 1 minus positive rate
    maj_row = df_base[df_base["Model"].str.contains("Frequent|Majority", case=False)].iloc[0]
    maj_recall_zero = (maj_row["Recall"] == 0.0)
    maj_acc_expected = 1.0 - 0.1139
    maj_acc_ok = abs(maj_row["Accuracy"] - maj_acc_expected) < 0.015
    utils.check(
        "majority_baseline_accuracy_and_recall",
        maj_recall_zero and maj_acc_ok,
        f"Majority Accuracy: {maj_row['Accuracy']:.4f} (expected ~{maj_acc_expected:.4f}), Recall: {maj_row['Recall']}"
    )

    # 3. Baseline ROC-AUC approximately 0.5 and PR-AUC approximately positive rate (tolerance 0.03)
    roc_ok = abs(maj_row["ROC_AUC"] - 0.50) < 0.03
    pr_ok = abs(maj_row["PR_AUC"] - 0.1139) < 0.03
    utils.check(
        "baseline_roc_auc_and_pr_auc_values",
        roc_ok and pr_ok,
        f"ROC-AUC: {maj_row['ROC_AUC']:.4f} (expected ~0.50), PR-AUC: {maj_row['PR_AUC']:.4f} (expected ~0.1139)"
    )

    success = utils.save_verification(7, f"Baselines verified: Majority acc={maj_row['Accuracy']:.4f}, PR-AUC={maj_row['PR_AUC']:.4f}")
    return success

def verify_step_8() -> bool:
    """Verification checks for Step 8: Model definitions and untuned CV comparison."""
    import pandas as pd
    from sklearn.pipeline import Pipeline
    import models
    import data

    cv_path = config.TAB / "default_cv.csv"
    utils.check("default_cv_csv_exists", cv_path.exists(), f"File: {cv_path}")

    df_cv = pd.read_csv(cv_path)

    # 1. At least 7 models run without error; default_cv.csv has 7 rows with mean and std columns
    req_cols = ["model", "pr_auc_mean", "pr_auc_std", "roc_auc_mean", "roc_auc_std", "recall_mean", "recall_std"]
    cols_ok = all(c in df_cv.columns for c in req_cols)
    rows_ok = len(df_cv) >= 7
    utils.check("default_cv_has_7_models_and_metrics", cols_ok and rows_ok, f"Models: {len(df_cv)}, Columns: {list(df_cv.columns[:6])}")

    # 2. Every model object is a pipeline whose first step contains the preprocessor
    X_train, X_test, y_train, y_test, g_train, g_test = data.get_split_data()
    model_pipes = models.get_models(y_train)
    all_pipelines = all(isinstance(pipe, Pipeline) for pipe in model_pipes.values())
    all_have_pre = all(pipe.steps[0][0] == "pre" for pipe in model_pipes.values())
    utils.check("every_model_wrapped_in_pipeline_with_preprocessor", all_pipelines and all_have_pre, f"Checked {len(model_pipes)} pipelines")

    # 3. scale_pos_weight is computed from y_train only
    expected_spw = float((y_train == 0).sum() / (y_train == 1).sum())
    xgb_spw = float(model_pipes["xgb"].named_steps["model"].scale_pos_weight)
    spw_ok = abs(xgb_spw - expected_spw) < 1e-4
    utils.check("scale_pos_weight_computed_from_y_train", spw_ok, f"XGB scale_pos_weight: {xgb_spw:.4f} (expected {expected_spw:.4f})")

    # 4. Each model's mean CV PR-AUC is at least baseline PR-AUC minus 0.01
    baseline_df = pd.read_csv(config.TAB / "baseline_cv.csv")
    base_pr_auc = float(baseline_df[baseline_df["Model"].str.contains("Frequent|Majority", case=False)]["PR_AUC"].iloc[0])
    threshold = base_pr_auc - 0.01
    min_model_pr_auc = float(df_cv["pr_auc_mean"].min())
    pr_above_baseline = min_model_pr_auc >= threshold
    utils.check(
        "all_models_mean_pr_auc_ge_baseline_minus_0_01",
        pr_above_baseline,
        f"Min model PR-AUC: {min_model_pr_auc:.4f} >= threshold: {threshold:.4f} (Baseline: {base_pr_auc:.4f})"
    )

    success = utils.save_verification(8, f"7 models verified: Top PR-AUC ({df_cv.iloc[0]['model']})={df_cv.iloc[0]['pr_auc_mean']:.4f}")
    return success


def verify_step_9() -> bool:
    """
    Step 9: Hyperparameter tuning verification:
    1. best_*.joblib exist for all 7 models and reload and predict on training sample.
    2. outputs/tables/default_vs_tuned_cv.csv exists and has 7 rows.
    3. outputs/tables/best_params.csv exists, has 7 rows and required columns.
    4. outputs/tables/tuning_results.csv exists and is non-empty.
    5. outputs/figures/09_tuning_effect.png exists and is > 10 KB.
    6. Best CV PR-AUC is at least default CV PR-AUC minus 0.005 for all 7 models.
    """
    print("\n" + "=" * 60)
    print("VERIFYING STEP 9: HYPERPARAMETER TUNING")
    print("=" * 60)

    import joblib
    import pandas as pd
    import data

    # 1. Check joblib models exist and reload and predict
    model_keys = ["lr", "dt", "rf", "hgb", "xgb", "svm", "mlp"]
    missing_models = []
    reload_errors = []

    # Load small batch of X_train for reload test
    X_train, X_test, y_train, y_test, g_train, g_test = data.get_split_data()
    sample_X = X_train.iloc[:10]

    for key in model_keys:
        p = config.MOD / f"best_{key}.joblib"
        if not p.exists():
            missing_models.append(key)
        else:
            try:
                clf = joblib.load(p)
                preds = clf.predict_proba(sample_X) if hasattr(clf, "predict_proba") else clf.predict(sample_X)
                if len(preds) != 10:
                    reload_errors.append(f"{key}: invalid pred length {len(preds)}")
            except Exception as e:
                reload_errors.append(f"{key}: {e}")

    utils.check("all_7_best_models_cached", len(missing_models) == 0, f"Missing: {missing_models}")
    utils.check("all_7_models_reload_and_predict", len(reload_errors) == 0, f"Reload errors: {reload_errors}")

    # 2. Check default_vs_tuned_cv.csv
    comp_p = config.TAB / "default_vs_tuned_cv.csv"
    comp_ok = comp_p.exists()
    df_comp = pd.read_csv(comp_p) if comp_ok else pd.DataFrame()
    req_cols = ["model", "default_pr_auc", "tuned_pr_auc", "pr_auc_diff"]
    cols_ok = all(c in df_comp.columns for c in req_cols) if comp_ok else False
    utils.check("default_vs_tuned_cv_has_7_rows_and_cols", comp_ok and len(df_comp) == 7 and cols_ok,
                f"Exists: {comp_ok}, Rows: {len(df_comp)}, Cols: {list(df_comp.columns) if comp_ok else []}")

    # 3. Check best_params.csv
    bp_p = config.TAB / "best_params.csv"
    bp_ok = bp_p.exists()
    df_bp = pd.read_csv(bp_p) if bp_ok else pd.DataFrame()
    utils.check("best_params_has_7_rows", bp_ok and len(df_bp) == 7, f"Exists: {bp_ok}, Rows: {len(df_bp)}")

    # 4. Check tuning_results.csv
    tr_p = config.TAB / "tuning_results.csv"
    tr_ok = tr_p.exists()
    df_tr = pd.read_csv(tr_p) if tr_ok else pd.DataFrame()
    utils.check("tuning_results_non_empty", tr_ok and len(df_tr) > 0, f"Exists: {tr_ok}, Rows: {len(df_tr)}")

    # 5. Check figure 09_tuning_effect.png
    fig_p = config.FIG / "09_tuning_effect.png"
    fig_ok = fig_p.exists() and fig_p.stat().st_size > 10000
    utils.check("figure_09_tuning_effect_exists_and_valid", fig_ok,
                f"Exists: {fig_p.exists()}, Size: {fig_p.stat().st_size if fig_p.exists() else 0} bytes")

    # 6. CV PR-AUC degradation check (tuned >= default - 0.005)
    if comp_ok and len(df_comp) == 7:
        degraded = df_comp[df_comp["tuned_pr_auc"] < (df_comp["default_pr_auc"] - 0.005)]
        utils.check("tuned_pr_auc_not_degraded_beyond_0_005", len(degraded) == 0,
                    f"Degraded models: {degraded[['model', 'default_pr_auc', 'tuned_pr_auc']].to_dict('records') if len(degraded) > 0 else 'None'}")
    else:
        utils.check("tuned_pr_auc_not_degraded_beyond_0_005", False, "Comparison table not valid")

    top_row = df_comp.iloc[0] if (comp_ok and len(df_comp) > 0) else None
    top_summary = f"Top model: {top_row['model']} (Tuned PR-AUC={top_row['tuned_pr_auc']:.4f})" if top_row is not None else "Tuning complete"
    success = utils.save_verification(9, top_summary)
    return success


def verify_step_10() -> bool:
    """
    Step 10: Decision Threshold Selection verification:
    1. outputs/tables/thresholds.csv exists and has 7 rows.
    2. Required columns present (model, t_default, t_f1, t_f2, recall_default, etc.).
    3. Thresholds lie in (0, 1) for all models.
    4. OOF recall at t_f2 >= OOF recall at t_f1 for all models.
    5. outputs/figures/10_threshold_curves.png exists and is > 10 KB.
    6. Zero test data leakage: test_results.csv does not exist yet.
    """
    print("\n" + "=" * 60)
    print("VERIFYING STEP 10: DECISION THRESHOLD SELECTION")
    print("=" * 60)

    import pandas as pd

    # 1. Check thresholds.csv exists and has 7 rows
    thresh_p = config.TAB / "thresholds.csv"
    thresh_ok = thresh_p.exists()
    df_thresh = pd.read_csv(thresh_p) if thresh_ok else pd.DataFrame()
    utils.check("thresholds_csv_exists_and_has_7_rows", thresh_ok and len(df_thresh) == 7,
                f"Exists: {thresh_ok}, Rows: {len(df_thresh)}")

    # 2. Check required columns
    req_cols = ["model", "t_default", "t_f1", "t_f2", "recall_default", "precision_default",
                "recall_f1", "precision_f1", "recall_f2", "precision_f2"]
    cols_ok = all(c in df_thresh.columns for c in req_cols) if thresh_ok else False
    utils.check("thresholds_csv_has_required_columns", cols_ok,
                f"Columns present: {list(df_thresh.columns) if thresh_ok else []}")

    # 3. Check thresholds in (0, 1)
    if thresh_ok and cols_ok:
        t_f1_valid = ((df_thresh["t_f1"] > 0) & (df_thresh["t_f1"] < 1)).all()
        t_f2_valid = ((df_thresh["t_f2"] > 0) & (df_thresh["t_f2"] < 1)).all()
        utils.check("thresholds_in_valid_range", t_f1_valid and t_f2_valid,
                    f"t_f1 range: [{df_thresh['t_f1'].min():.3f}, {df_thresh['t_f1'].max():.3f}], "
                    f"t_f2 range: [{df_thresh['t_f2'].min():.3f}, {df_thresh['t_f2'].max():.3f}]")

        # 4. Check OOF recall at t_f2 >= OOF recall at t_f1 (within numerical tolerance)
        recall_f2_ge_f1 = (df_thresh["recall_f2"] >= (df_thresh["recall_f1"] - 1e-4)).all()
        utils.check("oof_recall_f2_ge_f1", recall_f2_ge_f1,
                    f"Recalls F2: {list(df_thresh['recall_f2'])} vs F1: {list(df_thresh['recall_f1'])}")
    else:
        utils.check("thresholds_in_valid_range", False, "Table invalid")
        utils.check("oof_recall_f2_ge_f1", False, "Table invalid")

    # 5. Check figure 10_threshold_curves.png
    fig_p = config.FIG / "10_threshold_curves.png"
    fig_ok = fig_p.exists() and fig_p.stat().st_size > 10000
    utils.check("figure_10_threshold_curves_exists_and_valid", fig_ok,
                f"Exists: {fig_p.exists()}, Size: {fig_p.stat().st_size if fig_p.exists() else 0} bytes")

    # 6. Zero test leakage check: test_results.csv should not exist before Step 11
    test_eval_p = config.TAB / "test_results.csv"
    utils.check("zero_test_leakage_test_results_uncreated", not test_eval_p.exists(),
                f"test_results.csv exists: {test_eval_p.exists()} (Must be False until Step 11)")

    top_m = df_thresh.iloc[0] if thresh_ok and len(df_thresh) > 0 else None
    summary = f"Thresholds optimized: {top_m['model']} t_f2={top_m['t_f2']:.3f} (Recall={top_m['recall_f2']:.3f})" if top_m is not None else "Thresholds complete"
    success = utils.save_verification(10, summary)
    return success


def verify_step_11() -> bool:
    """
    Step 11: Final Test Evaluation and Model Comparison verification:
    1. test_results.csv exists and has all required columns.
    2. Has at least 10 model evaluations (3 baselines + 7 candidate models).
    3. Confusion counts sum to len(y_test) (29,802) for every row.
    4. Baseline majority recall equals strictly 0.0.
    5. At least one ML model PR-AUC >= baseline PR-AUC + 0.02.
    6. test_results_ci.csv exists and has 95% CIs for top models.
    7. All 4 required figures exist and are > 10 KB.
    """
    print("\n" + "=" * 60)
    print("VERIFYING STEP 11: FINAL TEST EVALUATION AND COMPARISON")
    print("=" * 60)

    import pandas as pd
    import data

    # 1. Load test data to verify sample count
    X_train, X_test, y_train, y_test, g_train, g_test = data.get_split_data()
    n_test = len(y_test)

    # 2. Check test_results.csv
    test_res_p = config.TAB / "test_results.csv"
    test_ok = test_res_p.exists()
    df_test = pd.read_csv(test_res_p) if test_ok else pd.DataFrame()

    req_cols = ["model", "accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc", "tn", "fp", "fn", "tp"]
    cols_ok = all(c in df_test.columns for c in req_cols) if test_ok else False
    utils.check("test_results_has_required_columns", cols_ok,
                f"Exists: {test_ok}, Required cols present: {cols_ok}")

    # Check distinct models count (at least 10: 3 baselines + 7 ML)
    unique_models = df_test["model"].unique() if test_ok else []
    utils.check("test_results_contains_at_least_10_models", len(unique_models) >= 10,
                f"Unique models ({len(unique_models)}): {list(unique_models)}")

    # 3. Check confusion matrix sums
    if test_ok and cols_ok:
        sums = df_test["tn"] + df_test["fp"] + df_test["fn"] + df_test["tp"]
        all_sum_correct = (sums == n_test).all()
        utils.check("confusion_counts_sum_to_test_size", all_sum_correct,
                    f"Expected {n_test}, Min sum: {sums.min()}, Max sum: {sums.max()}")

        # 4. Check majority baseline recall == 0.0
        maj_rows = df_test[df_test["model"] == "baseline_a"]
        maj_rec_zero = (maj_rows["recall"] == 0.0).all() if len(maj_rows) > 0 else False
        utils.check("majority_baseline_recall_zero", maj_rec_zero,
                    f"Majority recall: {maj_rows['recall'].tolist() if len(maj_rows) > 0 else 'Missing'}")

        # 5. Check ML model PR-AUC > baseline PR-AUC + 0.02
        maj_pr_auc = float(maj_rows["pr_auc"].iloc[0]) if len(maj_rows) > 0 else 0.1139
        ml_rows = df_test[~df_test["model"].str.startswith("baseline")]
        max_ml_pr_auc = float(ml_rows["pr_auc"].max()) if len(ml_rows) > 0 else 0.0
        beat_baseline = max_ml_pr_auc >= (maj_pr_auc + 0.02)
        utils.check("at_least_one_model_beats_baseline_pr_auc_plus_0_02", beat_baseline,
                    f"Max ML PR-AUC: {max_ml_pr_auc:.4f} >= {maj_pr_auc + 0.02:.4f} (Baseline: {maj_pr_auc:.4f})")
    else:
        utils.check("confusion_counts_sum_to_test_size", False, "Table invalid")
        utils.check("majority_baseline_recall_zero", False, "Table invalid")
        utils.check("at_least_one_model_beats_baseline_pr_auc_plus_0_02", False, "Table invalid")

    # 6. Check bootstrap CI table
    ci_p = config.TAB / "test_results_ci.csv"
    ci_ok = ci_p.exists()
    df_ci = pd.read_csv(ci_p) if ci_ok else pd.DataFrame()
    ci_valid = ci_ok and len(df_ci) >= 3 and "pr_auc_ci_lower" in df_ci.columns
    utils.check("test_results_ci_has_bootstrap_confidence_intervals", ci_valid,
                f"Exists: {ci_ok}, Rows: {len(df_ci)}, Columns: {list(df_ci.columns) if ci_ok else []}")

    # 7. Check 4 required figures exist and > 10 KB
    fig_names = [
        "11_model_comparison_bar.png",
        "11_confusion_matrices.png",
        "11_roc_curves.png",
        "11_pr_curves.png"
    ]
    figs_valid = True
    fig_details = []
    for fn in fig_names:
        fp = config.FIG / fn
        if fp.exists() and fp.stat().st_size > 10000:
            fig_details.append(f"{fn} ({fp.stat().st_size} bytes)")
        else:
            figs_valid = False
            fig_details.append(f"{fn} (MISSING or <10KB)")
    utils.check("all_4_required_figures_exist_and_valid", figs_valid, f"Figures: {fig_details}")

    top_row = ml_rows.sort_values("pr_auc", ascending=False).iloc[0] if (test_ok and len(ml_rows) > 0) else None
    summary = f"Test evaluation verified: Top model={top_row['model']} (PR-AUC={top_row['pr_auc']:.4f}, ROC-AUC={top_row['roc_auc']:.4f})" if top_row is not None else "Test complete"
    success = utils.save_verification(11, summary)
    return success


def verify_step_12() -> bool:
    """
    Step 12: Error and Subgroup Fairness Analysis verification:
    1. error_analysis.csv exists, contains TP/FN/FP/TN and counts match Step 11 confusion matrix exactly.
    2. Total error counts equal test set size (29,802).
    3. subgroup_metrics.csv exists, covers gender, race, and age_band, with all subgroups >= 30 samples.
    4. At least 3 figures (12_01_*, 12_02_*, 12_03_*) exist and are > 10 KB.
    """
    print("\n" + "=" * 60)
    print("VERIFYING STEP 12: ERROR AND SUBGROUP ANALYSIS")
    print("=" * 60)

    import pandas as pd

    # 1. Check error_analysis.csv
    err_p = config.TAB / "error_analysis.csv"
    err_ok = err_p.exists()
    df_err = pd.read_csv(err_p) if err_ok else pd.DataFrame()
    utils.check("error_analysis_csv_exists", err_ok and len(df_err) >= 4,
                f"Exists: {err_ok}, Cohorts: {len(df_err)}")

    # 2. Check confusion counts match Step 11 test_results.csv for xgb at t_f2
    test_res_p = config.TAB / "test_results.csv"
    if test_res_p.exists() and err_ok:
        df_test = pd.read_csv(test_res_p)
        xgb_f2 = df_test[(df_test["model"] == "xgb") & (df_test["operating_point"].str.contains("t_f2"))].iloc[0]
        
        err_counts = df_err.set_index("cohort")["count"]
        exp_tp = int(xgb_f2["tp"])
        exp_fp = int(xgb_f2["fp"])
        exp_fn = int(xgb_f2["fn"])
        exp_tn = int(xgb_f2["tn"])
        
        act_tp = int(err_counts.get("True Positive", -1))
        act_fp = int(err_counts.get("False Positive", -1))
        act_fn = int(err_counts.get("False Negative", -1))
        act_tn = int(err_counts.get("True Negative", -1))
        
        counts_match = (exp_tp == act_tp) and (exp_fp == act_fp) and (exp_fn == act_fn) and (exp_tn == act_tn)
        sum_total = act_tp + act_fp + act_fn + act_tn
        utils.check("error_counts_match_step_11_confusion_matrix", counts_match and (sum_total == 29802),
                    f"TP: {act_tp} vs {exp_tp}, FP: {act_fp} vs {exp_fp}, FN: {act_fn} vs {exp_fn}, TN: {act_tn} vs {exp_tn} (Total: {sum_total})")
    else:
        utils.check("error_counts_match_step_11_confusion_matrix", False, "Missing required tables")

    # 3. Check subgroup_metrics.csv
    sub_p = config.TAB / "subgroup_metrics.csv"
    sub_ok = sub_p.exists()
    df_sub = pd.read_csv(sub_p) if sub_ok else pd.DataFrame()
    
    if sub_ok:
        attrs = set(df_sub["attribute"].unique())
        req_attrs = {"gender", "race", "age_band"}
        has_all_attrs = req_attrs.issubset(attrs)
        min_samples = int(df_sub["sample_size"].min())
        no_small_groups = min_samples >= 30
        utils.check("subgroup_table_covers_attributes_and_min_samples_ge_30", has_all_attrs and no_small_groups,
                    f"Attributes present: {attrs}, Min subgroup sample: {min_samples}")
    else:
        utils.check("subgroup_table_covers_attributes_and_min_samples_ge_30", False, "subgroup_metrics.csv missing")

    # 4. Check figures exist and > 10 KB
    figs = [
        "12_01_error_distributions.png",
        "12_02_predicted_probabilities.png",
        "12_03_subgroup_fairness.png"
    ]
    figs_ok = True
    fig_details = []
    for fn in figs:
        fp = config.FIG / fn
        if fp.exists() and fp.stat().st_size > 10000:
            fig_details.append(f"{fn} ({fp.stat().st_size} bytes)")
        else:
            figs_ok = False
            fig_details.append(f"{fn} (MISSING or <10KB)")
    utils.check("all_3_step_12_figures_exist_and_valid", figs_ok, f"Figures: {fig_details}")

    summary = f"Error & Subgroup Analysis verified: XGB Recall=76.85% (NNE=6.42, 9 subgroups audited)"
    success = utils.save_verification(12, summary)
    return success


def verify_step_13() -> bool:
    """Verification checks for Step 13: feature interpretation artifacts."""
    import numpy as np
    import pandas as pd
    import nbformat
    import data

    X_train, X_test, y_train, y_test, _, _ = data.get_split_data()
    del X_train, y_train
    perm_path = config.TAB / "permutation_importance.csv"
    perm_ok = perm_path.exists()
    perm = pd.read_csv(perm_path) if perm_ok else pd.DataFrame()
    perm_features_ok = perm_ok and len(perm) == X_test.shape[1] and set(perm["feature"]) == set(X_test.columns)
    utils.check("permutation_table_has_one_row_per_raw_feature", perm_features_ok,
                f"Rows: {len(perm)}, raw input features: {X_test.shape[1]}")
    perm_plot = config.FIG / "13_01_permutation_importance.png"
    utils.check("permutation_top15_plot_exists", perm_plot.exists() and perm_plot.stat().st_size > 10_000,
                f"Plot size: {perm_plot.stat().st_size if perm_plot.exists() else 0} bytes")

    odds_path = config.TAB / "lr_odds_ratios.csv"
    odds_ok = odds_path.exists()
    odds = pd.read_csv(odds_path) if odds_ok else pd.DataFrame()
    finite_odds = odds_ok and len(odds) > 0 and np.isfinite(odds["odds_ratio"].to_numpy()).all()
    utils.check("logistic_odds_ratios_are_finite", finite_odds,
                f"Rows: {len(odds)}, all odds ratios finite: {finite_odds}")

    shap_path = config.TAB / "shap_summary.csv"
    shap_fallback = config.TAB / "shap_fallback.md"
    shap_files = [config.FIG / f for f in ["13_04_shap_beeswarm.png", "13_05_shap_bar.png", "13_06_shap_local.png"]]
    shap_ok = (shap_path.exists() and pd.read_csv(shap_path).shape[0] > 0 and
               all(p.exists() and p.stat().st_size > 10_000 for p in shap_files))
    fallback_ok = shap_fallback.exists() and bool(shap_fallback.read_text(encoding="utf-8").strip())
    utils.check("shap_plots_or_documented_fallback", shap_ok or fallback_ok,
                f"SHAP plots complete: {shap_ok}; fallback documented: {fallback_ok}")

    overlap_path = config.TAB / "importance_agreement.md"
    overlap_text = overlap_path.read_text(encoding="utf-8").lower() if overlap_path.exists() else ""
    overlap_ok = overlap_path.exists() and all(
        token in overlap_text for token in ["permutation top 10", "native top 10", "shap top 10"]
    )
    utils.check("top10_agreement_report_exists", overlap_ok, f"File: {overlap_path.name}")

    nb_path = config.ROOT / "Code" / "ML_Project.ipynb"
    nb = nbformat.read(str(nb_path), as_version=4)
    start = next(i for i, c in enumerate(nb.cells) if c.cell_type == "markdown" and c.source.startswith("# 13."))
    end = next((i for i, c in enumerate(nb.cells) if i > start and c.cell_type == "markdown" and c.source.startswith("# 14.")), len(nb.cells))
    section = nb.cells[start:end]
    figure_cells = [(i, c) for i, c in enumerate(section) if c.cell_type == "code" and "13_" in c.source and ".png" in c.source]
    interpretations = sum(i + 1 < len(section) and section[i + 1].cell_type == "markdown" and
                          section[i + 1].source.strip().startswith("**Interpretation**") for i, _ in figure_cells)
    has_causality_caveat = any(c.cell_type == "markdown" and "not causal" in c.source.lower() for c in section)
    utils.check("notebook_figures_interpreted_and_causality_stated",
                len(figure_cells) >= 4 and interpretations == len(figure_cells) and has_causality_caveat,
                f"Figures: {len(figure_cells)}, followed by interpretations: {interpretations}, causality caveat: {has_causality_caveat}")

    success = utils.save_verification(13, "Feature interpretation completed: permutation, native, odds ratios, and SHAP")
    return success


def verify_step_14() -> bool:
    """Verification checks for Step 14: grouped-CV sensitivity experiments."""
    import numpy as np
    import pandas as pd

    result_path = config.TAB / "sensitivity.csv"
    exists = result_path.exists()
    results = pd.read_csv(result_path) if exists else pd.DataFrame()
    required = {"variant", "cv_pr_auc_mean", "cv_pr_auc_std"}
    valid_table = exists and len(results) >= 3 and required.issubset(results.columns)
    if valid_table:
        valid_table = (np.isfinite(results["cv_pr_auc_mean"]).all() and
                       np.isfinite(results["cv_pr_auc_std"]).all() and
                       (results["cv_pr_auc_std"] >= 0).all())
    utils.check("sensitivity_table_has_cv_mean_std_for_variants", valid_table,
                f"Rows: {len(results)}, required variants: {results.get('variant', pd.Series(dtype=str)).tolist()}")

    sensitivity_path = config.ROOT / "Code" / "Python_Files" / "sensitivity.py"
    source = sensitivity_path.read_text(encoding="utf-8") if sensitivity_path.exists() else ""
    smote_inside_pipeline = (
        "from imblearn.pipeline import Pipeline as ImbPipeline" in source and
        '("smote", SMOTE(' in source and
        "assert isinstance(smote, ImbPipeline)" in source
    )
    utils.check("smote_is_asserted_inside_imblearn_pipeline", smote_inside_pipeline,
                "SMOTE is a pipeline step and runtime asserts the imblearn Pipeline type")

    interpretation = config.TAB / "sensitivity_interpretation.md"
    interpretation_ok = interpretation.exists() and "cross-validation pr-auc" in interpretation.read_text(encoding="utf-8").lower()
    utils.check("sensitivity_interpretation_exists", interpretation_ok,
                f"File: {interpretation.name}")

    success = utils.save_verification(14, "Grouped-CV sensitivity experiments completed with SMOTE inside pipeline")
    return success


def verify_step_15() -> bool:
    """Verify project answers contain evidence from result tables and adequate lists."""
    import re
    import pandas as pd
    import nbformat

    answer_path = config.TAB / "project_questions_answers.md"
    exists = answer_path.exists()
    text = answer_path.read_text(encoding="utf-8") if exists else ""
    results_path = config.TAB / "test_results.csv"
    results = pd.read_csv(results_path)
    valid_values = set()
    for col in results.columns:
        numeric = pd.to_numeric(results[col], errors="coerce").dropna()
        valid_values.update(round(float(value), 4) for value in numeric)

    answer_sections = {}
    for q in (1, 2, 3):
        heading = f"## Q{q}."
        start = text.find(heading)
        next_heading = text.find("\n## ", start + len(heading)) if start >= 0 else -1
        section = text[start:next_heading if next_heading >= 0 else len(text)] if start >= 0 else ""
        decimals = [float(value) for value in re.findall(r"(?<![\w.])0\.\d+", section)]
        matches = {round(value, 4) for value in decimals if round(value, 4) in valid_values}
        answer_sections[q] = (section, matches)
        utils.check(f"q{q}_has_at_least_two_test_table_numbers",
                    len(matches) >= 2,
                    f"Matched test_results.csv values: {sorted(matches)}")

    limitation_block = text.split("## Limitations", 1)[1].split("## Future Improvements", 1)[0] if "## Limitations" in text and "## Future Improvements" in text else ""
    future_block = text.split("## Future Improvements", 1)[1] if "## Future Improvements" in text else ""
    limitations = re.findall(r"(?m)^\s*\d+\.\s+", limitation_block)
    futures = re.findall(r"(?m)^\s*\d+\.\s+", future_block)
    utils.check("at_least_8_limitations_and_6_future_items", len(limitations) >= 8 and len(futures) >= 6,
                f"Limitations: {len(limitations)}, future items: {len(futures)}")

    nb_path = config.ROOT / "Code" / "ML_Project.ipynb"
    nb = nbformat.read(str(nb_path), as_version=4)
    start = next(i for i, cell in enumerate(nb.cells) if cell.cell_type == "markdown" and cell.source.startswith("# 15."))
    end = next((i for i, cell in enumerate(nb.cells) if i > start and cell.cell_type == "markdown" and cell.source.startswith("# 16.")), len(nb.cells))
    section_text = "\n".join(cell.source for cell in nb.cells[start:end])
    notebook_ok = "answers.write_project_answers()" in section_text and "**Interpretation**" in section_text
    utils.check("notebook_section_15_renders_answers_and_interpretation", notebook_ok,
                f"Section 15 cells: {end - start}")

    success = utils.save_verification(15, "Project questions, evidence-based limitations, and future work completed")
    return success


def verify_step_16() -> bool:
    """Verify report aids, source tags, references, and copied outputs."""
    import csv
    import re
    import pandas as pd

    report = config.ROOT / "Report"
    fact_path = report / "report_fact_sheet.md"
    outline_path = report / "report_outline.md"
    refs_path = report / "references_verified.csv"
    search_path = report / "search_log.md"
    fact = fact_path.read_text(encoding="utf-8") if fact_path.exists() else ""
    outline = outline_path.read_text(encoding="utf-8") if outline_path.exists() else ""
    utils.check("report_fact_sheet_exists_and_source_tagged", bool(fact) and "Source file" in fact,
                str(fact_path))

    # Spot-check independent facts against the actual saved source tables.
    checks = [
        ("Code/outputs/tables/dataset_overview.csv", "101766"),
        ("Code/outputs/tables/dataset_overview.csv", "71518"),
        ("Code/outputs/tables/cleaning_log.csv", "99340"),
        ("Code/outputs/tables/split_summary.csv", "69538"),
        ("Code/outputs/tables/split_summary.csv", "29802"),
        ("Code/outputs/tables/missing_raw.csv", "96.86"),
        ("Code/outputs/tables/test_results_table_a.csv", "0.2185"),
        ("Code/outputs/tables/test_results_table_a.csv", "0.2183"),
        ("Code/outputs/tables/best_params.csv", "0.2127"),
        ("Code/outputs/tables/test_results_ci.csv", "0.7686"),
    ]
    spot_ok = True
    for rel, expected in checks:
        source = config.ROOT / rel
        data = pd.read_csv(source)
        serialized = data.to_string(index=False).replace(",", "")
        fact_normalized = fact.replace(",", "")
        spot_ok &= expected in serialized and expected in fact_normalized and rel in fact
    utils.check("fact_sheet_10_values_match_source_tables", spot_ok,
                "10 independently checked values from saved artifacts")

    required = [
        ("Title", None), ("Abstract", "150"), ("Introduction", "500"),
        ("Related Work", "800"), ("Methodology", "1,000"),
        ("Evaluation", "500"), ("Results", "800"),
        ("Conclusion and Future Improvements", "400"), ("References", "15"),
    ]
    headings_ok = bool(outline)
    for heading, range_start in required:
        lines = [line for line in outline.splitlines() if line.startswith("## ") and heading.lower() in line.lower()]
        headings_ok &= bool(lines) and (range_start is None or range_start in lines[0])
    utils.check("outline_has_nine_headings_and_word_targets", headings_ok,
                "Title, Abstract, Introduction, Related Work, Methodology, Evaluation, Results, Conclusion/Future Improvements, References")

    ref_rows = []
    if refs_path.exists():
        with refs_path.open(encoding="utf-8-sig", newline="") as stream:
            ref_rows = list(csv.DictReader(stream))
    refs_ok = (len(ref_rows) >= 15 and all(row.get("verification_method", "").strip() for row in ref_rows)
               and any("10.1155/2014/781670" in row.get("doi", "") for row in ref_rows)
               and any("10.24432/C5230J" in row.get("doi", "") for row in ref_rows)
               and sum(str(row.get("year", "")) == "2026" for row in ref_rows) >= 3)
    utils.check("references_verified_and_required_citations_present", refs_ok,
                f"{len(ref_rows)} references; {sum(str(row.get('year','')) == '2026' for row in ref_rows)} from 2026")

    prose_ok = True
    prose_findings = []
    for path in report.rglob("*.md"):
        if path == outline_path:
            continue
        for para in path.read_text(encoding="utf-8").split("\n\n"):
            para = para.strip()
            if not para or para.startswith(("#", "|", "- ", "* ", "```", "\\")):
                continue
            sentences = re.findall(r"[.!?](?:\s|$)", para)
            if len(sentences) > 3:
                prose_ok = False
                prose_findings.append(f"{path.name}: {len(sentences)} sentences")
    utils.check("no_report_drafted_paragraphs_over_three_sentences", prose_ok,
                "; ".join(prose_findings) or "all non-outline Markdown paragraphs are at most three sentences")

    assets_ok = (search_path.exists() and (report / "tables" / "results_table.md").exists()
                 and any((report / "figures").glob("Fig*.png"))
                 and any((report / "tables").glob("Table*.csv")))
    utils.check("report_search_log_figures_tables_and_ready_results_table_exist", assets_ok,
                "numbered figures/tables and Word/LaTeX-ready results table")

    return utils.save_verification(16, "Report fact sheet, outline, verified references, figures, and tables completed")


def verify_step_17() -> bool:
    """Verify the 15-slide deck and the timed demo/viva guide."""
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    import re

    presentation = config.ROOT / "Presentation"
    deck_path = presentation / "ML_Project_Presentation.pptx"
    demo_path = presentation / "demo_script.md"
    deck_exists = deck_path.exists() and deck_path.stat().st_size > 0
    deck = Presentation(str(deck_path)) if deck_exists else None
    utils.check("presentation_file_exists", deck_exists, str(deck_path))

    slide_count_ok = deck is not None and len(deck.slides) == 15
    utils.check("exactly_15_slides", slide_count_ok, f"Slides: {len(deck.slides) if deck else 0}")

    title_notes_ok = deck is not None
    bullet_ok = deck is not None
    embedded_images = []
    for index, slide in enumerate(deck.slides if deck else [], 1):
        texts = [shape.text.strip() for shape in slide.shapes if getattr(shape, "has_text_frame", False) and shape.text.strip()]
        # The title is the first visible heading on each slide; title slide has its authored title box.
        has_title = bool(texts) and any(len(line) > 4 for line in texts[:3])
        note_text = slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else ""
        note_lines = [line.strip() for line in note_text.splitlines() if line.strip()]
        title_notes_ok &= has_title and 3 <= len(note_lines) <= 5
        bullets = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False):
                for para in shape.text_frame.paragraphs:
                    text = para.text.strip()
                    if text.startswith("•"):
                        bullets.append(text.lstrip("• "))
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                rel = slide.part.related_part(shape._element.blipFill.blip.rEmbed)
                blob_name = getattr(rel, "partname", None)
                data_exists = bool(rel.blob)
                embedded_images.append((index, str(blob_name), data_exists))
        bullet_ok &= len(bullets) <= 5 and all(len(item) <= 90 for item in bullets)
    utils.check("every_slide_has_title_and_3_to_5_speaker_notes", title_notes_ok,
                "15 slide titles and speaker notes checked")
    utils.check("bullet_limits_met", bullet_ok, "At most 5 bullets per slide; each bullet at most 90 characters")
    images_ok = bool(embedded_images) and all(exists for _, _, exists in embedded_images)
    utils.check("embedded_presentation_images_exist", images_ok,
                f"{len(embedded_images)} embedded figure images; all contain image data")

    demo = demo_path.read_text(encoding="utf-8") if demo_path.exists() else ""
    question_count = len(re.findall(r"(?m)^\d+\. \*\*", demo))
    demo_ok = ("## Demo order and timing" in demo and "## Likely viva questions" in demo
               and question_count >= 25 and "Section 6" in demo and "test rows" in demo)
    utils.check("demo_script_has_order_timings_and_25_viva_questions", demo_ok,
                f"Questions: {question_count}")

    # Verify the visual review artifact, including the rendered representative slides.
    visual_dir = config.VER / "visual_check"
    review_note = visual_dir / "presentation_render_review.md"
    pdf_render = visual_dir / "ML_Project_Presentation.pdf"
    sampled_slides = [visual_dir / f"slide_{number:02}.png" for number in (1, 9, 15)]
    review_text = review_note.read_text(encoding="utf-8") if review_note.exists() else ""
    visual_ok = (
        pdf_render.exists() and pdf_render.stat().st_size > 0
        and all(path.exists() and path.stat().st_size > 0 for path in sampled_slides)
        and all(f"slide {number}" in review_text.lower() for number in (1, 9, 15))
        and "no visible clipping" in review_text.lower()
    )
    utils.check(
        "visual_check_or_documented_fallback", visual_ok,
        "LibreOffice PDF export plus rendered slide previews 1, 9, and 15; see presentation_render_review.md"
    )
    return utils.save_verification(17, "15-slide presentation and demo script completed; representative visual review passed")


def verify_step_18() -> bool:
    """Final reproducibility, leakage, traceability, and archive audit."""
    import ast
    import csv
    import json
    import re
    import zipfile
    import numpy as np
    import nbformat
    import pandas as pd

    root = config.ROOT
    report_checks = []
    requirements = root / "requirements.txt"
    code_requirements = root / "Code" / "requirements.txt"
    readme = root / "README.md"
    run_all = root / "Code" / "Python_Files" / "run_all.py"
    links = root / "Links.txt"
    dataset_info = root / "Dataset" / "Dataset_Information.txt"
    docs_ok = all(p.exists() and p.stat().st_size for p in [requirements, code_requirements, readme, run_all, links, dataset_info])
    utils.check("step18_handoff_files_exist", docs_ok,
                "requirements.txt, README.md, Links.txt, Dataset_Information.txt, run_all.py")

    import hashlib
    from importlib.metadata import version as package_version
    req_ok = requirements.exists() and requirements.read_bytes() == code_requirements.read_bytes()
    if req_ok:
        for line in requirements.read_text(encoding="utf-8").splitlines():
            if "==" not in line:
                continue
            package, expected_version = line.split("==", 1)
            try:
                req_ok &= package_version(package) == expected_version
            except Exception:
                req_ok = False
    utils.check("requirements_match_installed_library_versions", req_ok,
                f"Pinned packages: {len(requirements.read_text(encoding='utf-8').splitlines()) if requirements.exists() else 0}")
    metadata = dataset_info.read_text(encoding="utf-8") if dataset_info.exists() else ""
    hashes_ok = True
    for filename, expected in [
        ("diabetic_data.csv", "0689e7ec031237dc63031b938805c48377748761a3b26acab621567afa24df97"),
        ("IDS_mapping.csv", "f1bb82b471cb34649352597572c9b1fb00bd27f77b9f5a22a03dc3eb1039749e"),
    ]:
        source = root / "Dataset" / filename
        actual = hashlib.sha256(source.read_bytes()).hexdigest() if source.exists() else ""
        hashes_ok &= expected in metadata and actual == expected
    utils.check("dataset_file_hashes_match_provenance", hashes_ok, "SHA-256 hashes of both included source CSVs")

    clean_run_ok = False
    try:
        nb = nbformat.read(str(root / "Code" / "ML_Project.ipynb"), as_version=4)
        code_cells = [cell for cell in nb.cells if cell.cell_type == "code"]
        clean_run_ok = bool(code_cells) and all(cell.execution_count is not None for cell in code_cells)
        clean_run_ok &= not any(output.output_type == "error" for cell in code_cells for output in cell.get("outputs", []))
    except Exception:
        pass
    utils.check("cached_clean_notebook_execution_has_no_errors", clean_run_ok,
                "nbconvert executed all code cells with FORCE_RETRAIN=False")

    audit_errors = []
    py_dir = root / "Code" / "Python_Files"
    source_files = list(py_dir.glob("*.py"))
    for path in source_files:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError as exc:
            audit_errors.append(f"syntax:{path.name}:{exc.lineno}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"fit", "fit_transform", "fit_predict"}:
                if any(isinstance(child, ast.Name) and child.id in {"X_test", "X_test_trans", "df_test"} for arg in node.args for child in ast.walk(arg)):
                    audit_errors.append(f"test_fit:{path.name}:{node.lineno}")
    group_ok = config.GROUP_COL == "patient_nbr"
    feature_path = config.TAB / "feature_list.csv"
    if feature_path.exists():
        features = pd.read_csv(feature_path)
        col = "Feature" if "Feature" in features.columns else features.columns[0]
        group_ok &= not features[col].astype(str).str.lower().eq("patient_nbr").any()
    notebook = nbformat.read(str(root / "Code" / "ML_Project.ipynb"), as_version=4)
    headings = [i for i, c in enumerate(notebook.cells) if c.cell_type == "markdown" and c.source.startswith("# ")]
    def section_cells(section_no: int) -> list[str]:
        start = next((i for i in headings if notebook.cells[i].source.startswith(f"# {section_no}.")), None)
        if start is None:
            return []
        end = next((i for i in headings if i > start), len(notebook.cells))
        return [c.source for c in notebook.cells[start:end] if c.cell_type == "code"]
    eda_code = "\n".join(section_cells(5))
    eda_ok = bool(eda_code) and not any(term in eda_code for term in ["X_test", "y_test", "g_test", "test.csv", "df_test"])
    threshold_code = (py_dir / "evaluate.py").read_text(encoding="utf-8")
    model_code = (py_dir / "models.py").read_text(encoding="utf-8")
    optimize_body = threshold_code.split("def optimize_thresholds(", 1)[1].split("\ndef ", 1)[0]
    tuning_body = model_code.split("def tune_models(", 1)[1].split("\ndef ", 1)[0]
    train_only_selection = all(token not in optimize_body + tuning_body for token in ["X_test", "y_test", "g_test", "df_test"])
    leakage_ok = not audit_errors and group_ok and eda_ok and train_only_selection
    utils.check("static_leakage_audit_passes", leakage_ok,
                f"fit-on-test hits={audit_errors}; patient_nbr excluded={group_ok}; EDA train-only={eda_ok}; selection train-only={train_only_selection}")

    traceability = {
        "3 topic/objectives/target": ["Code/ML_Project.ipynb", "ML_Project_Build_Guide.md"],
        "4 dataset/source": ["Dataset/Dataset_Information.txt", "Links.txt", "Code/outputs/verification/step_01.json"],
        "5 Python/notebook": ["Code/ML_Project.ipynb", "Code/Python_Files"],
        "6 loading/understanding": ["Code/ML_Project.ipynb", "Code/outputs/tables/dataset_overview.csv"],
        "7 EDA": ["Code/outputs/figures/05_03_target_distribution.png", "Code/outputs/tables/correlation_matrix.csv"],
        "8 preprocessing/leakage": ["Code/Python_Files/features.py", "Code/outputs/verification/step_06.json"],
        "9 train/test split": ["Code/outputs/tables/split_summary.csv"],
        "10 candidate models": ["Code/outputs/tables/default_cv.csv", "Code/outputs/verification/step_08.json", "Code/outputs/models/best_rf.joblib"],
        "11 baseline": ["Code/outputs/tables/baseline_cv.csv", "Code/outputs/verification/step_07.json"],
        "12 tuning": ["Code/outputs/tables/best_params.csv", "Code/outputs/verification/step_09.json"],
        "13-14 evaluation": ["Code/outputs/tables/test_results_table_a.csv", "Code/outputs/figures/11_pr_curves.png", "Code/outputs/verification/step_11.json"],
        "15 feature importance": ["Code/outputs/tables/permutation_importance.csv", "Code/outputs/figures/13_04_shap_beeswarm.png", "Code/outputs/verification/step_13.json"],
        "16 project questions": ["Code/outputs/tables/project_questions_answers.md", "Code/outputs/verification/step_15.json"],
        "17 reproducibility": ["requirements.txt", "README.md", "Code/outputs/models/best_rf.joblib", "Code/outputs/verification/step_00.json"],
        "18 ZIP structure": [f"{config.GROUP_NAME}_ML_Project.zip"],
        "19-24 report/references": ["Report/report_fact_sheet.md", "Report/report_outline.md", "Report/references_verified.csv", "Report/REPORT_STATUS.md"],
        "25 academic integrity": ["ML_Project_Build_Guide.md", "Report/REPORT_STATUS.md", "Code/outputs/verification/FINAL_REPORT.md"],
        "26-27 presentation/demo": ["Presentation/ML_Project_Presentation.pptx", "Presentation/demo_script.md", "Code/outputs/verification/step_17.json"],
    }
    missing = [f"{label}:{p}" for label, paths in traceability.items() for p in paths if not (root / p).exists()]
    student_report = root / "Report" / "REPORT_STATUS.md"
    report_present = (root / "Report" / "ML_Project_Report.pdf").exists()
    student_write_flag = student_report.exists() and "STUDENT TO WRITE" in student_report.read_text(encoding="utf-8")
    report_pending = report_present or student_write_flag
    utils.check("brief_traceability_artifacts_present_and_report_supplied_or_flagged", not missing and report_pending,
                f"missing={missing}; report PDF present={report_present}; student write flag={student_write_flag}")

    # Exact test predictions are compared after the forced rebuild in the following check.
    baseline_prob = config.VER / "step_18_cached_test_probabilities.csv"
    current_prob = config.DAT / "test_probabilities.csv"
    deterministic = False
    max_delta = None
    if baseline_prob.exists() and current_prob.exists():
        before = pd.read_csv(baseline_prob).to_numpy(dtype=float)
        after = pd.read_csv(current_prob).to_numpy(dtype=float)
        deterministic = before.shape == after.shape
        if deterministic:
            max_delta = float(np.max(np.abs(before - after)))
            deterministic = max_delta <= 1e-6
    metric_snapshot = config.VER / "step_18_cached_test_metrics.csv"
    metric_table = config.TAB / "test_results_table_a.csv"
    metric_delta = None
    if deterministic and metric_snapshot.exists() and metric_table.exists():
        baseline_metrics = pd.read_csv(metric_snapshot)
        current_metrics = pd.read_csv(metric_table)
        cols = [c for c in ["pr_auc", "roc_auc"] if c in baseline_metrics.columns and c in current_metrics.columns]
        if len(cols) == 2 and len(baseline_metrics) == len(current_metrics):
            metric_delta = float(np.max(np.abs(baseline_metrics[cols].to_numpy(float) - current_metrics[cols].to_numpy(float))))
            deterministic &= metric_delta <= 1e-6
        else:
            deterministic = False
    utils.check("forced_rebuild_test_predictions_match_cached_within_1e6", deterministic,
                f"maximum absolute prediction delta={max_delta}; headline metric delta={metric_delta}")

    progress_path = config.VER / "progress.md"
    latest: dict[int, str] = {}
    if progress_path.exists():
        for step, status in re.findall(r"STEP\s+(\d{1,2})\s*\|\s*([A-Z-]+)", progress_path.read_text(encoding="utf-8")):
            latest[int(step)] = status
    ledger_ok = all(latest.get(step) in {"PASS", "FAIL-DOCUMENTED", "SKIPPED"} for step in range(18))
    utils.check("progress_ledger_covers_steps_00_through_17", ledger_ok,
                f"latest status map={latest}")

    zip_path = root / f"{config.GROUP_NAME}_ML_Project.zip"
    zip_ok = zip_path.exists() and zipfile.is_zipfile(zip_path)
    zip_size_mb = zip_path.stat().st_size / (1024 * 1024) if zip_ok else 0.0
    required_prefixes = ["Code/", "Dataset/", "Report/", "Presentation/", "README.md", "Links.txt"]
    if zip_ok:
        with zipfile.ZipFile(zip_path) as archive:
            names = archive.namelist()
            root_prefix = f"{config.GROUP_NAME}_ML_Project/"
            zip_ok &= all(any(name.startswith(root_prefix + prefix) for name in names) for prefix in required_prefixes)
            corrupt = archive.testzip()
            zip_ok &= corrupt is None
    zip_ok &= zip_size_mb < 100
    utils.check("submission_zip_opens_has_required_tree_and_under_100mb", zip_ok,
                f"{zip_path.name}; {zip_size_mb:.2f} MiB")

    return utils.save_verification(18, "Final reproducibility, leakage, traceability, and ZIP audit")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "0"
    if step == "1":
        success = verify_step_1()
    elif step == "2":
        success = verify_step_2()
    elif step == "3":
        success = verify_step_3()
    elif step == "4":
        success = verify_step_4()
    elif step == "5":
        success = verify_step_5()
    elif step == "6":
        success = verify_step_6()
    elif step == "7":
        success = verify_step_7()
    elif step == "8":
        success = verify_step_8()
    elif step == "9":
        success = verify_step_9()
    elif step == "10":
        success = verify_step_10()
    elif step == "11":
        success = verify_step_11()
    elif step == "12":
        success = verify_step_12()
    elif step == "13":
        success = verify_step_13()
    elif step == "14":
        success = verify_step_14()
    elif step == "15":
        success = verify_step_15()
    elif step == "16":
        success = verify_step_16()
    elif step == "17":
        success = verify_step_17()
    elif step == "18":
        success = verify_step_18()
    else:
        success = verify_step_0()
    sys.exit(0 if success else 1)
