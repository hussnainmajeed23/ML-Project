"""
Data loading, structural cleaning, and group-aware train/test splitting.
"""

from pathlib import Path
from typing import Dict, Tuple, Any, List
import pandas as pd
import numpy as np

import config


def load_raw(csv_path: Path = config.RAW_CSV) -> pd.DataFrame:
    """
    Load raw diabetes dataset preserving 'None' strings and marking '?' as NaN.
    
    Parameters
    ----------
    csv_path : Path, optional
        Path to diabetic_data.csv (default from config.RAW_CSV)
        
    Returns
    -------
    pd.DataFrame
        Raw dataframe of 101,766 rows and 50 columns.
    """
    df = pd.read_csv(
        csv_path,
        na_values=["?"],
        keep_default_na=False,
        low_memory=False
    )
    return df


def generate_step_2_tables(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Generate and save all required Step 2 summary tables.
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe loaded via load_raw().
        
    Returns
    -------
    Dict[str, pd.DataFrame]
        Dictionary of generated summary tables.
    """
    tables = {}

    # 1. dataset_overview.csv
    n_encounters = len(df)
    n_patients = df[config.GROUP_COL].nunique()
    n_features = df.shape[1] - 3  # minus encounter_id, patient_nbr, readmitted
    n_duplicates = df.duplicated().sum()
    n_dup_encounters = df[config.ID_COL].duplicated().sum()
    pos_target = (df[config.TARGET_RAW] == "<30").sum()
    pos_pct = (pos_target / n_encounters) * 100.0

    overview_df = pd.DataFrame([
        {"Metric": "Total Encounters (Rows)", "Value": str(n_encounters)},
        {"Metric": "Total Columns", "Value": str(df.shape[1])},
        {"Metric": "Input Features Count", "Value": str(n_features)},
        {"Metric": "Unique Patients", "Value": str(n_patients)},
        {"Metric": "Patients with >1 Encounter", "Value": str((df[config.GROUP_COL].value_counts() > 1).sum())},
        {"Metric": "Maximum Encounters for Single Patient", "Value": str(df[config.GROUP_COL].value_counts().max())},
        {"Metric": "Full-row Duplicates", "Value": str(n_duplicates)},
        {"Metric": "Duplicate Encounter IDs", "Value": str(n_dup_encounters)},
        {"Metric": "Target Positive Count (<30 days)", "Value": str(pos_target)},
        {"Metric": "Target Positive Prevalence (%)", "Value": f"{pos_pct:.2f}%"}
    ])
    overview_df.to_csv(config.TAB / "dataset_overview.csv", index=False)
    tables["dataset_overview"] = overview_df

    # 2. dtypes.csv (covers all 50 columns)
    dtypes_df = pd.DataFrame({
        "column": df.columns,
        "dtype": [str(t) for t in df.dtypes],
        "non_null_count": df.notna().sum().values,
        "null_count": df.isna().sum().values,
        "null_pct": (df.isna().mean().values * 100).round(2)
    })
    dtypes_df.to_csv(config.TAB / "dtypes.csv", index=False)
    tables["dtypes"] = dtypes_df

    # 3. missing_raw.csv (sorted descending)
    missing_series = df.isna().sum()
    missing_df = pd.DataFrame({
        "column": missing_series.index,
        "missing_count": missing_series.values,
        "missing_pct": (missing_series.values / len(df) * 100).round(2)
    }).sort_values(by="missing_count", ascending=False).reset_index(drop=True)
    missing_df.to_csv(config.TAB / "missing_raw.csv", index=False)
    tables["missing_raw"] = missing_df

    # 4. describe_numeric.csv
    num_df = df.describe().T.reset_index().rename(columns={"index": "column"})
    num_df.to_csv(config.TAB / "describe_numeric.csv", index=False)
    tables["describe_numeric"] = num_df

    # 5. describe_categorical.csv
    cat_df = df.describe(include=["object"]).T.reset_index().rename(columns={"index": "column"})
    cat_df.to_csv(config.TAB / "describe_categorical.csv", index=False)
    tables["describe_categorical"] = cat_df

    # 6. variable_dictionary.csv
    var_dict = [
        {"Variable": "encounter_id", "Type": "Identifier (Integer)", "Description": "Unique identifier of an encounter", "Clinical Significance": "Must be dropped prior to modeling; no clinical signal."},
        {"Variable": "patient_nbr", "Type": "Identifier (Integer)", "Description": "Unique identifier of a patient", "Clinical Significance": "Used strictly for group splitting to prevent patient leakage."},
        {"Variable": "race", "Type": "Categorical (Nominal)", "Description": "Patient race/ethnicity (Caucasian, AfricanAmerican, Asian, Hispanic, Other)", "Clinical Significance": "Sensitive demographic attribute used for fairness/subgroup auditing."},
        {"Variable": "gender", "Type": "Categorical (Binary)", "Description": "Biological sex (Male, Female, Unknown/Invalid)", "Clinical Significance": "Demographic factor; 3 invalid records dropped in cleaning."},
        {"Variable": "age", "Type": "Categorical (Ordinal)", "Description": "10-year age intervals ([0-10) to [90-100))", "Clinical Significance": "Biological age bracket affecting baseline chronic disease risk."},
        {"Variable": "weight", "Type": "Categorical (Binned)", "Description": "Binned body weight in pounds", "Clinical Significance": "Over 96% missing; unreliably documented and dropped in structural cleaning."},
        {"Variable": "admission_type_id", "Type": "Categorical (Encoded ID)", "Description": "Admission urgency: Emergency, Urgent, Elective, Newborn, Trauma, etc.", "Clinical Significance": "Mapped to 4 clinically distinct groupings (Emergency, Urgent, Elective, Other)."},
        {"Variable": "discharge_disposition_id", "Type": "Categorical (Encoded ID)", "Description": "Discharge destination: Home, Transfer, Hospice, Expired, etc.", "Clinical Significance": "Identifies hospice/death exclusions (11, 13, 14, 19, 20, 21); remainder grouped."},
        {"Variable": "admission_source_id", "Type": "Categorical (Encoded ID)", "Description": "Admission origin: Referral, Emergency room, Transfer, etc.", "Clinical Significance": "Indicates entry pathway into inpatient care."},
        {"Variable": "time_in_hospital", "Type": "Numeric (Integer days)", "Description": "Duration of stay (1-14 days)", "Clinical Significance": "Proxy for severity of illness and clinical complexity during admission."},
        {"Variable": "payer_code", "Type": "Categorical (Nominal)", "Description": "Payer identification code (e.g., MC, MD, HM, UN)", "Clinical Significance": "Insurance category; 39.56% missing."},
        {"Variable": "medical_specialty", "Type": "Categorical (Nominal)", "Description": "Specialty of admitting physician (e.g., Cardiology, Internal Medicine)", "Clinical Significance": "49.08% missing; high cardinality reflecting admitting department."},
        {"Variable": "num_lab_procedures", "Type": "Numeric (Integer count)", "Description": "Total laboratory diagnostic tests performed during stay", "Clinical Significance": "Reflects acute diagnostic monitoring and underlying metabolic instability."},
        {"Variable": "num_procedures", "Type": "Numeric (Integer count)", "Description": "Total non-lab procedural interventions performed", "Clinical Significance": "Interventional surgical/procedural burden during admission."},
        {"Variable": "num_medications", "Type": "Numeric (Integer count)", "Description": "Total distinct medications administered during stay", "Clinical Significance": "Key indicator of polypharmacy and multi-system medical burden."},
        {"Variable": "number_outpatient", "Type": "Numeric (Integer count)", "Description": "Outpatient visits in the preceding 12 months", "Clinical Significance": "Prior healthcare utilization and chronic ambulatory care engagement."},
        {"Variable": "number_emergency", "Type": "Numeric (Integer count)", "Description": "Emergency visits in the preceding 12 months", "Clinical Significance": "Prior acute decompensation events; potent predictor of readmission risk."},
        {"Variable": "number_inpatient", "Type": "Numeric (Integer count)", "Description": "Inpatient admissions in the preceding 12 months", "Clinical Significance": "Strongest clinical predictor: prior hospitalization index."},
        {"Variable": "diag_1", "Type": "Categorical (ICD-9 Code)", "Description": "Primary discharge diagnosis ICD-9 code", "Clinical Significance": "Principal reason for inpatient admission; mapped to clinical disease chapters."},
        {"Variable": "diag_2", "Type": "Categorical (ICD-9 Code)", "Description": "Secondary concurrent diagnosis ICD-9 code", "Clinical Significance": "Major comorbidity influencing patient clinical trajectory."},
        {"Variable": "diag_3", "Type": "Categorical (ICD-9 Code)", "Description": "Additional comorbidity ICD-9 code", "Clinical Significance": "Tertiary comorbidity contributing to multi-system risk."},
        {"Variable": "number_diagnoses", "Type": "Numeric (Integer count)", "Description": "Total diagnoses entered into encounter record (1-16)", "Clinical Significance": "Broad measure of multimorbidity index."},
        {"Variable": "max_glu_serum", "Type": "Categorical (Nominal)", "Description": "Blood glucose measurement result (None, Norm, >200, >300)", "Clinical Significance": "'None' represents unmeasured test (84,748 cases); real clinical category."},
        {"Variable": "A1Cresult", "Type": "Categorical (Nominal)", "Description": "HbA1c test result (None, Norm, >7, >8)", "Clinical Significance": "Core biomarker for diabetic control; unmeasured in ~83% of encounters."},
        {"Variable": "change", "Type": "Categorical (Binary)", "Description": "Whether diabetic medication was adjusted during stay (Ch / No)", "Clinical Significance": "Clinical adjustment signal indicating dynamic therapy re-titration."},
        {"Variable": "diabetesMed", "Type": "Categorical (Binary)", "Description": "Whether any diabetes medication was prescribed (Yes / No)", "Clinical Significance": "Pharmacological treatment status for diabetes."},
        {"Variable": "23 Medication Features", "Type": "Categorical (Nominal 4 levels)", "Description": "Specific oral agents & insulin (No, Steady, Up, Down)", "Clinical Significance": "Individual drug usage and dose titration trends during hospital stay."},
        {"Variable": "readmitted", "Type": "Categorical (Target)", "Description": "Raw readmission outcome (<30, >30, NO)", "Clinical Significance": "Converted to binary readmit_30d = 1 if '<30' else 0."}
    ]
    var_dict_df = pd.DataFrame(var_dict)
    var_dict_df.to_csv(config.TAB / "variable_dictionary.csv", index=False)
    tables["variable_dictionary"] = var_dict_df

    # 7. duplicate_summary.csv
    enc_counts = df[config.GROUP_COL].value_counts()
    dup_df = pd.DataFrame([
        {"Metric": "Full Row Duplicates", "Count": int(n_duplicates), "Percentage": 0.0},
        {"Metric": "Duplicate Encounter IDs", "Count": int(n_dup_encounters), "Percentage": 0.0},
        {"Metric": "Total Encounters", "Count": int(n_encounters), "Percentage": 100.0},
        {"Metric": "Unique Patients", "Count": int(n_patients), "Percentage": round(n_patients / n_encounters * 100, 2)},
        {"Metric": "Patients with 1 Encounter", "Count": int((enc_counts == 1).sum()), "Percentage": round((enc_counts == 1).mean() * 100, 2)},
        {"Metric": "Patients with 2-4 Encounters", "Count": int(((enc_counts >= 2) & (enc_counts <= 4)).sum()), "Percentage": round(((enc_counts >= 2) & (enc_counts <= 4)).mean() * 100, 2)},
        {"Metric": "Patients with 5+ Encounters", "Count": int((enc_counts >= 5).sum()), "Percentage": round((enc_counts >= 5).mean() * 100, 2)}
    ])
    dup_df.to_csv(config.TAB / "duplicate_summary.csv", index=False)
    tables["duplicate_summary"] = dup_df

    # 8. input_features.csv
    feature_cols = [c for c in df.columns if c not in [config.ID_COL, config.GROUP_COL, config.TARGET_RAW]]
    input_feat_df = pd.DataFrame({
        "Feature": feature_cols,
        "Dtype": [str(df[c].dtype) for c in feature_cols],
        "Unique_Values": [df[c].nunique() for c in feature_cols],
        "Sample_Values": [str(df[c].dropna().unique()[:3].tolist()) for c in feature_cols]
    })
    input_feat_df.to_csv(config.TAB / "input_features.csv", index=False)
    tables["input_features"] = input_feat_df

    # 9. target_summary.csv
    t_counts = df[config.TARGET_RAW].value_counts()
    target_df = pd.DataFrame({
        "Category": t_counts.index,
        "Encounters": t_counts.values,
        "Proportion_Pct": (t_counts.values / len(df) * 100).round(2),
        "Binary_readmit_30d_label": [1 if c == "<30" else 0 for c in t_counts.index]
    })
    target_df.to_csv(config.TAB / "target_summary.csv", index=False)
    tables["target_summary"] = target_df

    return tables


def clean_structural(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply non-learned, rule-based structural cleaning to the raw dataset.
    
    Rules applied (Step 3):
    1. Create readmit_30d = (readmitted == '<30').astype(int); drop raw readmitted.
    2. Drop rows with gender == 'Unknown/Invalid'.
    3. Drop rows with discharge_disposition_id in EXPIRED_HOSPICE_IDS (11, 13, 14, 19, 20, 21).
    4. Drop encounter_id (identifier). Keep patient_nbr exclusively as a grouping key.
    5. Drop weight (>96% missing).
    6. Drop single unique-value columns (zero-variance features detected dynamically).
    7. Map administrative ID columns (admission_type_id, discharge_disposition_id, admission_source_id).
    8. Preserve missing values as NaN for downstream scikit-learn pipeline imputation.
    9. Log each rule's impact to cleaning_log.csv and save cleaned.csv.
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe.
        
    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (cleaned_df, cleaning_log_df)
    """
    df_clean = df.copy()
    initial_rows, initial_cols = df_clean.shape
    log_entries: List[Dict[str, Any]] = []

    # Rule 1: Binary target creation & drop raw readmitted
    df_clean[config.TARGET] = (df_clean[config.TARGET_RAW] == "<30").astype(int)
    df_clean.drop(columns=[config.TARGET_RAW], inplace=True)
    log_entries.append({
        "Rule": "1. Create Binary Target",
        "Action": f"Defined {config.TARGET} = (readmitted == '<30').astype(int) and dropped {config.TARGET_RAW}",
        "Rows_Affected": 0,
        "Cols_Affected": 0,  # +1 new target, -1 raw target
        "Remaining_Rows": len(df_clean),
        "Remaining_Cols": df_clean.shape[1],
        "Rationale": "Focus prediction specifically on 30-day acute readmissions per clinical definition."
    })

    # Rule 2: Exclude Unknown/Invalid gender
    invalid_gender_mask = df_clean["gender"] == "Unknown/Invalid"
    n_invalid_gender = invalid_gender_mask.sum()
    df_clean = df_clean[~invalid_gender_mask].copy()
    log_entries.append({
        "Rule": "2. Drop Invalid Gender",
        "Action": f"Dropped rows where gender == 'Unknown/Invalid'",
        "Rows_Affected": int(n_invalid_gender),
        "Cols_Affected": 0,
        "Remaining_Rows": len(df_clean),
        "Remaining_Cols": df_clean.shape[1],
        "Rationale": "Invalid demographic entries with negligible sample size (3 encounters)."
    })

    # Rule 3: Exclude Expired / Hospice Discharges
    expired_mask = df_clean["discharge_disposition_id"].isin(config.EXPIRED_HOSPICE_IDS)
    n_expired = expired_mask.sum()
    df_clean = df_clean[~expired_mask].copy()
    log_entries.append({
        "Rule": "3. Drop Expired/Hospice",
        "Action": f"Dropped rows with discharge_disposition_id in {config.EXPIRED_HOSPICE_IDS}",
        "Rows_Affected": int(n_expired),
        "Cols_Affected": 0,
        "Remaining_Rows": len(df_clean),
        "Remaining_Cols": df_clean.shape[1],
        "Rationale": "Patients deceased or discharged to hospice cannot be readmitted; retaining them biases risk estimation."
    })

    # Rule 4: Drop encounter_id identifier (keep patient_nbr for grouping)
    if config.ID_COL in df_clean.columns:
        df_clean.drop(columns=[config.ID_COL], inplace=True)
        log_entries.append({
            "Rule": "4. Drop Transaction ID",
            "Action": f"Dropped {config.ID_COL}; retained {config.GROUP_COL} strictly for group splitting",
            "Rows_Affected": 0,
            "Cols_Affected": 1,
            "Remaining_Rows": len(df_clean),
            "Remaining_Cols": df_clean.shape[1],
            "Rationale": "Encounter ID is an arbitrary database index that carries no clinical generalization signal."
        })

    # Rule 5: Drop weight feature (>96% missing)
    weight_missing_pct = df["weight"].isna().mean() * 100
    if "weight" in df_clean.columns:
        df_clean.drop(columns=["weight"], inplace=True)
        log_entries.append({
            "Rule": "5. Drop High-Missing Feature",
            "Action": f"Dropped 'weight' ({weight_missing_pct:.2f}% missing)",
            "Rows_Affected": 0,
            "Cols_Affected": 1,
            "Remaining_Rows": len(df_clean),
            "Remaining_Cols": df_clean.shape[1],
            "Rationale": "Extreme missingness (>96%) makes statistical imputation unreliable and clinically misleading."
        })

    # Rule 6: Drop single unique-value columns (zero-variance)
    single_val_cols = [c for c in df_clean.columns if df_clean[c].nunique(dropna=False) <= 1]
    if single_val_cols:
        df_clean.drop(columns=single_val_cols, inplace=True)
        log_entries.append({
            "Rule": "6. Drop Zero-Variance Columns",
            "Action": f"Dropped single unique-value columns: {single_val_cols}",
            "Rows_Affected": 0,
            "Cols_Affected": len(single_val_cols),
            "Remaining_Rows": len(df_clean),
            "Remaining_Cols": df_clean.shape[1],
            "Rationale": "Features with zero variance provide no discriminatory information to ML models."
        })

    # Rule 7: Map ID columns using clinical groupings
    adm_type_map = {1: "Emergency", 2: "Urgent", 3: "Elective"}
    df_clean["admission_type_id"] = df_clean["admission_type_id"].map(
        lambda x: adm_type_map.get(x, "Other/Unknown")
    )

    def map_discharge(x):
        if x == 1:
            return "Home"
        elif x in [6, 8]:
            return "Home health"
        elif x in [2, 3, 4, 5, 22, 23, 24, 27, 28, 29, 30]:
            return "Facility/transfer"
        else:
            return "Other"

    df_clean["discharge_disposition_id"] = df_clean["discharge_disposition_id"].map(map_discharge)

    def map_source(x):
        if x in [1, 2, 3]:
            return "Referral"
        elif x in [4, 5, 6, 10, 18, 22, 25, 26]:
            return "Transfer"
        elif x == 7:
            return "Emergency room"
        else:
            return "Other"

    df_clean["admission_source_id"] = df_clean["admission_source_id"].map(map_source)

    log_entries.append({
        "Rule": "7. Map Administrative ID Columns",
        "Action": "Mapped admission_type_id, discharge_disposition_id, and admission_source_id to clinical clusters",
        "Rows_Affected": 0,
        "Cols_Affected": 0,
        "Remaining_Rows": len(df_clean),
        "Remaining_Cols": df_clean.shape[1],
        "Rationale": "Transforms fragmented database keys into clinically coherent, interpretable categorical groupings."
    })

    # Rule 8: Preserve missing values as NaN for pipeline imputation
    log_entries.append({
        "Rule": "8. Preserve Missingness as NaN",
        "Action": "Kept remaining clinical missing values (race, diag_1..3, etc.) as NaN",
        "Rows_Affected": 0,
        "Cols_Affected": 0,
        "Remaining_Rows": len(df_clean),
        "Remaining_Cols": df_clean.shape[1],
        "Rationale": "Imputation must strictly be learned on training folds within scikit-learn pipeline (prevent leakage)."
    })

    # Save cleaning log and cleaned dataset
    cleaning_log_df = pd.DataFrame(log_entries)
    cleaning_log_df.to_csv(config.TAB / "cleaning_log.csv", index=False)
    df_clean.to_csv(config.DAT / "cleaned.csv", index=False)

    return df_clean, cleaning_log_df


def group_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Perform a leakage-safe 70/30 group-based stratified train/test split.
    
    Uses StratifiedGroupKFold on patient_nbr and readmit_30d.
    In FAST_MODE, subsamples patients (not rows) to ~10% first.
    
    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe.
        
    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (df_train, df_test)
    """
    from sklearn.model_selection import StratifiedGroupKFold

    df_work = df.copy()
    if config.FAST_MODE:
        unique_pts = df_work[config.GROUP_COL].drop_duplicates()
        sample_pts = unique_pts.sample(frac=0.10, random_state=config.RANDOM_STATE)
        df_work = df_work[df_work[config.GROUP_COL].isin(sample_pts)].reset_index(drop=True)

    y = df_work[config.TARGET]
    g = df_work[config.GROUP_COL]

    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=config.RANDOM_STATE)
    folds = [te for _, te in sgkf.split(df_work, y, g)]
    test_pos = np.concatenate(folds[:3])  # 3 of 10 folds = about 30% test
    train_pos = np.concatenate(folds[3:])

    df_train = df_work.iloc[train_pos].reset_index(drop=True)
    df_test = df_work.iloc[test_pos].reset_index(drop=True)

    # Save split datasets
    df_train.to_csv(config.DAT / "train.csv", index=False)
    df_test.to_csv(config.DAT / "test.csv", index=False)

    # Save split summary table
    train_n = len(df_train)
    test_n = len(df_test)
    total_n = len(df_work)

    train_pts = df_train[config.GROUP_COL].nunique()
    test_pts = df_test[config.GROUP_COL].nunique()
    total_pts = df_work[config.GROUP_COL].nunique()

    train_pos_cnt = int(df_train[config.TARGET].sum())
    test_pos_cnt = int(df_test[config.TARGET].sum())
    total_pos_cnt = int(df_work[config.TARGET].sum())

    train_prev = (train_pos_cnt / train_n) * 100.0
    test_prev = (test_pos_cnt / test_n) * 100.0
    total_prev = (total_pos_cnt / total_n) * 100.0

    summary_df = pd.DataFrame([
        {
            "Partition": "Train (70%)",
            "Encounters": train_n,
            "Encounter_Share": f"{(train_n / total_n)*100:.2f}%",
            "Unique_Patients": train_pts,
            "Positive_Readmissions": train_pos_cnt,
            "Readmission_Rate": f"{train_prev:.2f}%"
        },
        {
            "Partition": "Test (30%)",
            "Encounters": test_n,
            "Encounter_Share": f"{(test_n / total_n)*100:.2f}%",
            "Unique_Patients": test_pts,
            "Positive_Readmissions": test_pos_cnt,
            "Readmission_Rate": f"{test_prev:.2f}%"
        },
        {
            "Partition": "Total Cohort",
            "Encounters": total_n,
            "Encounter_Share": "100.00%",
            "Unique_Patients": total_pts,
            "Positive_Readmissions": total_pos_cnt,
            "Readmission_Rate": f"{total_prev:.2f}%"
        }
    ])
    summary_df.to_csv(config.TAB / "split_summary.csv", index=False)

    return df_train, df_test


def get_split_data(
    df: pd.DataFrame = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Return X_train, X_test, y_train, y_test, g_train, g_test.
    Loads from cached train.csv/test.csv if available.
    """
    train_path = config.DAT / "train.csv"
    test_path = config.DAT / "test.csv"

    if train_path.exists() and test_path.exists() and not config.FORCE_RETRAIN and df is None:
        df_train = pd.read_csv(train_path, low_memory=False)
        df_test = pd.read_csv(test_path, low_memory=False)
    else:
        if df is None:
            df = pd.read_csv(config.DAT / "cleaned.csv", low_memory=False)
        df_train, df_test = group_split(df)

    X_train = df_train.drop(columns=[config.TARGET, config.GROUP_COL])
    y_train = df_train[config.TARGET]
    g_train = df_train[config.GROUP_COL]

    X_test = df_test.drop(columns=[config.TARGET, config.GROUP_COL])
    y_test = df_test[config.TARGET]
    g_test = df_test[config.GROUP_COL]

    return X_train, X_test, y_train, y_test, g_train, g_test

