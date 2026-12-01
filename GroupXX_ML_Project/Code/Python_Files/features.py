"""
Feature engineering, winsorization, and preprocessing pipeline construction.
"""

from typing import List, Dict, Any, Tuple
import pandas as pd
import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold

import config


def icd9_group(code: Any) -> str:
    """
    Map raw ICD-9 diagnosis code into clinical diagnostic categories per Strack et al. (2014).
    """
    if pd.isna(code):
        return "Missing"
    c = str(code).strip()
    if c.startswith(("V", "E")):
        return "Other"
    try:
        v = float(c)
    except ValueError:
        return "Other"
    if int(v) == 250:
        return "Diabetes"
    if (390 <= v <= 459) or int(v) == 785:
        return "Circulatory"
    if (460 <= v <= 519) or int(v) == 786:
        return "Respiratory"
    if (520 <= v <= 579) or int(v) == 787:
        return "Digestive"
    if (580 <= v <= 629) or int(v) == 788:
        return "Genitourinary"
    if 140 <= v <= 239:
        return "Neoplasms"
    if 710 <= v <= 739:
        return "Musculoskeletal"
    if 800 <= v <= 999:
        return "Injury"
    return "Other"


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Stateless feature engineering transformer for diabetes inpatient encounters.
    
    Operations:
    1. Map diag_1, diag_2, diag_3 via icd9_group(); drop raw diag_* codes.
    2. Map age intervals to numeric midpoint age_mid (e.g. '[60-70)' -> 65.0); drop age.
    3. Calculate total prior healthcare encounters: n_prior_visits.
    4. Compute log1p transformations for skewed visit counts.
    5. Count active medications (n_meds_active) and dosage adjustments (n_med_changes).
    6. Retain individual medication categories.
    """
    
    def __init__(self):
        self.age_map = {
            "[0-10)": 5.0, "[10-20)": 15.0, "[20-30)": 25.0, "[30-40)": 35.0, "[40-50)": 45.0,
            "[50-60)": 55.0, "[60-70)": 65.0, "[70-80)": 75.0, "[80-90)": 85.0, "[90-100)": 95.0
        }

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X).copy()

        # 1. ICD-9 Chapter Mapping
        for col in ["diag_1", "diag_2", "diag_3"]:
            if col in df.columns:
                df[f"{col}_grp"] = df[col].map(icd9_group)
                df = df.drop(columns=[col])

        # 2. Age Midpoint
        if "age" in df.columns:
            df["age_mid"] = df["age"].map(lambda x: self.age_map.get(str(x).strip(), 55.0)).astype(float)
            df = df.drop(columns=["age"])

        # 3. Prior Visit Composite & Log Transforms
        if "number_outpatient" in df.columns and "number_emergency" in df.columns and "number_inpatient" in df.columns:
            df["n_prior_visits"] = df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]
            df["log1p_number_outpatient"] = np.log1p(df["number_outpatient"])
            df["log1p_number_emergency"] = np.log1p(df["number_emergency"])
            df["log1p_number_inpatient"] = np.log1p(df["number_inpatient"])
            df["log1p_n_prior_visits"] = np.log1p(df["n_prior_visits"])

        # 4. Medication Dynamics
        med_cols = [c for c in config.MED_COLS if c in df.columns]
        if med_cols:
            df["n_meds_active"] = (df[med_cols] != "No").sum(axis=1)
            df["n_med_changes"] = df[med_cols].isin(["Up", "Down"]).sum(axis=1)

        return df

    def set_output(self, transform=None):
        return self


class Winsorizer(BaseEstimator, TransformerMixin):
    """
    Robust percentile winsorizer that learns lower and upper clipping bounds on training folds.
    """
    
    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X: pd.DataFrame, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.feature_names_in_ = np.array(X_df.columns, dtype=object)
        self.lower_limits_ = {}
        self.upper_limits_ = {}
        for c in X_df.columns:
            self.lower_limits_[c] = float(np.percentile(X_df[c].dropna(), self.lower * 100))
            self.upper_limits_[c] = float(np.percentile(X_df[c].dropna(), self.upper * 100))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X).copy()
        for c in X_df.columns:
            if c in self.lower_limits_:
                X_df[c] = np.clip(X_df[c], self.lower_limits_[c], self.upper_limits_[c])
        return X_df

    def set_output(self, transform=None):
        return self


def build_preprocessor(X_sample: pd.DataFrame = None) -> Pipeline:
    """
    Construct the full leakage-safe scikit-learn preprocessing pipeline.
    
    Parameters
    ----------
    X_sample : pd.DataFrame, optional
        Sample features DataFrame (typically X_train) used to deduce NUM_COLS and CAT_COLS.
        
    Returns
    -------
    Pipeline
        Fittable scikit-learn pipeline composed of FeatureEngineer, ColumnTransformer, and VarianceThreshold.
    """
    if X_sample is None:
        train_path = config.DAT / "train.csv"
        df_train = pd.read_csv(train_path, low_memory=False)
        X_sample = df_train.drop(columns=[config.TARGET, config.GROUP_COL])

    fe = FeatureEngineer()
    fe_sample = fe.fit_transform(X_sample)

    num_cols = fe_sample.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = fe_sample.select_dtypes(exclude=[np.number]).columns.tolist()

    # Save feature_list.csv
    feat_records = [
        {"Feature": col, "Type": "Numeric", "Pipeline_Treatment": "Winsorizer(1-99%) + StandardScaler"}
        for col in num_cols
    ] + [
        {"Feature": col, "Type": "Categorical", "Pipeline_Treatment": "SimpleImputer('Missing') + OneHotEncoder(min_freq=0.01)"}
        for col in cat_cols
    ]
    feat_df = pd.DataFrame(feat_records)
    feat_df.to_csv(config.TAB / "feature_list.csv", index=False)

    num_pipe = Pipeline([
        ("clip", Winsorizer(lower=0.01, upper=0.99)),
        ("scale", StandardScaler())
    ])

    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False))
    ])

    prep = ColumnTransformer(
        [("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)],
        verbose_feature_names_out=False
    ).set_output(transform="pandas")

    preprocessor = Pipeline([
        ("fe", fe),
        ("prep", prep),
        ("var", VarianceThreshold(threshold=0.005 * 0.995).set_output(transform="pandas"))
    ])

    return preprocessor
