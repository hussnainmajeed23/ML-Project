import os
from pathlib import Path

RANDOM_STATE = 42
FAST_MODE = os.getenv("ML_FAST_MODE", "False").lower() in {"1", "true", "yes"}  # 10% smoke-test sample
FORCE_RETRAIN = os.getenv("ML_FORCE_RETRAIN", "False").lower() in {"1", "true", "yes"}  # bypass caches
GROUP_NAME = os.getenv("ML_GROUP_NAME", "GroupXX")  # set before final submission

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "Dataset"
RAW_CSV = DATA_DIR / "diabetic_data.csv"
IDS_CSV = DATA_DIR / "IDS_mapping.csv"
OUT = ROOT / "Code" / "outputs"
FIG, TAB, MOD, DAT, VER = (OUT / d for d in ["figures", "tables", "models", "data", "verification"])
for p in (FIG, TAB, MOD, DAT, VER):
    p.mkdir(parents=True, exist_ok=True)

# Ensure local writable cache for matplotlib
mpl_dir = OUT / ".mplconfig"
mpl_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir.resolve()))

TARGET_RAW, TARGET = "readmitted", "readmit_30d"
ID_COL, GROUP_COL = "encounter_id", "patient_nbr"
TEST_SIZE, CV_FOLDS = 0.30, 5
EXPIRED_HOSPICE_IDS = [11, 13, 14, 19, 20, 21]   # discharge_disposition_id: died or hospice

MED_COLS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
            "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
            "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide", "examide",
            "citoglipton", "insulin", "glyburide-metformin", "glipizide-metformin",
            "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone"]
