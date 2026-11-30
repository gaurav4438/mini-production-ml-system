"""Central configuration: paths, feature contract, split policy and business costs.

Everything that the training side and the serving side must agree on lives here,
so the two can never silently diverge.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "raw" / "creditcard.csv"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
LOG_DIR = ROOT / "logs"

DATA_URL = (
    "https://raw.githubusercontent.com/nsethi31/"
    "Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv"
)
# Expected shape of the ULB file, checked after download so a truncated or
# substituted file is caught before training.
EXPECTED_ROWS = 284_807
EXPECTED_FRAUDS = 492

SEED = 42

# ---- Feature contract -------------------------------------------------------
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
RAW_INPUT_FEATURES = ["Time", *PCA_FEATURES, "Amount"]
TARGET = "Class"
ID_COL = "transaction_id"

# Engineered model inputs (built by FeatureBuilder). Raw `Time` is NOT a model
# input: it is "seconds since the first transaction in the dump", which only
# encodes position in the file and would not exist in production.
MODEL_FEATURES = [*PCA_FEATURES, "log_amount", "hour_sin", "hour_cos"]

# ---- Split policy (strict time cut-offs, no shuffling) ----------------------
TRAIN_FRAC = 0.70   # first 70% of the timeline
VAL_FRAC = 0.15     # next 15%  -> early stopping, threshold tuning
# remaining 15%     -> untouched hold-out test

# ---- Business cost model (used for threshold selection) ---------------------
# A missed fraud (FN) costs the transaction amount plus a fixed chargeback fee.
# A false alarm (FP) costs an analyst review plus customer friction.
CHARGEBACK_FEE = 15.0     # EUR per missed fraud, on top of the amount
FP_REVIEW_COST = 5.0      # EUR per false alarm
TARGET_PRECISION = 0.80   # operating constraint for Recall@Precision

# ---- Serving ----------------------------------------------------------------
MODEL_VERSION = "fraud-lgbm-1.0.0"
MAX_BATCH = 1000
AMOUNT_MAX = 1_000_000.0  # hard schema limit; anything above is rejected
