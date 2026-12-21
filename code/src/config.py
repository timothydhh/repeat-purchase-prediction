"""Central configuration.

Everything that defines the experimental design (snapshot dates, window
lengths, feature list, hyper-parameter grids, random seed) lives here so that
the design can be audited in one place and nothing is hard-coded elsewhere.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------
# Paths.  This file is project/code/src/config.py, so the project root is
# three levels up.  Results of real runs go to project/results, results of
# synthetic runs to project/results_synthetic (never mixed up).
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_SYNTHETIC_DIR = PROJECT_ROOT / "results_synthetic"

# Accepted file names inside DATA_DIR, in order of preference (CSV loads much
# faster than the original xlsx).
DATA_FILE_CANDIDATES = ("online_retail.csv", "Online Retail.xlsx")
DATA_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
SEED = 42

# --------------------------------------------------------------------------
# Raw schema (UCI Online Retail)
# --------------------------------------------------------------------------
RAW_COLUMNS = ["InvoiceNo", "StockCode", "Description", "Quantity",
               "InvoiceDate", "UnitPrice", "CustomerID", "Country"]

# StockCodes that are not products (postage, discounts, fees, ...).  Codes
# that contain no digit at all are dropped as well (see data_loading).
NON_PRODUCT_CODES = ("POST", "D", "M", "DOT", "BANK CHARGES", "CRUK", "S",
                     "AMAZONFEE", "B")

# --------------------------------------------------------------------------
# Snapshot design
# --------------------------------------------------------------------------
LOOKBACK_DAYS = 90      # features use transactions in [S - 90d, S)
HORIZON_DAYS = 30       # label uses transactions in [S, S + 30d)

TRAIN_SNAPSHOTS = tuple(pd.date_range("2011-03-01", "2011-09-01", freq="MS"))  # 7
VAL_SNAPSHOTS = (pd.Timestamp("2011-10-01"),)
TEST_SNAPSHOTS = (pd.Timestamp("2011-11-01"),)
SPLIT_OF_SNAPSHOT = {
    **{s: "train" for s in TRAIN_SNAPSHOTS},
    **{s: "val" for s in VAL_SNAPSHOTS},
    **{s: "test" for s in TEST_SNAPSHOTS},
}
ALL_SNAPSHOTS = tuple(sorted(SPLIT_OF_SNAPSHOT))

# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
# Order matters: preprocessing keeps this order, so coefficient vectors line
# up with FEATURES.
LOG_FEATURES = ["recency_days", "frequency", "monetary", "avg_order_value",
                "total_quantity", "n_unique_products"]   # skewed: log1p + scale
SCALE_ONLY_FEATURES = ["customer_age_days"]               # scale only
BINARY_FEATURES = ["is_uk"]                               # passed through
FEATURES = LOG_FEATURES + SCALE_ONLY_FEATURES + BINARY_FEATURES
LABEL = "label"

# --------------------------------------------------------------------------
# Models and (deliberately small) hyper-parameter grids.  Keys use the
# 'clf__' prefix because every estimator sits in a Pipeline step named 'clf'.
# --------------------------------------------------------------------------
MODEL_NAMES = ["Logistic Regression", "LDA", "Gaussian NB",
               "Decision Tree", "Random Forest"]
BASELINE_NAMES = ["Majority class", "Recency-only LR"]

PARAM_GRIDS = {
    "Logistic Regression": {"clf__C": [0.01, 0.1, 1.0, 10.0],
                            "clf__class_weight": [None, "balanced"]},
    "LDA": [{"clf__solver": ["svd"]},
            {"clf__solver": ["lsqr"], "clf__shrinkage": [None, "auto", 0.5]}],
    "Gaussian NB": {"clf__var_smoothing": [1e-9, 1e-6, 1e-4, 1e-2]},
    "Decision Tree": {"clf__max_depth": [3, 5, 8, 12],
                      "clf__min_samples_leaf": [10, 50, 100]},
    "Random Forest": {"clf__n_estimators": [200],
                      "clf__max_depth": [5, 10, None],
                      "clf__min_samples_leaf": [5, 20]},
}

# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
LIFT_FRACTION = 0.10             # Lift@10%
LIFT_TARGET = 1.20               # success criterion
N_BOOTSTRAP = 1000               # paired bootstrap for the AP difference
N_PERM_REPEATS = 10              # permutation importance repeats

# --------------------------------------------------------------------------
# PCA experiment
# --------------------------------------------------------------------------
PCA_COMPONENT_GRID = [2, 3, 4, 5, 6, 7]

# --------------------------------------------------------------------------
# Plot style
# --------------------------------------------------------------------------
FIG_DPI = 200
