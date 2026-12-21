"""Fit the demo models once and save them for the Streamlit app.

Re-fits the selected Random Forest and the Logistic Regression with the
hyperparameters chosen on validation (results/tuning_results.csv), on the
seven training snapshots only, exactly as in the main pipeline. Also stores the
cleaned transactions so the app starts quickly.

    python app/train_demo_models.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from src import config  # noqa: E402
from src.data_loading import clean_transactions, find_data_file, load_raw  # noqa: E402
from src.features import build_dataset, split_xy  # noqa: E402
from src.models import build_pipeline  # noqa: E402

OUT = Path(__file__).resolve().parent / "artifacts"


def best_params(name: str) -> dict:
    t = pd.read_csv(ROOT / "results" / "tuning_results.csv")
    row = t[t["model"] == name].sort_values("val_ap", ascending=False, kind="stable").iloc[0]
    keys = {"Logistic Regression": ["C", "class_weight"],
            "Random Forest": ["n_estimators", "max_depth", "min_samples_leaf"]}[name]
    out = {}
    for k in keys:
        v = row[k]
        if pd.isna(v):
            v = None
        elif k in ("n_estimators", "max_depth", "min_samples_leaf"):
            v = int(v)
        out[f"clf__{k}"] = v
    return out


def main():
    OUT.mkdir(exist_ok=True)
    raw = load_raw(find_data_file())
    tx, _ = clean_transactions(raw)
    tx.to_pickle(OUT / "clean_transactions.pkl")
    ds = build_dataset(tx)
    X_tr, y_tr = split_xy(ds, "train")
    thresholds = pd.read_csv(ROOT / "results" / "metrics_val.csv").set_index("model")["threshold"]
    meta = {}
    for name in ("Random Forest", "Logistic Regression"):
        params = best_params(name)
        pipe = build_pipeline(name).set_params(**params).fit(X_tr, y_tr)
        joblib.dump(pipe, OUT / f"{name.replace(' ', '_').lower()}.joblib")
        meta[name] = {"params": params, "threshold": float(thresholds[name])}
        print(name, params, "threshold", round(float(thresholds[name]), 3))
    meta["features"] = config.FEATURES
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
