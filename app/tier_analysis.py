"""Tiered retention summary for the slides (Loyal / Promising / Occasional).

Scores the Oct and Nov 2011 snapshots with the demo Random Forest, assigns the
three tiers used in the app and records size, actual repeat rate, typical
behaviour and how customers moved between tiers from Oct to Nov.

    python app/tier_analysis.py   # writes results/tier_policy.json
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
from src import config  # noqa: E402
from src.features import build_snapshot  # noqa: E402

HIGH, LOW = 0.80, 0.30
TIERS = [("Loyal", "Top tier", "Restock reminder"), ("Promising", "Middle tier", "Targeted offer"), ("Occasional", "Bottom tier", "Free nurture only")]
LEVEL = {"Loyal": 2, "Promising": 1, "Occasional": 0}


def assign(p):
    return np.select([p >= HIGH, p >= LOW], ["Loyal", "Promising"], "Occasional")


def orders_to_reach(model, feats, targets, max_k=6):
    out = np.full(len(feats), np.nan)
    f = feats["frequency"].clip(lower=1)
    for k in range(1, max_k + 1):
        X = feats.copy()
        X["frequency"] = f + k
        X["monetary"] = feats["monetary"] * (f + k) / f
        X["total_quantity"] = feats["total_quantity"] * (f + k) / f
        X["avg_order_value"] = X["monetary"] / X["frequency"]
        X["recency_days"] = np.minimum(feats["recency_days"], 7)
        p = model.predict_proba(X[config.FEATURES])[:, 1]
        out = np.where(np.isnan(out) & (p >= targets), k, out)
    return out


def main():
    tx = pd.read_pickle(HERE / "artifacts" / "clean_transactions.pkl")
    model = joblib.load(HERE / "artifacts" / "random_forest.joblib")
    snaps = {}
    for snap in ("2011-10-01", "2011-11-01"):
        d = build_snapshot(tx, pd.Timestamp(snap))
        d["p"] = model.predict_proba(d[config.FEATURES])[:, 1]
        d["tier"] = assign(d.p.to_numpy())
        snaps[snap] = d
    oct_, nov = snaps["2011-10-01"], snaps["2011-11-01"]
    nov["gap"] = orders_to_reach(model, nov[config.FEATURES], nov.tier.map({"Promising": HIGH, "Occasional": LOW}).fillna(np.inf).to_numpy())
    mv = oct_[["CustomerID", "tier"]].merge(nov[["CustomerID", "tier"]], on="CustomerID", how="left", suffixes=("_oct", "_nov"))
    lo, ln = mv.tier_oct.map(LEVEL), mv.tier_nov.map(LEVEL)
    mv["move"] = np.select([ln.isna(), ln > lo, ln == lo], ["stopped", "up", "stayed"], "down")
    rows = []
    for t, label, action in TIERS:
        g = nov[nov.tier == t]
        m = mv[mv.tier_oct == t]["move"].value_counts(normalize=True)
        rows.append({"tier": t, "label": label, "action": action, "customers": int(len(g)), "share": len(g) / len(nov),
                     "avg_likelihood": float(g.p.mean()), "actual_rate": float(g.label.mean()),
                     "median_orders": float(g.frequency.median()), "median_spend": float(g.monetary.median()),
                     "median_gap_orders": None if t == "Loyal" else float(np.nanmedian(g.gap)),
                     "quick_wins": None if t == "Loyal" else int((g.gap == 1).sum()),
                     "last_month": {k: float(m.get(k, 0)) for k in ("up", "stayed", "down", "stopped")}})
    out = {"high": HIGH, "low": LOW, "model": "Random Forest", "snapshot": "2011-11-01",
           "base_rate": float(nov.label.mean()), "n": int(len(nov)), "tiers": rows}
    (HERE.parent / "results" / "tier_policy.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
