"""Tiered Retention Action Policy: summary table for the slides.

Scores the validation (Oct 2011) and test (Nov 2011) snapshots with the demo
Random Forest, splits customers into three action tiers and records how many
customers fall in each tier and how many of them actually bought again.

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

HIGH, LOW = 0.80, 0.30  # top tier: p >= HIGH; skip tier: p < LOW
TIERS = [("Top", "Restock reminder (no discount)"), ("Middle", "Targeted incentive / offer"), ("Bottom", "Skip (save budget)")]


def assign_tier(p, high=HIGH, low=LOW):
    return np.where(p >= high, "Top", np.where(p >= low, "Middle", "Bottom"))


def main():
    tx = pd.read_pickle(HERE / "artifacts" / "clean_transactions.pkl")
    model = joblib.load(HERE / "artifacts" / "random_forest.joblib")
    out = {"high": HIGH, "low": LOW, "model": "Random Forest", "snapshots": {}}
    for snap in ("2011-10-01", "2011-11-01"):
        d = build_snapshot(tx, pd.Timestamp(snap))
        d["tier"] = assign_tier(model.predict_proba(d[config.FEATURES])[:, 1])
        rows = []
        for t, action in TIERS:
            g = d[d.tier == t]
            rows.append({"tier": t, "action": action, "customers": int(len(g)), "share": len(g) / len(d),
                         "actual_rate": float(g.label.mean()), "median_orders": float(g.frequency.median()),
                         "median_spend": float(g.monetary.median())})
        out["snapshots"][snap] = {"base_rate": float(d.label.mean()), "n": int(len(d)), "tiers": rows}
    path = HERE.parent / "results" / "tier_policy.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
