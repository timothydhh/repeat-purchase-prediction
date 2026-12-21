"""Supplementary analyses that support the discussion in Chapter 4 of the report.

Everything here is computed *from the files the main pipeline has already
written* (predictions, metrics, tuning grid, snapshot table, PCA experiment),
so it can never influence model selection or the test evaluation.  It answers
questions the main tables leave open:

* how uncertain are the test AP and Lift@10% of every model, and can the
  models be told apart?                  (bootstrap_ci_test, bootstrap_pairs_test)
* how do the F1 thresholds tuned at the validation base rate behave at the
  higher test base rate?                 (operating_point_drift)
* how are repeat buyers spread over the score deciles of the selected
  Random Forest?                         (rf_deciles_test)
* how much do customers recur across snapshots, and how informative are
  recency and frequency on their own?    (diagnostics)
* compact helper tables quoted in the text (selected_hyperparameters,
  cleaning_summary, ap_relative_to_base, comparison_stats, per_snapshot_stats,
  age_drift, all_positive_f1, feature_importance_wide, pca_change, and copies
  of the PCA explained-variance table and summary).

Outputs go to ``<results>/extra_analysis/``.  Run it with
``python run_all.py`` (it is the last stage) or on an existing results folder
with ``python -m src.extra_analysis --results-dir ../results``.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config
from .evaluation import lift_at_k
from .utils import ensure_dir

# Models whose test scores are bootstrapped.  The majority-class baseline is
# left out: its scores are constant, so its AP is the base rate in every
# resample and its interval carries no information.
BOOT_MODELS = config.MODEL_NAMES + ["Recency-only LR"]
N_BOOT = 2000                      # more resamples than the 1000 of success_criteria.json
PAIRS = [("Random Forest", "Logistic Regression"), ("Random Forest", "LDA"),
         ("Random Forest", "Gaussian NB"), ("Random Forest", "Decision Tree"),
         ("Random Forest", "Recency-only LR"), ("Logistic Regression", "Recency-only LR")]
RECENCY_BANDS = [0, 15, 30, 60, 91]   # days; [0,15), [15,30), [30,60), [60,91)
SHORT_NAMES = {"Logistic Regression": "lr", "LDA": "lda", "Gaussian NB": "gnb",
               "Decision Tree": "dt", "Random Forest": "rf"}


# --------------------------------------------------------------------------
# Bootstrap of test AP and Lift@10%
# --------------------------------------------------------------------------
def bootstrap_tables(pred: pd.DataFrame, n_boot: int = N_BOOT, seed: int = config.SEED):
    """Per-model 95% percentile intervals and paired AP differences on the test rows.

    All models are evaluated on the *same* resampled index sets, so the paired
    differences account for the strong correlation between the models' scores.
    Lift@10% uses the same tie-aware definition as the main metrics table.
    """
    y = pred[config.LABEL].to_numpy()
    n = len(y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (n_boot, n))           # one (n_boot x n) draw, shared by all models
    scores = {m: pred[f"score_{m}"].to_numpy() for m in BOOT_MODELS}
    ap = {m: np.array([average_precision_score(y[i], scores[m][i]) for i in idx]) for m in BOOT_MODELS}
    lift = {m: np.array([lift_at_k(y[i], scores[m][i]) for i in idx]) for m in BOOT_MODELS}

    ci = pd.DataFrame([{
        "model": m,
        "ap": average_precision_score(y, scores[m]),
        "ap_ci_low": np.percentile(ap[m], 2.5), "ap_ci_high": np.percentile(ap[m], 97.5),
        "lift10": lift_at_k(y, scores[m]),
        "lift_ci_low": np.percentile(lift[m], 2.5), "lift_ci_high": np.percentile(lift[m], 97.5),
    } for m in BOOT_MODELS])

    rows = []
    for a, b in PAIRS:
        d = ap[a] - ap[b]
        rows.append({"pair": f"{a} vs {b}", "mean_diff": d.mean(),
                     "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5),
                     "share_positive": (d > 0).mean()})
    return ci, pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Operating points and deciles
# --------------------------------------------------------------------------
def operating_point_drift(metrics_val: pd.DataFrame, metrics_test: pd.DataFrame) -> pd.DataFrame:
    """Share of customers flagged and precision / base rate at the fixed validation threshold.

    Precision divided by the base rate is the lift of the flagged group; it is
    comparable across splits with different base rates, absolute precision is not.
    """
    rows = []
    for split, table in (("val", metrics_val.set_index("model")),
                         ("test", metrics_test.set_index("model"))):
        for model, r in table.iterrows():
            rows.append({"model": model, "split": split,
                         "flagged_share": (r.tp + r.fp) / r.n,
                         "precision_over_base": r.precision / r.base_rate if r.base_rate else 0})
    wide = pd.DataFrame(rows).pivot(index="model", columns="split",
                                    values=["flagged_share", "precision_over_base"])
    wide.columns = [f"{metric}_{split}" for metric, split in wide.columns]
    return wide.reset_index()


def score_deciles(y: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    """Hit rate, lift and cumulative capture per score decile (D1 = highest scores)."""
    order = np.argsort(-scores, kind="stable")
    deciles = np.array_split(order, 10)
    return pd.DataFrame([{
        "decile": f"D{i + 1}", "n": len(g), "positives": int(y[g].sum()),
        "hit_rate": y[g].mean(), "lift": y[g].mean() / y.mean(),
        "cum_capture": y[np.concatenate(deciles[:i + 1])].sum() / y.sum(),
    } for i, g in enumerate(deciles)])


# --------------------------------------------------------------------------
# Data diagnostics
# --------------------------------------------------------------------------
def diagnostics(ds: pd.DataFrame) -> dict:
    """Customer overlap between splits and univariate signal of recency / frequency."""
    tr, va, te = (ds[ds["split"] == s] for s in ("train", "val", "test"))
    per_customer = tr.groupby("CustomerID").size()
    res = {
        "train_rows": len(tr),
        "train_distinct_customers": int(tr["CustomerID"].nunique()),
        "train_mean_rows_per_customer": float(per_customer.mean()),
        "train_share_customers_multi_snapshot": float((per_customer > 1).mean()),
        "test_customers_in_train": float(te["CustomerID"].isin(tr["CustomerID"]).mean()),
        "test_customers_in_val": float(te["CustomerID"].isin(va["CustomerID"]).mean()),
        "val_customers_in_train": float(va["CustomerID"].isin(tr["CustomerID"]).mean()),
        "test_new_customers": int((~te["CustomerID"].isin(tr["CustomerID"])
                                   & ~te["CustomerID"].isin(va["CustomerID"])).sum()),
    }
    splits = (("train", tr), ("val", va), ("test", te))
    for name, d in splits:
        pos, neg = d[d[config.LABEL] == 1], d[d[config.LABEL] == 0]
        # Recency is negated so that AUC > 0.5 means "more recent -> more likely to return".
        res[f"recency_univariate_auc_{name}"] = float(roc_auc_score(d[config.LABEL], -d["recency_days"]))
        res[f"frequency_univariate_auc_{name}"] = float(roc_auc_score(d[config.LABEL], d["frequency"]))
        res[f"positive_rate_{name}"] = float(d[config.LABEL].mean())
        res[f"median_recency_pos_{name}"] = float(pos["recency_days"].median())
        res[f"median_recency_neg_{name}"] = float(neg["recency_days"].median())
        res[f"median_frequency_pos_{name}"] = float(pos["frequency"].median())
        res[f"median_frequency_neg_{name}"] = float(neg["frequency"].median())
    for name, d in splits:
        bands = d.groupby(pd.cut(d["recency_days"], RECENCY_BANDS, right=False), observed=True)
        for band, rate in bands[config.LABEL].mean().items():
            res[f"recency_band_{name}_{band.left}_{band.right}_rate"] = float(rate)
    return res


def per_snapshot_stats(ds: pd.DataFrame) -> pd.DataFrame:
    """Rows, base rate, tenure and recency per snapshot (shows the drift over time)."""
    a = ds.groupby("snapshot").agg(rows=(config.LABEL, "size"), base_rate=(config.LABEL, "mean"),
                                   age_max=("customer_age_days", "max"),
                                   age_median=("customer_age_days", "median"),
                                   recency_median=("recency_days", "median")).reset_index()
    a["snapshot_key"] = "S" + a["snapshot"].str.replace("-", "")
    return a[["snapshot_key", "snapshot", "rows", "base_rate", "age_max", "age_median", "recency_median"]]


def age_drift(ds: pd.DataFrame) -> dict:
    """customer_age_days grows with calendar time, so test values exceed anything seen in training."""
    tr_max = ds.loc[ds["split"] == "train", "customer_age_days"].max()
    te = ds[ds["split"] == "test"]
    return {"train_age_max": float(tr_max),
            "val_age_max": float(ds.loc[ds["split"] == "val", "customer_age_days"].max()),
            "test_age_max": float(te["customer_age_days"].max()),
            "test_share_age_above_train_max": float((te["customer_age_days"] > tr_max).mean())}


# --------------------------------------------------------------------------
# Helper tables quoted in the report
# --------------------------------------------------------------------------
def selected_hyperparameters(tuning: pd.DataFrame) -> pd.DataFrame:
    """Chosen grid point per model plus how much validation AP varies across the grid."""
    rows = []
    for model, g in tuning.groupby("model", sort=False):
        best = g.loc[g["val_ap"].idxmax()]
        parts = []
        for col in ["C", "class_weight", "solver", "shrinkage", "var_smoothing",
                    "max_depth", "min_samples_leaf", "n_estimators"]:
            if col not in g.columns:
                continue
            v = best[col]
            if pd.isna(v):
                # NaN means either "not a parameter of this model" or the value None;
                # write None explicitly where None is a real grid value.
                if ((col == "max_depth" and model == "Random Forest")
                        or (col == "class_weight" and model in ("Logistic Regression", "Recency-only LR"))
                        or (col == "shrinkage" and model == "LDA")):
                    parts.append(f"{col}=None")
                continue
            if col in ("max_depth", "min_samples_leaf", "n_estimators"):
                v = int(v)
            parts.append(f"{col}={v}")
        rows.append({"model": model, "selected": ", ".join(parts), "n_configs": len(g),
                     "best_val_ap": g["val_ap"].max(), "worst_val_ap": g["val_ap"].min(),
                     "spread": g["val_ap"].max() - g["val_ap"].min(),
                     "n_tied_at_best": int(np.isclose(g["val_ap"], g["val_ap"].max(), atol=1e-12).sum())})
    return pd.DataFrame(rows)


def cleaning_summary(clean_log: dict) -> pd.DataFrame:
    """Rows removed per cleaning step as shares of the raw and of the previous row count."""
    raw = clean_log["rows_raw"]
    prev, rows = raw, []
    for s in clean_log["steps"]:
        rows.append({"step": s["step"], "rows_after": s["rows_after"], "rows_removed": s["rows_removed"],
                     "share_of_raw_removed": s["rows_removed"] / raw,
                     "share_of_previous_removed": s["rows_removed"] / prev})
        prev = s["rows_after"]
    removed = raw - clean_log["rows_clean"]
    rows.append({"step": "total", "rows_after": clean_log["rows_clean"], "rows_removed": removed,
                 "share_of_raw_removed": removed / raw, "share_of_previous_removed": removed / raw})
    return pd.DataFrame(rows)


def ap_relative_to_base(metrics_val: pd.DataFrame, metrics_test: pd.DataFrame) -> pd.DataFrame:
    """AP minus and divided by the base rate: AP alone is not comparable across months."""
    v, t = metrics_val.set_index("model"), metrics_test.set_index("model")
    d = pd.DataFrame({"val_ap": v["average_precision"], "test_ap": t["average_precision"],
                      "val_base_rate": v["base_rate"], "test_base_rate": t["base_rate"]})
    d["ap_minus_base_val"] = d["val_ap"] - d["val_base_rate"]
    d["ap_minus_base_test"] = d["test_ap"] - d["test_base_rate"]
    d["ap_over_base_val"] = d["val_ap"] / d["val_base_rate"]
    d["ap_over_base_test"] = d["test_ap"] / d["test_base_rate"]
    five = t.loc[config.MODEL_NAMES, "average_precision"]
    d["test_ap_range"] = five.max() - five.min()
    return d.reset_index()


def comparison_stats(metrics_val: pd.DataFrame, metrics_test: pd.DataFrame, n_boot: int) -> dict:
    """Spread of test AP across the five models and the attainable Lift@10% ceiling."""
    v, t = metrics_val.set_index("model"), metrics_test.set_index("model")
    ap = t.loc[config.MODEL_NAMES, "average_precision"]
    # With a base rate above 10%, a perfect ranking fills the top decile with
    # positives only, so the largest possible Lift@10% is 1 / base rate.
    return {
        "test_ap_min": ap.min(), "test_ap_max": ap.max(), "test_ap_range": ap.max() - ap.min(),
        "test_ap_top4_range": ap.drop("Decision Tree").max() - ap.drop("Decision Tree").min(),
        "rf_minus_lr_test_ap": ap["Random Forest"] - ap["Logistic Regression"],
        "rf_minus_lr_val_ap": float(v.loc["Random Forest", "average_precision"]
                                    - v.loc["Logistic Regression", "average_precision"]),
        "fp_share_rf": float(t.loc["Random Forest", "fp"] / t.loc["Random Forest", "n"]),
        "max_lift10_val": float(min(1 / config.LIFT_FRACTION, 1 / v["base_rate"].iloc[0])),
        "max_lift10_test": float(min(1 / config.LIFT_FRACTION, 1 / t["base_rate"].iloc[0])),
        "bootstrap_n": n_boot,
    }


def all_positive_f1(ds: pd.DataFrame) -> pd.DataFrame:
    """F1 of the trivial 'everyone buys again' rule, 2b / (1 + b), as a reference for F1."""
    rows = []
    for split in ("val", "test"):
        b = ds.loc[ds["split"] == split, config.LABEL].mean()
        rows.append({"split": split, "base_rate": b, "f1_all_positive": 2 * b / (1 + b)})
    return pd.DataFrame(rows)


def feature_importance_wide(imp: pd.DataFrame) -> pd.DataFrame:
    """feature_importance.csv reshaped to one row per feature, one column block per model."""
    wide = None
    for model, short in SHORT_NAMES.items():
        g = imp[imp["model"] == model].set_index("feature")[
            ["native_importance", "perm_importance_mean", "perm_importance_std"]]
        g.columns = [f"{short}_native", f"{short}_perm", f"{short}_perm_std"]
        wide = g if wide is None else wide.join(g)
    return wide.reset_index()


def pca_change(comparison: pd.DataFrame) -> pd.DataFrame:
    """Test AP and Lift@10% with original features vs the PCA variant, per model."""
    orig = comparison[comparison["variant"] == "original features"].set_index("model")
    pca = comparison[comparison["variant"] != "original features"].set_index("model")
    out = pd.DataFrame({"original_ap": orig["average_precision"], "pca_ap": pca["average_precision"]})
    out["change"] = out["pca_ap"] - out["original_ap"]
    out["k"] = pca["n_components"]
    out["original_lift"] = orig["lift_at_10pct"]
    out["pca_lift"] = pca["lift_at_10pct"]
    return out.loc[config.MODEL_NAMES].reset_index(names="model")


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def run_extra_analysis(results_dir: Path | str, logger=None) -> Path:
    """Read the main outputs in `results_dir` and write `results_dir/extra_analysis/`."""
    r = Path(results_dir)
    out = ensure_dir(r / "extra_analysis")
    pred = pd.read_csv(r / "predictions_test.csv")
    m_val, m_test = pd.read_csv(r / "metrics_val.csv"), pd.read_csv(r / "metrics_test.csv")
    ds = pd.read_csv(r / "snapshot_dataset.csv")
    clean_log = json.loads((r / "cleaning_log.json").read_text(encoding="utf-8"))

    def dump(obj, name):
        (out / name).write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")

    ci, pairs = bootstrap_tables(pred)
    ci.to_csv(out / "bootstrap_ci_test.csv", index=False)
    pairs.to_csv(out / "bootstrap_pairs_test.csv", index=False)
    operating_point_drift(m_val, m_test).to_csv(out / "operating_point_drift.csv", index=False)
    score_deciles(pred[config.LABEL].to_numpy(), pred["score_Random Forest"].to_numpy()) \
        .to_csv(out / "rf_deciles_test.csv", index=False)
    dump(diagnostics(ds), "diagnostics.json")

    selected_hyperparameters(pd.read_csv(r / "tuning_results.csv")) \
        .to_csv(out / "selected_hyperparameters.csv", index=False)
    cleaning_summary(clean_log).to_csv(out / "cleaning_summary.csv", index=False)
    ap_relative_to_base(m_val, m_test).to_csv(out / "ap_relative_to_base.csv", index=False)
    dump(comparison_stats(m_val, m_test, N_BOOT), "comparison_stats.json")
    per_snapshot_stats(ds).to_csv(out / "per_snapshot_stats.csv", index=False)
    dump(age_drift(ds), "age_drift.json")
    all_positive_f1(ds).to_csv(out / "all_positive_f1.csv", index=False)
    feature_importance_wide(pd.read_csv(r / "feature_importance.csv")) \
        .to_csv(out / "feature_importance_wide.csv", index=False)

    pca_dir = r / "pca_experiment"
    if (pca_dir / "metrics_test_pca_vs_original.csv").exists():   # absent with --skip-pca
        pca_change(pd.read_csv(pca_dir / "metrics_test_pca_vs_original.csv")) \
            .to_csv(out / "pca_change.csv", index=False)
        shutil.copy(pca_dir / "explained_variance.csv", out / "pca_explained_variance.csv")
        shutil.copy(pca_dir / "summary.json", out / "pca_summary.json")
    if logger:
        logger.info("Supplementary analysis written to %s", out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Supplementary analyses on an existing results folder.")
    p.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    run_extra_analysis(p.parse_args().results_dir)
