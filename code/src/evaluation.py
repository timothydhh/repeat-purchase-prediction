"""Evaluation and interpretation (KDD step 5): metrics, lift, importance, criteria."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

from . import config
from .models import FittedModel, predict_scores


# --------------------------------------------------------------------------
# Ranking metrics
# --------------------------------------------------------------------------
def lift_at_k(y_true, scores, fraction: float = config.LIFT_FRACTION) -> float:
    """Lift of the top `fraction` of customers ranked by score.

    Lift = precision in the top-k group / overall base rate.  When several
    customers share the cut-off score (e.g. constant baseline scores) the
    tied block contributes its *expected* number of positives, so the result
    does not depend on row order.
    """
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    n = len(y)
    k = max(1, int(np.ceil(fraction * n)))
    base_rate = y.mean()
    if base_rate == 0:
        return float("nan")
    order = np.argsort(-s, kind="stable")
    cutoff = s[order[k - 1]]
    above = s > cutoff
    tied = s == cutoff
    positives = y[above].sum() + (k - above.sum()) * y[tied].mean()
    return float(positives / k / base_rate)


def gain_curve(y_true, scores) -> pd.DataFrame:
    """Cumulative gain and lift when contacting customers in score order.

    Returns one row per customer rank with the fraction contacted, the share of
    all positives captured (gain) and cumulative lift.
    """
    y = np.asarray(y_true, dtype=float)
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    cum_pos = np.cumsum(y[order])
    n = len(y)
    frac = np.arange(1, n + 1) / n
    gain = cum_pos / y.sum()
    lift = (cum_pos / np.arange(1, n + 1)) / y.mean()
    return pd.DataFrame({"fraction": frac, "gain": gain, "lift": lift})


# --------------------------------------------------------------------------
# Metric table
# --------------------------------------------------------------------------
def compute_metrics(y_true, scores, threshold: float) -> dict:
    """All contract metrics for one model on one split."""
    y = np.asarray(y_true)
    pred = (np.asarray(scores) >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    try:
        auc = roc_auc_score(y, scores)
    except ValueError:                                   # single class in y
        auc = float("nan")
    return {
        "n": int(len(y)), "base_rate": float(y.mean()),
        "average_precision": float(average_precision_score(y, scores)),
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "lift_at_10pct": lift_at_k(y, scores),
        "roc_auc": float(auc), "threshold": float(threshold),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def evaluate_models(fitted: dict[str, FittedModel], X, y) -> tuple[pd.DataFrame, dict]:
    """Metrics for every fitted model (thresholds fixed on validation).

    Returns (metrics table, {model: score vector}).
    """
    rows, scores = [], {}
    for name, fm in fitted.items():
        s = predict_scores(fm.estimator, X)
        scores[name] = s
        rows.append({"model": name, "type": fm.kind, **compute_metrics(y, s, fm.threshold)})
    return pd.DataFrame(rows), scores


# --------------------------------------------------------------------------
# Uncertainty: paired bootstrap of the AP difference
# --------------------------------------------------------------------------
def bootstrap_ap_difference(y, scores_a, scores_b, n_boot: int = config.N_BOOTSTRAP,
                            seed: int = config.SEED) -> dict:
    """95% percentile interval for AP(a) - AP(b), resampling test rows jointly."""
    rng = np.random.default_rng(seed)
    y, a, b = np.asarray(y), np.asarray(scores_a), np.asarray(scores_b)
    n, diffs = len(y), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].sum() == 0:
            continue
        diffs.append(average_precision_score(y[idx], a[idx]) - average_precision_score(y[idx], b[idx]))
    diffs = np.array(diffs)
    return {"mean_diff": float(diffs.mean()), "ci95_low": float(np.percentile(diffs, 2.5)),
            "ci95_high": float(np.percentile(diffs, 97.5)), "n_boot": int(len(diffs)),
            "share_positive": float((diffs > 0).mean())}


# --------------------------------------------------------------------------
# Feature importance
# --------------------------------------------------------------------------
def native_importance(estimator) -> np.ndarray | None:
    """Model-specific importance on the preprocessed feature scale (or None).

    Linear models: |coefficient| of the standardised features; trees: impurity
    importance.  Gaussian NB has no such notion.
    """
    clf = estimator.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        return np.asarray(clf.feature_importances_, dtype=float)
    if hasattr(clf, "coef_"):
        return np.abs(np.ravel(clf.coef_)).astype(float)
    return None


def importance_table(fitted: dict[str, FittedModel], X_val, y_val) -> pd.DataFrame:
    """Native and permutation importance for the five models.

    Permutation importance = mean drop in validation AP when one feature is
    shuffled (computed on the raw features through the whole pipeline, so it
    is comparable across models).  Validation data is used, not test data.
    """
    rows = []
    for name in config.MODEL_NAMES:
        est = fitted[name].estimator
        native = native_importance(est)
        if native is not None:
            native = native / native.sum()                # share of total
        perm = permutation_importance(est, X_val, y_val, scoring="average_precision",
                                      n_repeats=config.N_PERM_REPEATS,
                                      random_state=config.SEED)
        for i, feat in enumerate(config.FEATURES):
            rows.append({
                "model": name, "feature": feat,
                "native_importance": float(native[i]) if native is not None else np.nan,
                "perm_importance_mean": float(perm.importances_mean[i]),
                "perm_importance_std": float(perm.importances_std[i]),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Success criteria
# --------------------------------------------------------------------------
def success_criteria(best: str, test_metrics: pd.DataFrame, boot: dict) -> dict:
    """Evaluate the two criteria of the proposal and report unmet ones honestly."""
    m = test_metrics.set_index("model")
    best_ap, base_ap = float(m.loc[best, "average_precision"]), float(m.loc["Recency-only LR", "average_precision"])
    best_lift = float(m.loc[best, "lift_at_10pct"])
    crit = [
        {"name": "best model test AP > recency-only baseline test AP",
         "value": best_ap, "threshold": base_ap, "met": bool(best_ap > base_ap)},
        {"name": "best model test Lift@10% >= 1.20",
         "value": best_lift, "threshold": config.LIFT_TARGET, "met": bool(best_lift >= config.LIFT_TARGET)},
    ]
    best_test_ap_model = str(m.loc[config.MODEL_NAMES, "average_precision"].idxmax())
    return {
        "best_model_selected_on_validation_AP": best,
        "criteria": crit,
        "all_met": bool(all(c["met"] for c in crit)),
        "unmet": [c["name"] for c in crit if not c["met"]],
        "test_ap_gain_over_recency_baseline": best_ap - base_ap,
        "paired_bootstrap_ap_difference_vs_recency": boot,
        "model_with_highest_test_ap_for_reference": best_test_ap_model,
        "note": ("The best model is chosen on validation AP only. 'model_with_highest_test_ap_for_reference' "
                 "is informational and must not be used for selection."),
    }
