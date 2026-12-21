"""All figures of the project (200 dpi, one consistent style).

Every function takes plain data (DataFrames / arrays), draws one figure,
saves it when `path` is given and returns the matplotlib Figure so the
notebook can also display it inline.
"""
from __future__ import annotations

from pathlib import Path

import sys

import matplotlib

if "ipykernel" not in sys.modules:      # headless backend for scripts; keep inline backend in notebooks
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import average_precision_score, precision_recall_curve

from . import config
from .evaluation import gain_curve

# --------------------------------------------------------------------------
# Style: colour-blind friendly palette (Okabe-Ito), fixed colour per model
# --------------------------------------------------------------------------
MODEL_COLORS = {
    "Logistic Regression": "#0072B2", "LDA": "#56B4E9", "Gaussian NB": "#009E73",
    "Decision Tree": "#E69F00", "Random Forest": "#D55E00",
    "Majority class": "#7F7F7F", "Recency-only LR": "#CC79A7",
}
SPLIT_COLORS = {"train": "#4C78A8", "val": "#F58518", "test": "#E45756"}
CLASS_COLORS = {0: "#4C78A8", 1: "#E45756"}
BASELINES = ["Majority class", "Recency-only LR"]


def set_style() -> None:
    """Apply the shared matplotlib / seaborn style."""
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": config.FIG_DPI, "savefig.bbox": "tight",
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 11,
        "legend.fontsize": 9, "legend.frameon": True, "axes.spines.top": False,
        "axes.spines.right": False,
    })


set_style()


def _finish(fig: plt.Figure, path: Path | str | None) -> plt.Figure:
    """Save (200 dpi) if a path is given; close the figure only when saved."""
    fig.tight_layout()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=config.FIG_DPI)
        plt.close(fig)
    return fig


def _style_of(name: str) -> dict:
    """Line style: baselines dashed, models solid."""
    return {"color": MODEL_COLORS[name], "linestyle": "--" if name in BASELINES else "-",
            "linewidth": 2.0 if name not in BASELINES else 1.6}


# --------------------------------------------------------------------------
# 1. Class balance per snapshot
# --------------------------------------------------------------------------
def plot_class_balance(summary: pd.DataFrame, path=None) -> plt.Figure:
    """Base rate and number of eligible customers for each monthly snapshot."""
    s = summary.copy()
    s["label"] = pd.to_datetime(s["snapshot"]).dt.strftime("%b %Y")
    colors = [SPLIT_COLORS[x] for x in s["split"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    axes[0].bar(s["label"], 100 * s["base_rate"], color=colors)
    for i, v in enumerate(100 * s["base_rate"]):
        axes[0].text(i, v + 0.6, f"{v:.1f}", ha="center", fontsize=9)
    axes[0].set_ylabel("Repeat buyers in next 30 days (% of eligible)")
    axes[0].set_title("Class balance (base rate) by snapshot")
    axes[0].set_ylim(0, max(100 * s["base_rate"].max() * 1.18, 5))

    axes[1].bar(s["label"], s["eligible_customers"], color=colors)
    for i, v in enumerate(s["eligible_customers"]):
        axes[1].text(i, v * 1.01, f"{int(v):,}", ha="center", fontsize=9)
    axes[1].set_ylabel("Eligible customers")
    axes[1].set_title("Eligible customers by snapshot")
    axes[1].set_ylim(0, s["eligible_customers"].max() * 1.15)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in SPLIT_COLORS.values()]
    axes[1].legend(handles, ["train", "validation", "test"], title="Split", loc="lower right")
    for ax in axes:
        ax.set_xlabel("Snapshot date S")
        ax.tick_params(axis="x", rotation=45)
    return _finish(fig, path)


# --------------------------------------------------------------------------
# 2. Feature distributions (training snapshots)
# --------------------------------------------------------------------------
_LABELS = {0: "No repeat purchase", 1: "Repeat purchase"}


def plot_feature_distributions(train: pd.DataFrame, path=None) -> plt.Figure:
    """Histograms of each feature by class (log x-axis for the skewed ones)."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, feat in zip(axes.ravel(), config.FEATURES):
        if feat == "is_uk":
            share = train.groupby(config.LABEL)[feat].mean() * 100
            ax.bar([_LABELS[i] for i in share.index], share.values,
                   color=[CLASS_COLORS[i] for i in share.index])
            for i, v in enumerate(share.values):
                ax.text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=9)
            ax.set_ylabel("% UK customers")
            ax.set_ylim(0, 105)
            ax.set_title("is_uk")
            ax.tick_params(axis="x", labelsize=8)
            continue
        log_x = feat in config.LOG_FEATURES
        for cls in (0, 1):
            ax.hist(np.log10(train.loc[train[config.LABEL] == cls, feat].clip(lower=1e-3))
                    if log_x else train.loc[train[config.LABEL] == cls, feat],
                    bins=40, density=True, histtype="stepfilled", alpha=0.45,
                    color=CLASS_COLORS[cls], label=_LABELS[cls])
        ax.set_xlabel(f"log10({feat})" if log_x else feat)
        ax.set_ylabel("Density")
        ax.set_title(feat)
    axes[0, 0].legend(loc="upper right")
    fig.suptitle("Feature distributions by outcome (training snapshots)", fontweight="bold", y=1.0)
    return _finish(fig, path)


# --------------------------------------------------------------------------
# 3. Precision-recall curves
# --------------------------------------------------------------------------
def plot_pr_curves(y_true, scores: dict, base_rate: float, split_name: str = "test",
                   path=None) -> plt.Figure:
    """PR curves of all models on one split; AP in the legend."""
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for name, s in scores.items():
        if name == "Majority class":
            continue                                       # constant scores: shown as base rate
        prec, rec, _ = precision_recall_curve(y_true, s)
        ap = average_precision_score(y_true, s)
        ax.plot(rec, prec, label=f"{name} (AP = {ap:.3f})", **_style_of(name))
    ax.axhline(base_rate, color=MODEL_COLORS["Majority class"], linestyle=":", linewidth=1.6,
               label=f"Majority class / chance (AP = {base_rate:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Precision-recall curves ({split_name} snapshot)")
    ax.legend(loc="lower left")
    return _finish(fig, path)


# --------------------------------------------------------------------------
# 4. Lift and cumulative gain
# --------------------------------------------------------------------------
def plot_lift_gain(y_true, scores: dict, split_name: str = "test", path=None) -> plt.Figure:
    """Cumulative gain (left) and cumulative lift (right) on one split."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for name, s in scores.items():
        if name == "Majority class":
            continue
        gc = gain_curve(y_true, s)
        axes[0].plot(gc["fraction"], gc["gain"], label=name, **_style_of(name))
        keep = gc["fraction"] >= 0.02                      # very small groups are too noisy
        axes[1].plot(gc.loc[keep, "fraction"], gc.loc[keep, "lift"], label=name, **_style_of(name))
    axes[0].plot([0, 1], [0, 1], color="#7F7F7F", linestyle=":", label="Random / majority class")
    axes[0].set_xlabel("Fraction of customers contacted (highest score first)")
    axes[0].set_ylabel("Fraction of repeat buyers captured")
    axes[0].set_title(f"Cumulative gain ({split_name})")
    axes[0].legend(loc="lower right")

    axes[1].axhline(1.0, color="#7F7F7F", linestyle=":", label="Random / majority class")
    axes[1].axhline(config.LIFT_TARGET, color="black", linestyle="-.", linewidth=1,
                    label=f"Target lift {config.LIFT_TARGET:.2f}")
    for ax in axes:
        ax.axvline(config.LIFT_FRACTION, color="#BBBBBB", linewidth=1)
    axes[1].set_xlabel("Fraction of customers contacted (highest score first)")
    axes[1].set_ylabel("Cumulative lift")
    axes[1].set_title(f"Lift curve ({split_name}); grey line = top 10%")
    axes[1].legend(loc="upper right")
    return _finish(fig, path)


# --------------------------------------------------------------------------
# 5. Confusion matrices
# --------------------------------------------------------------------------
def plot_confusion_matrices(metrics: pd.DataFrame, split_name: str = "test", path=None) -> plt.Figure:
    """One confusion matrix per model/baseline at its validation-tuned threshold."""
    n = len(metrics)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.1 * ncols, 3.9 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (_, r) in zip(axes, metrics.iterrows()):
        cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]], dtype=float)
        pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        annot = np.array([[f"{int(cm[i, j]):,}\n({100 * pct[i, j]:.0f}%)" for j in range(2)]
                          for i in range(2)])
        sns.heatmap(pct, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=ax,
                    xticklabels=["No repeat", "Repeat"], yticklabels=["No repeat", "Repeat"],
                    linewidths=1, linecolor="white")
        ax.set_title(f"{r['model']}\nthreshold {r['threshold']:.2f}", fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(f"Confusion matrices on {split_name} snapshot (cell % = share of actual class)",
                 fontweight="bold", y=1.0)
    return _finish(fig, path)


# --------------------------------------------------------------------------
# 6. Feature importance
# --------------------------------------------------------------------------
def plot_feature_importance(imp: pd.DataFrame, best_model: str, path=None) -> plt.Figure:
    """Permutation importance (validation AP drop) per model + native importance of the best."""
    order = (imp.groupby("feature")["perm_importance_mean"].mean()
             .sort_values(ascending=True).index.tolist())
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    axes = axes.ravel()
    for ax, name in zip(axes, config.MODEL_NAMES):
        d = imp[imp["model"] == name].set_index("feature").loc[order]
        ax.barh(d.index, d["perm_importance_mean"], xerr=d["perm_importance_std"],
                color=MODEL_COLORS[name], alpha=0.9, capsize=2)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(name + (" (best)" if name == best_model else ""))
        ax.set_xlabel("Drop in validation AP when shuffled")
    d = imp[imp["model"] == best_model].set_index("feature").loc[order]
    ax = axes[5]
    if d["native_importance"].notna().all():
        ax.barh(d.index, d["native_importance"], color=MODEL_COLORS[best_model], alpha=0.9)
        ax.set_title(f"{best_model}: native importance")
        ax.set_xlabel("Share of total (|coef| or impurity)")
    else:
        ax.text(0.5, 0.5, f"{best_model} has no native\nfeature importance",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    fig.suptitle("Feature importance", fontweight="bold", y=1.0)
    return _finish(fig, path)


# --------------------------------------------------------------------------
# 7. Model comparison
# --------------------------------------------------------------------------
def plot_model_comparison(metrics_val: pd.DataFrame, metrics_test: pd.DataFrame, path=None) -> plt.Figure:
    """Bar charts: AP (validation vs test), Lift@10% and F1 on test."""
    names = list(metrics_test["model"])
    v = metrics_val.set_index("model").loc[names]
    t = metrics_test.set_index("model").loc[names]
    y = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)

    h = 0.38
    axes[0].barh(y - h / 2, v["average_precision"], h, color=[MODEL_COLORS[n] for n in names],
                 alpha=0.45, label="validation")
    axes[0].barh(y + h / 2, t["average_precision"], h, color=[MODEL_COLORS[n] for n in names],
                 label="test")
    for i, n in enumerate(names):
        axes[0].text(t.loc[n, "average_precision"] + 0.004, i + h / 2, f"{t.loc[n, 'average_precision']:.3f}",
                     va="center", fontsize=8)
    axes[0].axvline(t.loc["Recency-only LR", "average_precision"], color=MODEL_COLORS["Recency-only LR"],
                    linestyle="--", linewidth=1.2)
    axes[0].set_title("Average precision (light = validation)")
    axes[0].set_xlabel("AP")

    axes[1].barh(y, t["lift_at_10pct"], 0.6, color=[MODEL_COLORS[n] for n in names])
    for i, n in enumerate(names):
        axes[1].text(t.loc[n, "lift_at_10pct"] + 0.01, i, f"{t.loc[n, 'lift_at_10pct']:.2f}",
                     va="center", fontsize=8)
    axes[1].axvline(config.LIFT_TARGET, color="black", linestyle="-.", linewidth=1,
                    label=f"target {config.LIFT_TARGET:.2f}")
    axes[1].set_title("Lift@10% (test)")
    axes[1].set_xlabel("Lift")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14))

    axes[2].barh(y, t["f1"], 0.6, color=[MODEL_COLORS[n] for n in names])
    for i, n in enumerate(names):
        axes[2].text(t.loc[n, "f1"] + 0.005, i, f"{t.loc[n, 'f1']:.3f}", va="center", fontsize=8)
    axes[2].set_title("F1 at validation threshold (test)")
    axes[2].set_xlabel("F1")

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names)
    axes[0].invert_yaxis()
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.suptitle("Model comparison (dashed pink line = recency-only baseline AP)", fontweight="bold", y=1.0)
    return _finish(fig, path)
