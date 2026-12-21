"""Optional PCA experiment, reported separately from the main results.

Question: does projecting the standardised features onto k principal components
help the five models?  Protocol (same discipline as the main experiment):

* PCA is a pipeline step, so it is fitted on the training rows only;
* each model keeps the hyper-parameters selected in the main experiment;
* the number of components k is chosen on validation AP, the F1 threshold on
  validation predictions, and the test snapshot is scored once;
* results are written to ``<results>/pca_experiment/`` and never mix with the
  main ``metrics_*.csv`` files.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score

from . import config
from .evaluation import compute_metrics
from .models import (FittedModel, choose_threshold, make_preprocessor, predict_scores,
                     refit_with_params)
from .plots import MODEL_COLORS, _finish
from .utils import ensure_dir, write_json


def explained_variance_table(X_train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Explained-variance ratios and loadings of PCA on the scaled training features."""
    prep = make_preprocessor(config.FEATURES, scale=True)
    Z = prep.fit_transform(X_train)
    pca = PCA(random_state=config.SEED).fit(Z)
    k = pca.n_components_
    var = pd.DataFrame({"component": [f"PC{i + 1}" for i in range(k)],
                        "explained_variance_ratio": pca.explained_variance_ratio_,
                        "cumulative": np.cumsum(pca.explained_variance_ratio_)})
    loadings = pd.DataFrame(pca.components_.T, index=config.FEATURES, columns=var["component"])
    return var, loadings.reset_index(names="feature")


def run_pca_experiment(X_train, y_train, X_val, y_val, X_test, y_test,
                       fitted: dict[str, FittedModel], main_test: pd.DataFrame,
                       out_dir: Path | str, n_jobs: int | None = -1, logger=None) -> dict:
    """Run the experiment, write CSV/JSON/figures into `out_dir`, return the tables."""
    out_dir = ensure_dir(out_dir)
    var, loadings = explained_variance_table(X_train)

    tuning_rows, result_rows = [], []
    for name in config.MODEL_NAMES:
        params = fitted[name].best_params
        best = None
        for k in config.PCA_COMPONENT_GRID:
            pipe = refit_with_params(name, params, X_train, y_train, n_jobs, n_pca=k)
            ap = average_precision_score(y_val, predict_scores(pipe, X_val))
            tuning_rows.append({"model": name, "n_components": k, "val_ap": ap})
            if best is None or ap > best[0]:
                best = (ap, k, pipe)
        ap, k, pipe = best
        thr = choose_threshold(y_val, predict_scores(pipe, X_val))
        m = compute_metrics(y_test, predict_scores(pipe, X_test), thr)
        result_rows.append({"model": name, "variant": f"PCA (k={k})", "n_components": k,
                            "val_ap": ap, **m})
        if logger:
            logger.info("  PCA %-20s k=%d  val AP %.4f  test AP %.4f", name, k, ap, m["average_precision"])

    pca_results = pd.DataFrame(result_rows)
    base = main_test[main_test["model"].isin(config.MODEL_NAMES)].copy()
    base["variant"] = "original features"
    base["n_components"] = len(config.FEATURES)
    base["val_ap"] = [fitted[n].val_ap for n in base["model"]]
    comparison = pd.concat([base, pca_results], ignore_index=True)
    comparison["test_ap_change_vs_original"] = comparison.groupby("model")["average_precision"].transform(
        lambda s: s - s.iloc[0])

    tuning = pd.DataFrame(tuning_rows)
    var.to_csv(out_dir / "explained_variance.csv", index=False)
    loadings.to_csv(out_dir / "pca_loadings.csv", index=False)
    tuning.to_csv(out_dir / "pca_tuning_val_ap.csv", index=False)
    comparison.to_csv(out_dir / "metrics_test_pca_vs_original.csv", index=False)
    write_json({"n_features": len(config.FEATURES),
                "components_for_90pct_variance": int((var["cumulative"] < 0.90).sum() + 1),
                "components_for_95pct_variance": int((var["cumulative"] < 0.95).sum() + 1),
                "chosen_k_by_model": dict(zip(pca_results["model"], pca_results["n_components"])),
                "protocol": "PCA fitted on train inside the pipeline; k chosen on validation AP; "
                            "hyper-parameters fixed from the main experiment; test scored once."},
               out_dir / "summary.json")

    plot_explained_variance(var, out_dir / "figures" / "pca_explained_variance.png")
    plot_pca_comparison(comparison, tuning, out_dir / "figures" / "pca_comparison.png")
    return {"explained_variance": var, "loadings": loadings, "tuning": tuning,
            "comparison": comparison}


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def plot_explained_variance(var: pd.DataFrame, path=None) -> plt.Figure:
    """Scree plot and cumulative explained variance."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.bar(var["component"], 100 * var["explained_variance_ratio"], color="#4C78A8", label="per component")
    ax.plot(var["component"], 100 * var["cumulative"], color="#D55E00", marker="o", label="cumulative")
    ax.axhline(90, color="#7F7F7F", linestyle=":", linewidth=1)
    ax.set_ylabel("Explained variance (%)")
    ax.set_title("PCA on standardised training features")
    ax.set_ylim(0, 105)
    ax.legend(loc="center right")
    return _finish(fig, path)


def plot_pca_comparison(comparison: pd.DataFrame, tuning: pd.DataFrame, path=None) -> plt.Figure:
    """Test AP: original features vs PCA, and validation AP as a function of k."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    names = config.MODEL_NAMES
    x = np.arange(len(names))
    w = 0.38
    orig = comparison[comparison["variant"] == "original features"].set_index("model").loc[names]
    pca = comparison[comparison["variant"] != "original features"].set_index("model").loc[names]
    axes[0].bar(x - w / 2, orig["average_precision"], w, color="#4C78A8", label="original features")
    axes[0].bar(x + w / 2, pca["average_precision"], w, color="#F58518", label="PCA")
    for i, n in enumerate(names):
        axes[0].text(i + w / 2, pca.loc[n, "average_precision"] + 0.003, f"k={int(pca.loc[n, 'n_components'])}",
                     ha="center", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=20)
    axes[0].set_ylabel("Test average precision")
    axes[0].set_title("Test AP: original vs PCA features")
    axes[0].set_ylim(0, max(orig["average_precision"].max(), pca["average_precision"].max()) * 1.12)  # bars start at 0
    axes[0].legend(loc="upper left")

    for name in names:
        d = tuning[tuning["model"] == name]
        axes[1].plot(d["n_components"], d["val_ap"], marker="o", color=MODEL_COLORS[name], label=name)
    axes[1].set_xlabel("Number of principal components k")
    axes[1].set_ylabel("Validation average precision")
    axes[1].set_title("Choosing k on validation AP")
    axes[1].legend(loc="lower right")
    return _finish(fig, path)
