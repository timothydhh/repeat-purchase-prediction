"""Builds KDD_walkthrough.ipynb with nbformat and (optionally) executes it.

    python build_notebook.py               # build and execute (real data if present, else synthetic)
    python build_notebook.py --synthetic   # force synthetic data
    python build_notebook.py --no-execute  # build only

The notebook is defined here cell by cell (md() = Markdown, code() = code) so
that its text and code stay under version control in readable form.  A short
"Data used for this copy" cell is added at build time and states whether the
saved outputs come from the real UCI file or from synthetic data.  The
notebook never writes into results/: the PCA experiment writes to a
temporary folder.
"""
import argparse
import os
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# ----------------------------------------------------------------------------
md("""
# Predicting Customer Repeat Purchases in Online Retail: KDD walkthrough
COMP6140001 Data Mining, BINUS (LB02). This notebook walks through the Knowledge Discovery in Databases (KDD)
process step by step, using the same modules as `run_all.py`:

| KDD step | Notebook section | Module |
|---|---|---|
| 1. Selection | 1 | `src/data_loading.py` |
| 2. Pre-processing (cleaning) | 2 | `src/data_loading.py` |
| 3. Transformation (snapshots, features, labels) | 3 | `src/features.py` |
| 4. Data mining (models, tuning) | 4 | `src/models.py` |
| 5. Interpretation / evaluation | 5, 6 | `src/evaluation.py`, `src/plots.py` |
| Optional experiment | 7 | `src/pca_experiment.py` |

**Problem.** For every customer who bought something in the last 90 days, predict whether he or she buys
again in the next 30 days. **No number in the text is typed by hand**: every figure quoted below is computed
by the cell that prints it.
""")

code("""
# --- Setup ---------------------------------------------------------------------------
import sys, tempfile, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))            # make `src` importable when run from code/

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline

from src import config, data_loading, features, models, evaluation, plots
from src.pca_experiment import run_pca_experiment

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
np.random.seed(config.SEED)

# Choose the data: "auto" = real file in ../data if present, otherwise synthetic data.
import os
DATA_MODE = os.environ.get("NOTEBOOK_DATA_MODE", "auto")   # "auto" | "real" | "synthetic"
""")

code("""
# --- Data source.  A loud banner is printed for synthetic data so it is never mistaken for real results.
try:
    data_file = data_loading.find_data_file()
except FileNotFoundError:
    data_file = None
USE_SYNTHETIC = DATA_MODE == "synthetic" or (DATA_MODE == "auto" and data_file is None)

if USE_SYNTHETIC:
    from make_synthetic import generate_dataset
    raw = generate_dataset(seed=config.SEED)
    print("#" * 78)
    print("#  DATA SOURCE: SYNTHETIC (make_synthetic.py). NOT the UCI Online Retail data.")
    print("#  All numbers in this notebook run are for pipeline verification only.")
    print("#" * 78)
else:
    raw = data_loading.load_raw(data_file)
    print(f"DATA SOURCE: real UCI Online Retail data, file data/{data_file.name}")
""")

md("""
## 1. Selection: the data
The UCI Online Retail dataset (Chen, 2015, CC BY 4.0) holds line-level transactions of a UK-based online
gift retailer between 2010-12-01 and 2011-12-09. Eight columns: invoice, product, description, quantity,
timestamp, unit price, customer id and country. Only rows with a customer id can be used for customer-level
prediction.
""")
code("""
print(f"{len(raw):,} raw rows; columns: {list(raw.columns)}")
print("Date range:", raw["InvoiceDate"].min(), "->", raw["InvoiceDate"].max())
print(f"Rows without CustomerID: {raw['CustomerID'].isna().mean():.1%}")
raw.head()
""")

md("""
## 2. Pre-processing: cleaning
Rules (fixed by the project contract), applied in this order, with the row count logged after each step:
missing CustomerID, cancellation invoices (InvoiceNo starts with `C`), non-positive quantity or price,
non-product StockCodes (postage, fees, discounts, any code without a digit) and exact duplicates.
`Revenue = Quantity * UnitPrice` is added afterwards.
""")
code("""
tx, clean_log = data_loading.clean_transactions(raw)
steps = pd.DataFrame(clean_log["steps"])
display(steps)
print(f"Clean rows: {clean_log['rows_clean']:,}; customers: {clean_log['unique_customers_clean']:,}; "
      f"invoices: {clean_log['unique_invoices_clean']:,}")
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.barh(steps["step"][1:], steps["rows_removed"][1:], color="#4C78A8")
ax.invert_yaxis(); ax.set_xlabel("Rows removed"); ax.set_title("Rows removed per cleaning step")
plt.tight_layout(); plt.show()
""")

md("""
## 3. Transformation: monthly snapshots, features and labels
For a snapshot date `S` (first of a month):

* **features** use only transactions in `[S - 90d, S)`
* **label** = 1 if the customer buys at least once in `[S, S + 30d)`
* **eligible** = customers with at least one purchase in the 90-day lookback

Splits are chronological: seven training snapshots (Mar to Sep 2011), validation Oct 2011, test Nov 2011.
Customers appear in several snapshots, which is fine because the splits never share a snapshot and the
label windows of earlier splits end before the next split begins.

Features: `recency_days`, `frequency` (distinct invoices), `monetary`, `avg_order_value`, `total_quantity`,
`n_unique_products`, `customer_age_days` (days since the first purchase before `S`) and `is_uk`.
""")
code("""
snap = pd.Timestamp("2011-10-01")
example = features.build_snapshot(tx, snap)
print("Feature window:", features.feature_window(snap))
print("Label window  :", features.label_window(snap))
example.head()
""")
md("""
### Leakage check (the same logic as `tests/test_leakage.py`)
We delete every transaction at or after `S` and corrupt the rest of the future: the features must not change.
Then we confirm the labels agree with a direct look at the 30-day window.
""")
code("""
history_only = tx[tx["InvoiceDate"] < snap]
feats_past = features.compute_features(history_only, snap)
assert feats_past.equals(example.set_index("CustomerID")[config.FEATURES]), "features depend on the future!"

corrupted = tx.copy()
fut = corrupted["InvoiceDate"] >= snap
corrupted.loc[fut, ["Quantity", "Revenue"]] = 10**6
assert features.build_snapshot(corrupted, snap)[config.FEATURES].equals(example[config.FEATURES])

start, end = features.label_window(snap)
buyers = set(tx[(tx["InvoiceDate"] >= start) & (tx["InvoiceDate"] < end)]["CustomerID"])
assert (example["label"] == example["CustomerID"].isin(buyers).astype(int)).all()
features.assert_temporal_separation()
print("Leakage checks passed: features use data < S only, labels use [S, S+30d) only.")
""")
code("""
ds = features.build_dataset(tx)
summary = features.split_summary(ds)
display(pd.DataFrame(summary["splits"]).T)
snap_tbl = features.snapshot_summary(ds)
_ = plots.plot_class_balance(snap_tbl)
plt.show()
""")
code("""
_ = plots.plot_feature_distributions(ds[ds["split"] == "train"])
plt.show()
""")
md("""
The features are right-skewed, hence `log1p` + standardisation inside the pipeline for the models that are
sensitive to scale (logistic regression, LDA, Gaussian NB). Trees receive the raw features.
""")

md("""
## 4. Data mining: models, tuning, thresholds
Five models (logistic regression, LDA, Gaussian naive Bayes, decision tree, random forest) and two baselines
(majority class; logistic regression on recency only). Each is a scikit-learn `Pipeline`, so the scaler is fitted
on the training rows only. Hyper-parameters are picked from a small grid by **validation Average Precision**;
the F1-optimal decision threshold is picked on **validation** predictions; the test set is touched once.
""")
code("""
X_tr, y_tr = features.split_xy(ds, "train")
X_va, y_va = features.split_xy(ds, "val")
X_te, y_te = features.split_xy(ds, "test")
print("Example pipeline (Logistic Regression):")
print(models.build_pipeline("Logistic Regression"))
""")
code("""
fitted = models.fit_all(X_tr, y_tr, X_va, y_va, n_jobs=-1)
best = models.select_best_model(fitted)
tuning = pd.concat([f.tuning for f in fitted.values() if len(f.tuning)], ignore_index=True)
print("Best model by validation AP:", best)
pd.DataFrame({n: {"validation AP": f.val_ap, "threshold": f.threshold, "params": f.best_params}
              for n, f in fitted.items()}).T
""")
code("""
# Full grid results for the best model (all combinations tried, validation AP)
tuning[tuning["model"] == best].sort_values("val_ap", ascending=False).head(10)
""")

md("""
## 5. Evaluation on validation and test
Primary metric: Average Precision (AP). Also precision, recall and F1 at the validation-tuned threshold,
Lift@10% (precision in the top 10% by score divided by the base rate), and ROC-AUC (supplementary).
""")
code("""
metrics_val, scores_val = evaluation.evaluate_models(fitted, X_va, y_va)
metrics_test, scores_test = evaluation.evaluate_models(fitted, X_te, y_te)
cols = ["model", "type", "base_rate", "average_precision", "precision", "recall", "f1", "lift_at_10pct", "roc_auc"]
print("VALIDATION"); display(metrics_val[cols].round(3))
print("TEST");       display(metrics_test[cols].round(3))
""")
code("""
_ = plots.plot_model_comparison(metrics_val, metrics_test); plt.show()
_ = plots.plot_pr_curves(y_te, scores_test, float(y_te.mean()), "test"); plt.show()
""")
code("""
_ = plots.plot_lift_gain(y_te, scores_test, "test"); plt.show()
_ = plots.plot_confusion_matrices(metrics_test, "test"); plt.show()
""")

md("""
### Success criteria
The project is successful if the best model (selected on validation AP) has a test AP above the recency-only
baseline **and** a test Lift@10% of at least 1.20. A paired bootstrap on the test rows indicates how stable
the AP difference is. Unmet criteria are reported as they are.
""")
code("""
boot = evaluation.bootstrap_ap_difference(y_te, scores_test[best], scores_test["Recency-only LR"])
criteria = evaluation.success_criteria(best, metrics_test, boot)
for c in criteria["criteria"]:
    print(f"{'MET    ' if c['met'] else 'NOT MET'} | {c['name']}: value {c['value']:.3f} (threshold {c['threshold']:.3f})")
print(f"AP difference vs recency baseline, bootstrap 95% interval: "
      f"[{boot['ci95_low']:.3f}, {boot['ci95_high']:.3f}]")
""")

md("""
## 6. Interpretation: what drives the predictions?
Permutation importance (drop in validation AP when a feature is shuffled) is comparable across all models.
For the best model the native importance (coefficients or impurity) is shown as well.
""")
code("""
imp = evaluation.importance_table(fitted, X_va, y_va)
_ = plots.plot_feature_importance(imp, best); plt.show()
imp[imp["model"] == best].sort_values("perm_importance_mean", ascending=False).round(4)
""")

md("""
## 7. Optional experiment: PCA
Does projecting the standardised features on `k` principal components help? PCA is a pipeline step (fitted on
training rows only), each model keeps its tuned hyper-parameters, `k` is chosen on validation AP. Files are
written to a temporary folder so the notebook never overwrites `results/`.
""")
code("""
tmp = Path(tempfile.mkdtemp())
pca = run_pca_experiment(X_tr, y_tr, X_va, y_va, X_te, y_te, fitted, metrics_test, tmp, n_jobs=-1)
display(pca["explained_variance"].round(3))
display(pca["comparison"][["model", "variant", "n_components", "val_ap", "average_precision",
                           "f1", "lift_at_10pct", "test_ap_change_vs_original"]].round(3))
from src.pca_experiment import plot_explained_variance, plot_pca_comparison
_ = plot_explained_variance(pca["explained_variance"]); plt.show()
_ = plot_pca_comparison(pca["comparison"], pca["tuning"]); plt.show()
""")

md("""
## 8. Conclusions (generated from the computed values)
""")
code("""
bm = metrics_test.set_index("model")
base_ap = bm.loc["Recency-only LR", "average_precision"]
print("DATA SOURCE:", "SYNTHETIC (not real)" if USE_SYNTHETIC else "real UCI Online Retail")
print(f"Best model on validation AP: {best} (validation AP {fitted[best].val_ap:.3f}).")
print(f"Test AP {bm.loc[best, 'average_precision']:.3f} vs recency-only {base_ap:.3f} "
      f"and base rate {bm.loc[best, 'base_rate']:.3f}; Lift@10% {bm.loc[best, 'lift_at_10pct']:.2f}.")
print("All success criteria met." if criteria["all_met"] else "Unmet criteria: " + "; ".join(criteria["unmet"]))
top = imp[imp["model"] == best].sort_values("perm_importance_mean", ascending=False)["feature"].head(3).tolist()
print("Most important features (permutation, best model):", ", ".join(top))
chg = pca["comparison"]
chg = chg[chg["variant"] != "original features"].set_index("model")["test_ap_change_vs_original"]
print("PCA change in test AP per model:", {k: round(v, 3) for k, v in chg.items()})
""")


def data_note(synthetic: bool, execute: bool) -> str:
    """Markdown cell that tells the reader which data the saved outputs come from."""
    import sys
    sys.path.insert(0, str(HERE))
    from src.data_loading import find_data_file
    if not execute:
        return ("> **Data used for this copy:** none yet (the notebook was built without executing it). "
                "Run all cells; the real file in `../data` is used when present, otherwise synthetic data.")
    if synthetic:
        return ("> **Data used for this copy: SYNTHETIC data** from `make_synthetic.py`, not the UCI file. "
                "The outputs only demonstrate the pipeline and are not project results.")
    try:
        name = find_data_file().name
    except FileNotFoundError:
        return data_note(True, True)
    return ("> **Data used for this copy: the real UCI Online Retail dataset** "
            f"(`data/{name}`). The numbers below reproduce those in `results/`, which "
            "`run_all.py` produces from the same code; this notebook itself writes nothing into `results/`.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="force synthetic data")
    ap.add_argument("--no-execute", action="store_true", help="build the notebook without running it")
    args = ap.parse_args()
    if args.synthetic:
        os.environ["NOTEBOOK_DATA_MODE"] = "synthetic"      # inherited by the executing kernel
    cells.insert(1, nbf.v4.new_markdown_cell(data_note(args.synthetic, not args.no_execute)))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    path = HERE / "KDD_walkthrough.ipynb"
    if not args.no_execute:
        NotebookClient(nb, timeout=1200, kernel_name="python3",
                       resources={"metadata": {"path": str(HERE)}}).execute()
    nbf.write(nb, path)
    print("Wrote", path)


if __name__ == "__main__":
    main()
