"""Monthly snapshots, leakage-free features and 30-day labels (KDD step 3).

Design (see CONTRACT.md)
------------------------
For a snapshot date S (first of a month):

* feature window  : transactions with  S - 90 days <= InvoiceDate < S
* label window    : transactions with  S <= InvoiceDate < S + 30 days
* eligible rows   : customers with >= 1 purchase in the feature window
* label           : 1 if the customer has >= 1 purchase in the label window

Leakage protection is structural: `compute_features` only ever receives the
history that lies strictly before S (the caller slices it, and the function
asserts it), while `compute_labels` only receives the label window.  The unit
tests in tests/test_leakage.py check this behaviour.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

UK = "United Kingdom"
SECONDS_PER_DAY = 86_400.0


# --------------------------------------------------------------------------
# Window selection
# --------------------------------------------------------------------------
def feature_window(snapshot: pd.Timestamp, lookback_days: int = config.LOOKBACK_DAYS):
    """Half-open feature window [S - lookback, S)."""
    snapshot = pd.Timestamp(snapshot)
    return snapshot - pd.Timedelta(days=lookback_days), snapshot


def label_window(snapshot: pd.Timestamp, horizon_days: int = config.HORIZON_DAYS):
    """Half-open label window [S, S + horizon)."""
    snapshot = pd.Timestamp(snapshot)
    return snapshot, snapshot + pd.Timedelta(days=horizon_days)


def _slice(tx: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Rows with start <= InvoiceDate < end."""
    return tx[(tx["InvoiceDate"] >= start) & (tx["InvoiceDate"] < end)]


# --------------------------------------------------------------------------
# Features and labels
# --------------------------------------------------------------------------
def compute_features(history: pd.DataFrame, snapshot: pd.Timestamp,
                     lookback_days: int = config.LOOKBACK_DAYS) -> pd.DataFrame:
    """Customer features at `snapshot`, computed from `history` only.

    `history` must contain nothing at or after the snapshot (asserted).  It may
    reach back further than the lookback window: the extra rows are used for
    `customer_age_days` only, every other feature uses the lookback window.
    """
    snapshot = pd.Timestamp(snapshot)
    if len(history) and history["InvoiceDate"].max() >= snapshot:
        raise ValueError("Leakage guard: history contains transactions at or after the snapshot.")

    start, end = feature_window(snapshot, lookback_days)
    window = _slice(history, start, end).sort_values("InvoiceDate", kind="stable")

    grouped = window.groupby("CustomerID")
    feats = pd.DataFrame({
        "last_purchase": grouped["InvoiceDate"].max(),
        "frequency": grouped["InvoiceNo"].nunique(),               # distinct invoices
        "monetary": grouped["Revenue"].sum(),
        "total_quantity": grouped["Quantity"].sum(),
        "n_unique_products": grouped["StockCode"].nunique(),
        "country": grouped["Country"].last(),                      # most recent country
    })
    feats["recency_days"] = (snapshot - feats["last_purchase"]).dt.total_seconds() / SECONDS_PER_DAY
    feats["avg_order_value"] = feats["monetary"] / feats["frequency"]
    feats["is_uk"] = (feats["country"] == UK).astype(int)

    # Tenure uses the whole history before S (still strictly < S).
    first_ever = history.groupby("CustomerID")["InvoiceDate"].min()
    feats["customer_age_days"] = ((snapshot - first_ever.reindex(feats.index))
                                  .dt.total_seconds() / SECONDS_PER_DAY)

    feats = feats[config.FEATURES].copy()
    feats.index.name = "CustomerID"
    return feats


def compute_labels(label_tx: pd.DataFrame, customer_ids) -> pd.Series:
    """1 if the customer appears in `label_tx` (the label window), else 0."""
    buyers = set(label_tx["CustomerID"].unique())
    return pd.Series([int(c in buyers) for c in customer_ids],
                     index=pd.Index(customer_ids, name="CustomerID"), name=config.LABEL)


def build_snapshot(tx: pd.DataFrame, snapshot: pd.Timestamp,
                   lookback_days: int = config.LOOKBACK_DAYS,
                   horizon_days: int = config.HORIZON_DAYS) -> pd.DataFrame:
    """Feature + label table for one snapshot (one row per eligible customer)."""
    snapshot = pd.Timestamp(snapshot)
    history = tx[tx["InvoiceDate"] < snapshot]                    # nothing from S onwards
    feats = compute_features(history, snapshot, lookback_days)

    l_start, l_end = label_window(snapshot, horizon_days)
    labels = compute_labels(_slice(tx, l_start, l_end), feats.index)

    out = feats.join(labels).reset_index()
    out.insert(0, "snapshot", snapshot)
    return out


def assert_temporal_separation(horizon_days: int = config.HORIZON_DAYS,
                               lookback_days: int = config.LOOKBACK_DAYS) -> None:
    """Check the split design is leakage free in time.

    * every train label window ends on or before the first validation snapshot
    * the validation label window ends on or before the test snapshot
    so no label of an earlier split can be observed in the features of a later
    one, and model selection never sees outcomes that lie in the test period.
    """
    horizon = pd.Timedelta(days=horizon_days)
    last_train, val, test = max(config.TRAIN_SNAPSHOTS), config.VAL_SNAPSHOTS[0], config.TEST_SNAPSHOTS[0]
    if not last_train + horizon <= val:
        raise AssertionError("Train label window overlaps the validation snapshot.")
    if not val + horizon <= test:
        raise AssertionError("Validation label window overlaps the test snapshot.")
    if not (max(config.TRAIN_SNAPSHOTS) < val < test):
        raise AssertionError("Snapshots are not in chronological order train < val < test.")


def build_dataset(tx: pd.DataFrame, snapshots=config.ALL_SNAPSHOTS) -> pd.DataFrame:
    """Stack all snapshots and add the `split` column (train / val / test)."""
    assert_temporal_separation()
    data_end = tx["InvoiceDate"].max()
    parts = []
    for snap in snapshots:
        if label_window(snap)[1] > data_end + pd.Timedelta(days=1):
            raise ValueError(f"Label window of snapshot {snap.date()} extends past the data end ({data_end}).")
        parts.append(build_snapshot(tx, snap))
    ds = pd.concat(parts, ignore_index=True)
    ds["split"] = ds["snapshot"].map(config.SPLIT_OF_SNAPSHOT)
    return ds


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------
def snapshot_summary(ds: pd.DataFrame) -> pd.DataFrame:
    """Rows, positives, base rate and eligible customers for every snapshot."""
    g = ds.groupby(["snapshot", "split"])
    out = g.agg(rows=(config.LABEL, "size"), positives=(config.LABEL, "sum"),
                eligible_customers=("CustomerID", "nunique")).reset_index()
    out["base_rate"] = out["positives"] / out["rows"]
    return out


def split_summary(ds: pd.DataFrame) -> dict:
    """The split_summary.json payload (per split and per snapshot)."""
    summary: dict = {
        "design": {"lookback_days": config.LOOKBACK_DAYS, "horizon_days": config.HORIZON_DAYS,
                   "feature_window": "[S - 90d, S)", "label_window": "[S, S + 30d)"},
        "splits": {},
    }
    for split in ("train", "val", "test"):
        part = ds[ds["split"] == split]
        rows, pos = int(len(part)), int(part[config.LABEL].sum())
        summary["splits"][split] = {
            "snapshots": [s.date().isoformat() for s in sorted(part["snapshot"].unique())],
            "rows": rows,
            "positives": pos,
            "negatives": rows - pos,
            "base_rate": pos / rows if rows else float("nan"),
            "eligible_customers": int(part["CustomerID"].nunique()),
        }
    summary["total"] = {
        "rows": int(len(ds)),
        "eligible_customers_any_snapshot": int(ds["CustomerID"].nunique()),
    }
    per_snap = snapshot_summary(ds)
    per_snap["snapshot"] = per_snap["snapshot"].dt.date.astype(str)
    summary["per_snapshot"] = per_snap.to_dict(orient="records")
    return summary


def split_xy(ds: pd.DataFrame, split: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Feature matrix (DataFrame with FEATURES columns) and label vector of a split."""
    part = ds[ds["split"] == split]
    return part[config.FEATURES].reset_index(drop=True), part[config.LABEL].to_numpy()
