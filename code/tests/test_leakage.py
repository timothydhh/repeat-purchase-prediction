"""Leakage tests: features at snapshot S use only data < S, labels only [S, S+30d)."""
import numpy as np
import pandas as pd
import pytest

from make_synthetic import generate_dataset
from src import config, features
from src.data_loading import clean_transactions
from src.models import build_pipeline

S = pd.Timestamp("2011-03-01")
DAY = pd.Timedelta(days=1)


def tx_frame(rows):
    """rows: (customer, timestamp, invoice, qty, price[, country, stock])."""
    recs = []
    for r in rows:
        cust, ts, inv, qty, price = r[:5]
        country = r[5] if len(r) > 5 else "United Kingdom"
        stock = r[6] if len(r) > 6 else "12345"
        recs.append(dict(CustomerID=cust, InvoiceDate=pd.Timestamp(ts), InvoiceNo=inv, Quantity=qty,
                         UnitPrice=price, Revenue=qty * price, Country=country, StockCode=stock))
    return pd.DataFrame(recs).sort_values("InvoiceDate").reset_index(drop=True)


@pytest.fixture(scope="module")
def synthetic_tx():
    tx, _ = clean_transactions(generate_dataset(seed=7, scale=0.15))
    return tx


# ---------- window boundaries on a hand-made table --------------------------
def test_window_boundaries():
    tx = tx_frame([
        (1, S - 90 * DAY, "a", 1, 10.0),                      # exactly S-90d: inside the feature window
        (2, S - 90 * DAY - pd.Timedelta(seconds=1), "b", 1, 10.0),  # one second too old: ineligible
        (3, S - pd.Timedelta(seconds=1), "c", 1, 10.0),        # last instant before S: feature
        (3, S, "d", 1, 10.0),                                 # exactly S: label, not feature
        (1, S + 30 * DAY - pd.Timedelta(seconds=1), "e", 1, 10.0),  # last instant of label window
        (3, S + 30 * DAY, "f", 5, 99.0),                       # exactly S+30d: outside label window
    ])
    snap = features.build_snapshot(tx, S).set_index("CustomerID")
    assert set(snap.index) == {1, 3}                                  # customer 2 is not eligible
    assert snap.loc[3, "frequency"] == 1 and snap.loc[3, "monetary"] == 10.0   # 'd' and 'f' not used
    assert snap.loc[1, "frequency"] == 1
    assert snap.loc[1, "label"] == 1 and snap.loc[3, "label"] == 1   # both have a purchase in [S, S+30d)
    assert snap.loc[3, "recency_days"] == pytest.approx(1 / 86400)


def test_purchase_at_label_end_is_not_a_positive():
    tx = tx_frame([(1, S - 5 * DAY, "a", 1, 5.0), (1, S + 30 * DAY, "b", 1, 5.0)])
    assert features.build_snapshot(tx, S)["label"].tolist() == [0]


def test_history_guard_rejects_future_rows():
    tx = tx_frame([(1, S - DAY, "a", 1, 5.0), (1, S, "b", 1, 5.0)])
    with pytest.raises(ValueError):
        features.compute_features(tx, S)


# ---------- invariance tests on realistic synthetic data -----------------------
@pytest.mark.parametrize("snapshot", list(config.ALL_SNAPSHOTS))
def test_features_ignore_everything_from_snapshot_onwards(synthetic_tx, snapshot):
    """Deleting or corrupting all rows >= S must leave the features unchanged."""
    tx = synthetic_tx
    full = features.build_snapshot(tx, snapshot).set_index("CustomerID")

    truncated = tx[tx["InvoiceDate"] < snapshot]
    only_past = features.compute_features(truncated, snapshot)
    pd.testing.assert_frame_equal(full[config.FEATURES], only_past, check_like=True)

    corrupted = tx.copy()
    future = corrupted["InvoiceDate"] >= snapshot
    corrupted.loc[future, ["Quantity", "Revenue"]] = 10 ** 6
    corrupted.loc[future, "Country"] = "Narnia"
    again = features.build_snapshot(corrupted, snapshot).set_index("CustomerID")
    pd.testing.assert_frame_equal(full[config.FEATURES], again[config.FEATURES], check_like=True)


@pytest.mark.parametrize("snapshot", list(config.ALL_SNAPSHOTS))
def test_labels_depend_only_on_the_30_day_window(synthetic_tx, snapshot):
    tx = synthetic_tx
    full = features.build_snapshot(tx, snapshot).set_index("CustomerID")["label"]
    start, end = features.label_window(snapshot)
    in_window = tx[(tx["InvoiceDate"] >= start) & (tx["InvoiceDate"] < end)]
    expected = full.index.to_series().isin(set(in_window["CustomerID"])).astype(int)
    assert (full == expected).all()
    # removing every row outside the label window and the feature window changes nothing
    f_start, _ = features.feature_window(snapshot)
    trimmed = tx[(tx["InvoiceDate"] >= f_start) & (tx["InvoiceDate"] < end)]
    again = features.build_snapshot(trimmed, snapshot).set_index("CustomerID")["label"]
    assert full.reindex(again.index).equals(again)


def test_only_customer_age_uses_data_before_the_lookback(synthetic_tx):
    """Dropping rows older than S-90d changes nothing except customer_age_days."""
    snap = pd.Timestamp("2011-09-01")
    start, _ = features.feature_window(snap)
    tx = synthetic_tx
    full = features.build_snapshot(tx, snap).set_index("CustomerID")
    recent = features.build_snapshot(tx[tx["InvoiceDate"] >= start], snap).set_index("CustomerID")
    cols = [c for c in config.FEATURES if c != "customer_age_days"]
    pd.testing.assert_frame_equal(full[cols], recent[cols], check_like=True)
    assert (full["customer_age_days"] >= recent["customer_age_days"] - 1e-9).all()


def test_labels_do_not_leak_into_features_across_snapshots(synthetic_tx):
    """Adding purchases inside a label window must not alter that snapshot's features."""
    tx = synthetic_tx
    snap = pd.Timestamp("2011-10-01")
    base = features.build_snapshot(tx, snap).set_index("CustomerID")
    extra = tx[tx["InvoiceDate"] < snap].tail(50).copy()
    extra["InvoiceDate"] = snap + 5 * DAY
    boosted = features.build_snapshot(pd.concat([tx, extra]), snap).set_index("CustomerID")
    pd.testing.assert_frame_equal(base[config.FEATURES], boosted[config.FEATURES], check_like=True)
    assert (boosted["label"] >= base["label"]).all() and boosted["label"].sum() >= base["label"].sum()


# ---------- split design ---------------------------------------------------------
def test_split_design_is_chronological_and_non_overlapping():
    features.assert_temporal_separation()
    horizon = pd.Timedelta(days=config.HORIZON_DAYS)
    assert max(config.TRAIN_SNAPSHOTS) + horizon <= config.VAL_SNAPSHOTS[0]
    assert config.VAL_SNAPSHOTS[0] + horizon <= config.TEST_SNAPSHOTS[0]
    assert len(config.TRAIN_SNAPSHOTS) == 7
    assert config.TEST_SNAPSHOTS[0] + horizon <= pd.Timestamp("2011-12-09")   # label window inside data


def test_dataset_snapshots_and_splits(synthetic_tx):
    ds = features.build_dataset(synthetic_tx)
    assert set(ds["split"]) == {"train", "val", "test"}
    assert ds.groupby("split")["snapshot"].agg(["min", "max"]).loc["train", "max"] < config.VAL_SNAPSHOTS[0]
    assert ds.duplicated(["snapshot", "CustomerID"]).sum() == 0
    assert ds[config.FEATURES].notna().all().all()
    assert (ds["recency_days"] > 0).all() and (ds["recency_days"] <= config.LOOKBACK_DAYS).all()


# ---------- preprocessing is fitted on training rows only --------------------------
def test_scaler_is_fitted_on_train_only(synthetic_tx):
    ds = features.build_dataset(synthetic_tx)
    X_tr, y_tr = features.split_xy(ds, "train")
    X_te, _ = features.split_xy(ds, "test")
    pipe = build_pipeline("Logistic Regression").fit(X_tr, y_tr)
    scaler = pipe.named_steps["prep"].named_transformers_["scale"]
    assert scaler.mean_[0] == pytest.approx(X_tr["customer_age_days"].mean())
    assert scaler.mean_[0] != pytest.approx(X_te["customer_age_days"].mean())
    log_scaler = pipe.named_steps["prep"].named_transformers_["log_scale"].named_steps["scale"]
    np.testing.assert_allclose(log_scaler.mean_, np.log1p(X_tr[config.LOG_FEATURES]).mean().to_numpy())
