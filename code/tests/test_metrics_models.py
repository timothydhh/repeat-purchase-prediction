"""Metrics, threshold selection and synthetic-data schema tests."""
import numpy as np
import pytest

from make_synthetic import END, START, generate_dataset
from src import config
from src.evaluation import compute_metrics, gain_curve, lift_at_k
from src.models import choose_threshold


def test_lift_top_decile_simple():
    y = np.array([1] * 10 + [0] * 90)
    scores = np.linspace(1, 0, 100)                      # perfect ranking
    assert lift_at_k(y, scores, 0.10) == pytest.approx(10.0)
    assert lift_at_k(y, scores[::-1], 0.10) == pytest.approx(0.0)


def test_lift_with_tied_scores_is_order_independent():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1000)
    const = np.zeros(1000)
    assert lift_at_k(y, const) == pytest.approx(1.0)
    perm = rng.permutation(1000)
    assert lift_at_k(y[perm], const) == pytest.approx(1.0)


def test_gain_curve_ends_at_one():
    y = np.array([1, 0, 1, 0, 0])
    gc = gain_curve(y, np.array([0.9, 0.8, 0.7, 0.2, 0.1]))
    assert gc["gain"].iloc[-1] == pytest.approx(1.0)
    assert gc["gain"].iloc[0] == pytest.approx(0.5)


def test_threshold_maximises_validation_f1():
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9])
    thr = choose_threshold(y, s)
    assert 0.3 < thr <= 0.6
    assert compute_metrics(y, s, thr)["f1"] == pytest.approx(1.0)


def test_compute_metrics_confusion_counts():
    y = np.array([1, 1, 0, 0])
    m = compute_metrics(y, np.array([0.9, 0.2, 0.8, 0.1]), 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5


def test_synthetic_schema_and_range():
    df = generate_dataset(seed=1, scale=0.1)
    assert list(df.columns) == config.RAW_COLUMNS
    assert df["InvoiceDate"].min() == START and df["InvoiceDate"].max() == END
    assert df["CustomerID"].isna().any() and df["InvoiceNo"].str.startswith("C").any()
    assert df.duplicated().any() and (df["UnitPrice"] <= 0).any()
    assert (df["Country"] == "United Kingdom").mean() > 0.8
