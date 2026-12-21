"""Loader (xlsx and csv give the same table) and supplementary-analysis tests."""
import numpy as np
import pandas as pd
import pytest

from make_synthetic import generate_dataset
from src import config
from src.data_loading import find_data_file, load_raw
from src.evaluation import lift_at_k
from src.extra_analysis import bootstrap_tables, comparison_stats, score_deciles


@pytest.fixture(scope="module")
def small_raw():
    return generate_dataset(seed=3, scale=0.01)


def test_xlsx_and_csv_load_identically(small_raw, tmp_path):
    xlsx, csv = tmp_path / "Online Retail.xlsx", tmp_path / "online_retail.csv"
    small_raw.to_excel(xlsx, index=False)
    small_raw.to_csv(csv, index=False, date_format="%Y-%m-%d %H:%M:%S")
    a, b = load_raw(xlsx), load_raw(csv)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)
    assert list(a.columns) == config.RAW_COLUMNS


def test_find_data_file_prefers_csv(tmp_path):
    (tmp_path / "Online Retail.xlsx").write_bytes(b"")
    assert find_data_file(tmp_path).name == "Online Retail.xlsx"
    (tmp_path / "online_retail.csv").write_text("")
    assert find_data_file(tmp_path).name == "online_retail.csv"
    with pytest.raises(FileNotFoundError):
        find_data_file(tmp_path / "missing")


def test_deciles_cover_everyone_and_capture_all_positives():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 503)
    d = score_deciles(y, rng.random(503))
    assert d["n"].sum() == 503 and d["positives"].sum() == y.sum()
    assert d["cum_capture"].iloc[-1] == pytest.approx(1.0)


def test_bootstrap_uses_the_main_lift_definition():
    # Tied scores (as produced by a decision tree) must give the same point
    # Lift@10% as the main metrics table, independent of row order.
    rng = np.random.default_rng(1)
    n = 400
    pred = pd.DataFrame({config.LABEL: rng.integers(0, 2, n)})
    for m in config.MODEL_NAMES + ["Recency-only LR"]:
        pred[f"score_{m}"] = rng.integers(0, 5, n) / 5          # heavy ties
    ci, pairs = bootstrap_tables(pred, n_boot=50)
    for m in config.MODEL_NAMES:
        row = ci.set_index("model").loc[m]
        assert row["lift10"] == pytest.approx(lift_at_k(pred[config.LABEL], pred[f"score_{m}"]))
        assert row["ap_ci_low"] <= row["ap"] + 0.2 and row["ap_ci_low"] <= row["ap_ci_high"]
    assert len(pairs) == 6


def test_max_lift_is_inverse_base_rate():
    rows = [{"model": m, "average_precision": 0.5 + i / 100, "base_rate": 0.4, "fp": 1, "n": 10}
            for i, m in enumerate(config.MODEL_NAMES)]
    m = pd.DataFrame(rows)
    stats = comparison_stats(m, m, 2000)
    assert stats["max_lift10_test"] == pytest.approx(2.5)
