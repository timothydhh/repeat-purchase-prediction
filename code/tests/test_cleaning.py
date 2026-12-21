"""Cleaning rules from the contract, one rule per test."""
import numpy as np
import pandas as pd

from src.data_loading import clean_transactions, is_non_product


def raw_rows(**over):
    base = dict(InvoiceNo="536365", StockCode="85123A", Description="X", Quantity=2,
                InvoiceDate="2011-01-04 10:00:00", UnitPrice=2.5, CustomerID=17850.0, Country="United Kingdom")
    base.update(over)
    return base


def clean(rows):
    return clean_transactions(pd.DataFrame(rows))


def test_good_row_survives_and_revenue_added():
    df, log = clean([raw_rows()])
    assert len(df) == 1 and df.loc[0, "Revenue"] == 5.0
    assert log["unique_customers_clean"] == 1


def test_each_rule_removes_its_rows():
    rows = [raw_rows(),
            raw_rows(CustomerID=np.nan, InvoiceNo="1"),
            raw_rows(InvoiceNo="C536379", Quantity=-1),
            raw_rows(InvoiceNo="2", Quantity=0),
            raw_rows(InvoiceNo="3", UnitPrice=0.0),
            raw_rows(InvoiceNo="4", UnitPrice=-3.0),
            raw_rows(InvoiceNo="5", StockCode="POST"),
            raw_rows(InvoiceNo="6", StockCode="m"),
            raw_rows(InvoiceNo="7", StockCode="BANK CHARGES"),
            raw_rows(InvoiceNo="8", StockCode="PADS"),            # no digit
            raw_rows(InvoiceNo="9", StockCode="AMAZONFEE"),
            raw_rows(InvoiceNo="10", StockCode="DOT"),
            raw_rows(InvoiceNo="11", StockCode="gift_0001_10")]    # has digits: kept
    df, log = clean(rows)
    assert sorted(df["InvoiceNo"]) == ["11", "536365"]
    removed = {s["step"]: s["rows_removed"] for s in log["steps"]}
    assert removed["drop_null_customer_id"] == 1
    assert removed["drop_cancellations_invoice_C"] == 1
    assert removed["drop_nonpositive_quantity_or_price"] == 3
    assert removed["drop_non_product_stockcodes"] == 6


def test_exact_duplicates_removed_but_distinct_lines_kept():
    df, log = clean([raw_rows(), raw_rows(), raw_rows(Quantity=3)])
    assert len(df) == 2
    assert log["steps"][-1]["rows_removed"] == 1


def test_non_product_helper():
    s = pd.Series(["POST", "D", "M", "DOT", "CRUK", "S", "B", "85123A", "20725", "x"])
    assert is_non_product(s).tolist() == [True] * 7 + [False, False, True]
