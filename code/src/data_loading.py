"""Data selection and cleaning (KDD steps 1-2).

`load_raw` reads the UCI Online Retail file (CSV or the original xlsx) and
`clean_transactions` applies the cleaning rules of the project contract in a
fixed order, recording the row count after every step.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def find_data_file(data_path: Path | str | None = None) -> Path:
    """Return the data file to use.

    `data_path` may be a file, or a directory that contains one of the
    accepted file names.  With no argument the project `data/` folder is used.
    """
    base = Path(data_path) if data_path is not None else config.DATA_DIR
    if base.is_file():
        return base
    for name in config.DATA_FILE_CANDIDATES:
        candidate = base / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No Online Retail file found in '{base}'. Expected one of "
        f"{config.DATA_FILE_CANDIDATES}. Run `python download_data.py` or "
        "place the file there manually (or use `python run_all.py --synthetic`).")


def load_raw(path: Path | str) -> pd.DataFrame:
    """Read the raw table and enforce the expected dtypes.

    * InvoiceNo and StockCode are text (the xlsx mixes numbers and strings,
      and cancellations start with 'C').
    * CustomerID is kept as float because it contains missing values.
    * InvoiceDate is parsed to datetime64.
    """
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path, dtype={"InvoiceNo": str, "StockCode": str})
    else:
        try:
            df = pd.read_csv(path, dtype={"InvoiceNo": str, "StockCode": str})
        except UnicodeDecodeError:       # the Kaggle copy of the data is latin-1
            df = pd.read_csv(path, dtype={"InvoiceNo": str, "StockCode": str},
                             encoding="latin-1")
    missing = set(config.RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Input file is missing columns: {sorted(missing)}")
    df = df[config.RAW_COLUMNS].copy()
    return coerce_dtypes(df)


def coerce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise dtypes of a raw-schema frame (also used for synthetic data)."""
    df = df.copy()
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    try:
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    except (ValueError, TypeError):
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], format="mixed")
    df["Quantity"] = pd.to_numeric(df["Quantity"])
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"])
    df["CustomerID"] = pd.to_numeric(df["CustomerID"], errors="coerce")
    return df


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------
def is_non_product(stock_code: pd.Series) -> pd.Series:
    """True for service/fee codes: the listed codes and any code without a digit."""
    code = stock_code.astype(str).str.strip().str.upper()
    listed = code.isin(config.NON_PRODUCT_CODES)
    no_digit = ~code.str.contains(r"\d", regex=True)
    return listed | no_digit


def clean_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply the contract's cleaning rules and return (clean_df, log).

    Order (each step logs the rows remaining and rows removed):
      1. drop rows with no CustomerID
      2. drop cancellation invoices (InvoiceNo starts with 'C')
      3. drop Quantity <= 0 or UnitPrice <= 0
      4. drop non-product StockCodes
      5. drop exact duplicate rows
    and finally add Revenue = Quantity * UnitPrice.
    """
    df = coerce_dtypes(raw)
    steps = [{"step": "raw", "rows_after": int(len(df)), "rows_removed": 0}]

    def record(name: str, frame: pd.DataFrame) -> pd.DataFrame:
        removed = steps[-1]["rows_after"] - len(frame)
        steps.append({"step": name, "rows_after": int(len(frame)),
                      "rows_removed": int(removed)})
        return frame

    df = record("drop_null_customer_id", df[df["CustomerID"].notna()])
    df = record("drop_cancellations_invoice_C",
                df[~df["InvoiceNo"].str.upper().str.startswith("C")])
    df = record("drop_nonpositive_quantity_or_price",
                df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)])
    df = record("drop_non_product_stockcodes", df[~is_non_product(df["StockCode"])])
    df = record("drop_exact_duplicates", df.drop_duplicates())

    df = df.copy()
    df["CustomerID"] = df["CustomerID"].astype("int64")
    df["StockCode"] = df["StockCode"].str.upper()
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    df = df.sort_values("InvoiceDate", kind="stable").reset_index(drop=True)

    log = {
        "steps": steps,
        "rows_raw": steps[0]["rows_after"],
        "rows_clean": int(len(df)),
        "unique_customers_clean": int(df["CustomerID"].nunique()),
        "unique_invoices_clean": int(df["InvoiceNo"].nunique()),
        "first_transaction": df["InvoiceDate"].min().isoformat(),
        "last_transaction": df["InvoiceDate"].max().isoformat(),
        "non_product_codes": list(config.NON_PRODUCT_CODES) + ["(any code without a digit)"],
    }
    return df, log
