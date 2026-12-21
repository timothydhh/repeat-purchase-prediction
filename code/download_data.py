"""Download the UCI Online Retail dataset (Chen, 2015; CC BY 4.0) into ../data.

    python download_data.py                    # into ../data
    python download_data.py --data-dir DIR     # into another folder

Downloads the official zip, extracts 'Online Retail.xlsx' and also writes
'online_retail.csv' next to it, because the CSV loads in seconds whereas the
xlsx takes 1-2 minutes.  run_all.py prefers the CSV when both exist.
If the download is blocked, fetch the zip manually from
https://archive.ics.uci.edu/dataset/352/online+retail and unzip it into ../data.
"""
from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import zipfile

from pathlib import Path

import pandas as pd

from src import config


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the UCI Online Retail dataset.")
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR,
                        help="target folder (default: the project's data/ folder)")
    data_dir = parser.parse_args().data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    xlsx = data_dir / "Online Retail.xlsx"
    csv = data_dir / "online_retail.csv"

    if not xlsx.exists():
        print(f"Downloading {config.DATA_URL} ...")
        try:
            # A browser-like User-Agent: some mirrors reject Python's default one.
            req = urllib.request.Request(config.DATA_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                payload = resp.read()
        except Exception as err:                                  # network errors are varied
            print(f"Download failed: {err}\nDownload the zip manually (see this file's docstring).")
            return 1
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            member = next(n for n in zf.namelist() if n.lower().endswith(".xlsx"))
            xlsx.write_bytes(zf.read(member))
        print(f"Saved {xlsx}")
    else:
        print(f"{xlsx} already exists, skipping download.")

    if not csv.exists():
        print("Converting to CSV (one-off, ~1-2 minutes) ...")
        # Codes stay text: the xlsx mixes numeric and alphanumeric InvoiceNo/StockCode values.
        df = pd.read_excel(xlsx, dtype={"InvoiceNo": str, "StockCode": str})
        df.to_csv(csv, index=False, date_format="%Y-%m-%d %H:%M:%S")
        print(f"Saved {csv} ({len(df):,} rows)")
    print("Done. Now run: python run_all.py" + ("" if data_dir == config.DATA_DIR
                                                else f" --data \"{data_dir}\""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
