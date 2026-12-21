"""Synthetic stand-in for the UCI Online Retail dataset.

The real file cannot always be downloaded (offline machine, blocked network),
so this module generates an artificial dataset with the *identical schema*
(InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice,
CustomerID, Country) and the same date range (2010-12-01 08:26 to
2011-12-09 12:50).  It is only meant to test and demonstrate the pipeline.
Results computed on it are NOT results of the project.

Behavioural model
-----------------
* ~4,372 customers, 91% UK (as in the real data), IDs between 12346 and 18287.
* three latent segments with very different purchase rates (wholesale-like
  heavy buyers, regular buyers, occasional buyers); a gamma "frailty" makes
  customers within a segment differ.
* customers are acquired over time (a block of existing customers on day 0,
  then a declining stream of new ones) and churn after an exponential
  lifetime, so recency carries real signal.
* seasonality (strong Sep-Nov build-up, quiet January/February), no trading
  on Saturdays and fewer orders on Sundays, working-hours order times.
* invoices have a log-normal number of lines, drawn from a Zipf-like product
  catalogue with customer-specific favourites; quantities are pack multiples.
* realistic dirt that the cleaning step must remove: guest checkouts without
  CustomerID (~25% of rows), cancellation invoices ('C' prefix, negative
  quantity), postage / fee / discount pseudo-products, zero or negative
  prices, negative-quantity stock adjustments and exact duplicate rows.

Usage:  python make_synthetic.py --out ../data/synthetic_online_retail.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

START = pd.Timestamp("2010-12-01 08:26:00")      # first / last timestamps of the real data
END = pd.Timestamp("2011-12-09 12:50:00")

COUNTRIES = ["Germany", "France", "EIRE", "Spain", "Netherlands", "Belgium", "Switzerland",
             "Portugal", "Australia", "Norway", "Italy", "Channel Islands", "Finland",
             "Cyprus", "Sweden", "Austria", "Denmark", "Japan", "Poland", "USA"]
COUNTRY_W = np.array([95, 87, 52, 31, 9, 25, 21, 19, 9, 10, 15, 9, 12, 8, 8, 11, 9, 8, 6, 4], float)

ADJ = ["VINTAGE", "RETROSPOT", "ASSORTED", "PINK", "BLUE", "RED", "GREEN", "IVORY", "SMALL",
       "LARGE", "HANGING", "WOODEN", "CERAMIC", "GLASS", "METAL", "PAPER", "FELT", "CHRISTMAS",
       "FLORAL", "STRIPED", "SPOTTY", "ANTIQUE", "RUSTIC", "MINI", "JUMBO", "HAND PAINTED"]
NOUN = ["MUG", "LANTERN", "CANDLE HOLDER", "BUNTING", "CUSHION COVER", "TEA TOWEL", "BAG",
        "NOTEBOOK", "HEART DECORATION", "T-LIGHT HOLDER", "STORAGE TIN", "PHOTO FRAME",
        "WRAP", "CARD SET", "BOWL", "PLATE", "CLOCK", "DOORMAT", "HOT WATER BOTTLE", "BOX",
        "UMBRELLA", "JAR", "SIGN", "GARLAND", "ORNAMENT", "TRAY", "KEY RING", "APRON"]
SPECIALS = [("POST", "POSTAGE"), ("D", "Discount"), ("M", "Manual"), ("DOT", "DOTCOM POSTAGE"),
            ("BANK CHARGES", "Bank Charges"), ("CRUK", "CRUK Commission"), ("S", "SAMPLES"),
            ("AMAZONFEE", "AMAZON FEE"), ("B", "Adjust bad debt"), ("m", "Manual")]
HOUR_W = np.array([0.5, 3, 7, 10, 12, 11, 12, 9, 6, 3, 1, 0.3])   # hours 8..19
SEGMENTS = {  # share, mean gap between orders (days), mean lifetime (days), lines shift, qty geometric p
    "heavy": (0.12, 14.0, 320.0, 0.45, 0.28),
    "regular": (0.33, 38.0, 220.0, 0.00, 0.50),
    "occasional": (0.55, 120.0, 170.0, -0.20, 0.62),
}


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
def _catalogue(rng: np.random.Generator, n_products: int) -> dict:
    """Products with codes, descriptions, prices, pack sizes and Zipf popularity."""
    nums = rng.choice(np.arange(10000, 99999), n_products, replace=False)
    suffix = np.where(rng.random(n_products) < 0.25, rng.choice(list("ABCD"), n_products), "")
    codes = np.array([f"{n}{s}" for n, s in zip(nums, suffix)])
    desc = np.array([f"{rng.choice(ADJ)} {rng.choice(NOUN)} {rng.choice(['DESIGN', 'SET', 'STYLE', 'PACK', ''])}".strip()
                     for _ in range(n_products)])
    price = np.clip(np.exp(rng.normal(np.log(2.1), 0.8, n_products)), 0.12, 60).round(2)
    pack = rng.choice([1, 2, 3, 4, 6, 8, 10, 12, 24], n_products,
                      p=[.28, .06, .06, .08, .24, .03, .04, .16, .05])
    pop = 1.0 / np.arange(1, n_products + 1) ** 0.85
    rng.shuffle(pop)
    cdf = np.cumsum(pop / pop.sum())
    return {"codes": codes, "desc": desc, "price": price, "pack": pack, "cdf": cdf, "n": n_products}


def _calendar(n_days: int) -> tuple[np.ndarray, np.ndarray]:
    """Seasonality and weekday multipliers for each day of the date range."""
    dates = START.normalize() + pd.to_timedelta(np.arange(n_days), unit="D")
    month_factor = {1: 0.70, 2: 0.72, 3: 0.92, 4: 0.82, 5: 1.02, 6: 0.97, 7: 0.97, 8: 0.97,
                    9: 1.22, 10: 1.45, 11: 1.75, 12: 1.00}
    season = np.array([month_factor[d.month] for d in dates])
    weekday = np.array([1, 1, 1, 1, 1, 0.0, 0.45])[dates.weekday] / 0.78    # no Saturday trading
    return season, weekday


def _timestamps(rng, day_idx: np.ndarray) -> pd.DatetimeIndex:
    """Random working-hours time of day added to each day index."""
    hours = 8 + rng.choice(len(HOUR_W), len(day_idx), p=HOUR_W / HOUR_W.sum())
    secs = rng.integers(0, 3600, len(day_idx))
    return START.normalize() + pd.to_timedelta(day_idx, unit="D") + pd.to_timedelta(hours * 3600 + secs, unit="s")


def _draw_lines(rng, cat, n_lines: int, fav: np.ndarray | None, qty_p: float, spec_start: int,
                postage_p: float, fee_p: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Product indices, quantities and prices for one invoice (specials appended)."""
    if fav is not None:
        from_fav = rng.random(n_lines) < 0.55
        idx = np.where(from_fav, fav[rng.integers(0, len(fav), n_lines)],
                       np.searchsorted(cat["cdf"], rng.random(n_lines)))
    else:
        idx = np.searchsorted(cat["cdf"], rng.random(n_lines))
    idx = np.unique(np.clip(idx, 0, cat["n"] - 1))
    qty = cat["pack"][idx] * rng.geometric(qty_p, len(idx))
    price = cat["price"][idx] * np.where(rng.random(len(idx)) < 0.03, 0.85, 1.0)   # occasional discount
    price = price.round(2)
    extra_i, extra_q, extra_p = [], [], []
    if rng.random() < postage_p:
        extra_i.append(spec_start + 0); extra_q.append(1); extra_p.append(rng.choice([15.0, 18.0, 28.0, 35.0, 60.0]))
    if rng.random() < fee_p:
        k = rng.choice([2, 4, 5, 6, 8, 9], p=[.1, .1, .1, .1, .1, .5])
        extra_i.append(spec_start + k); extra_q.append(1); extra_p.append(float(rng.choice([1.0, 5.0, 25.0, 100.0])))
    idx = np.concatenate([idx, np.array(extra_i, dtype=int)])
    qty = np.concatenate([qty, np.array(extra_q, dtype=int)])
    price = np.concatenate([price, np.array(extra_p, dtype=float)])
    return idx, qty, price


# --------------------------------------------------------------------------
# Main generator
# --------------------------------------------------------------------------
def generate_dataset(seed: int = 42, scale: float = 1.0) -> pd.DataFrame:
    """Return a raw-schema DataFrame. `scale` < 1 gives a smaller dataset for tests."""
    rng = np.random.default_rng(seed)
    n_cust = max(60, int(round(4372 * scale)))
    cat = _catalogue(rng, max(250, int(3700 * np.sqrt(scale))))
    n_days = (END.normalize() - START.normalize()).days + 1
    season, weekday = _calendar(n_days)
    spec_start = cat["n"]
    all_codes = np.concatenate([cat["codes"], [c for c, _ in SPECIALS]])
    all_desc = np.concatenate([cat["desc"], [d for _, d in SPECIALS]])

    # ---- customers --------------------------------------------------------
    cust_ids = np.sort(rng.choice(np.arange(12346, 18288), n_cust, replace=False))
    seg_names = list(SEGMENTS)
    seg = rng.choice(len(seg_names), n_cust, p=[SEGMENTS[s][0] for s in seg_names])
    gap = np.array([SEGMENTS[s][1] for s in seg_names])[seg]
    life_mean = np.array([SEGMENTS[s][2] for s in seg_names])[seg]
    shift = np.array([SEGMENTS[s][3] for s in seg_names])[seg]
    qty_p = np.array([SEGMENTS[s][4] for s in seg_names])[seg]
    is_uk = rng.random(n_cust) < 0.915
    other = rng.choice(COUNTRIES, n_cust, p=COUNTRY_W / COUNTRY_W.sum())
    country = np.where(is_uk, "United Kingdom", other)
    shift = shift + np.where(is_uk, 0.0, 0.35)                 # export customers buy bigger baskets
    gap = np.where(is_uk, gap, gap * 1.3)

    frailty = rng.gamma(2.0, 0.5, n_cust)                      # mean 1
    rate = frailty / gap
    # acquisition: 22% are existing customers on the first days, the rest arrive at a declining pace
    early = rng.random(n_cust) < 0.22
    acq = np.where(early, rng.integers(0, 8, n_cust),
                   np.minimum((rng.beta(1.0, 1.7, n_cust) * (n_days - 1)).astype(int) + 8, n_days - 2))
    acq = np.where(weekday[acq] == 0, acq + 1, acq)            # first order on a trading day
    loyal = rng.random(n_cust) < 0.10                          # these never churn
    life = np.where(loyal, 10_000.0, rng.exponential(life_mean))

    days = np.arange(n_days)
    active = (days[None, :] > acq[:, None]) & (days[None, :] < (acq + life)[:, None])
    counts = rng.poisson(rate[:, None] * season[None, :] * weekday[None, :] * active)
    counts[np.arange(n_cust), acq] = 1                         # acquisition order
    ci, di = np.nonzero(counts)
    reps = counts[ci, di]
    ci, di = np.repeat(ci, reps), np.repeat(di, reps)
    ts = _timestamps(rng, di)
    keep = (ts >= START) & (ts <= END)
    ci, ts = ci[keep], ts[keep]

    # favourites: each customer prefers a small set of products
    inv_cols = {"cust": [], "ts": [], "idx": [], "qty": [], "price": []}
    fav = {c: np.clip(np.searchsorted(cat["cdf"], rng.random(40)), 0, cat["n"] - 1) for c in np.unique(ci)}
    for c, t in zip(ci, ts):
        n_lines = int(np.clip(rng.lognormal(np.log(13) + shift[c], 0.85), 1, 250))
        idx, qty, price = _draw_lines(rng, cat, n_lines, fav[c], qty_p[c], spec_start,
                                      postage_p=0.07 if is_uk[c] else 0.28, fee_p=0.004)
        inv_cols["cust"].append(c); inv_cols["ts"].append(t)
        inv_cols["idx"].append(idx); inv_cols["qty"].append(qty); inv_cols["price"].append(price)

    def to_lines(cols: dict, cust_of: np.ndarray, country_of: np.ndarray, inv_offset: int) -> pd.DataFrame:
        """Expand per-invoice lists into one row per invoice line."""
        n_per = np.array([len(i) for i in cols["idx"]])
        inv = np.repeat(np.arange(len(n_per)) + inv_offset, n_per)
        return pd.DataFrame({
            "inv": inv, "InvoiceDate": np.repeat(np.array(cols["ts"], dtype="datetime64[ns]"), n_per),
            "idx": np.concatenate(cols["idx"]), "Quantity": np.concatenate(cols["qty"]),
            "UnitPrice": np.concatenate(cols["price"]),
            "CustomerID": np.repeat(cust_of, n_per), "Country": np.repeat(country_of, n_per)})

    cust_arr = np.array(inv_cols["cust"])
    lines = to_lines(inv_cols, cust_ids[cust_arr].astype(float), country[cust_arr], 0)
    n_cust_inv = int(lines["inv"].max()) + 1

    # ---- guest checkouts (no CustomerID) ----------------------------------
    n_guest = int(0.20 * n_cust_inv)
    p_day = season * weekday / (season * weekday).sum()
    g_ts = _timestamps(rng, rng.choice(n_days, n_guest, p=p_day))
    g_ts = g_ts[(g_ts >= START) & (g_ts <= END)]
    g_cols = {"ts": list(g_ts), "idx": [], "qty": [], "price": []}
    for _ in range(len(g_ts)):
        idx, qty, price = _draw_lines(rng, cat, int(np.clip(rng.lognormal(np.log(20), 0.9), 1, 300)),
                                      None, 0.45, spec_start, postage_p=0.2, fee_p=0.03)
        g_cols["idx"].append(idx); g_cols["qty"].append(qty); g_cols["price"].append(price)
    g_country = np.where(rng.random(len(g_ts)) < 0.93, "United Kingdom", rng.choice(COUNTRIES, len(g_ts)))
    guest = to_lines(g_cols, np.full(len(g_ts), np.nan), g_country, n_cust_inv)
    # pin the exact first and last timestamps of the real data
    pins = pd.DataFrame({"inv": [10**7, 10**7 + 1] * 3, "InvoiceDate": [START, END] * 3,
                         "idx": [0, 0, 1, 1, 2, 2], "Quantity": 6, "UnitPrice": 2.55,
                         "CustomerID": np.nan, "Country": "United Kingdom"})
    pins = pins.sort_values("inv", kind="stable")

    # ---- cancellations (returns): later 'C' invoices with negative quantity --
    base = pd.concat([lines, guest], ignore_index=True)
    inv_ids = base["inv"].unique()
    cancelled = rng.choice(inv_ids, int(0.022 * len(inv_ids)), replace=False)
    canc = base[base["inv"].isin(cancelled) & (rng.random(len(base)) < 0.55)].copy()
    canc["InvoiceDate"] += pd.to_timedelta(rng.integers(1, 30, len(canc)), unit="D")
    canc = canc[canc["InvoiceDate"] <= END]
    canc["inv"] += 10**6                                       # new invoice ids
    canc["Quantity"] = -canc["Quantity"]
    canc["cancel"] = True

    # ---- other dirt ----------------------------------------------------------
    base["cancel"] = False
    pins["cancel"] = False
    df = pd.concat([base, canc, pins], ignore_index=True)
    n_dirty = max(30, int(0.003 * len(df)))
    dirty = rng.choice(df.index[~df["cancel"] & df["CustomerID"].isna()], n_dirty, replace=False)
    half = len(dirty) // 2
    df.loc[dirty[:half], "Quantity"] = -df.loc[dirty[:half], "Quantity"]    # stock write-offs
    df.loc[dirty[:half], "UnitPrice"] = 0.0
    df.loc[dirty[half:], "UnitPrice"] = 0.0                                 # free / unpriced lines
    some_cust = rng.choice(df.index[df["CustomerID"].notna() & ~df["cancel"]], 12, replace=False)
    df.loc[some_cust, "UnitPrice"] = 0.0                                   # a few priced at zero
    df.loc[rng.choice(df.index[df["cancel"]], 3, replace=False), "UnitPrice"] = -1.0

    # ---- invoice numbers (chronological) and final columns -------------------
    order = df.groupby("inv")["InvoiceDate"].first().sort_values(kind="stable")
    seq = pd.Series(np.arange(len(order)) + 536365, index=order.index)
    num = df["inv"].map(seq).astype(int).astype(str)
    df["InvoiceNo"] = np.where(df["cancel"], "C" + num, num)
    df["StockCode"] = all_codes[df["idx"].to_numpy()]
    df["Description"] = all_desc[df["idx"].to_numpy()]
    df.loc[df["Quantity"].lt(0) & ~df["cancel"], "Description"] = "damaged"
    miss = rng.random(len(df)) < 0.0027
    df.loc[miss & df["CustomerID"].isna(), "Description"] = np.nan
    df = df.sort_values(["InvoiceDate", "InvoiceNo"], kind="stable")

    dup = df.sample(frac=0.009, random_state=seed)                         # exact duplicates
    df = pd.concat([df, dup])
    df = df.sort_values(["InvoiceDate", "InvoiceNo"], kind="stable").reset_index(drop=True)

    out = df[["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice",
              "CustomerID", "Country"]].copy()
    out["Quantity"] = out["Quantity"].astype(int)
    out["UnitPrice"] = out["UnitPrice"].round(2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic Online Retail dataset.")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "synthetic_online_retail.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scale", type=float, default=1.0, help="1.0 ~ size of the real data")
    args = parser.parse_args()
    df = generate_dataset(seed=args.seed, scale=args.scale)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, date_format="%Y-%m-%d %H:%M:%S")
    print(f"Wrote {len(df):,} synthetic rows to {args.out}")
    print("SYNTHETIC DATA: for testing the pipeline only, not a result of the project.")


if __name__ == "__main__":
    main()
