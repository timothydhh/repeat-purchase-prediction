"""Repeat Purchase Predictor: Streamlit demo app.

Scores every active customer on a chosen date with the trained model and ranks
them by their probability of buying again within the next 30 days.

    pip install -r app/requirements.txt
    python app/train_demo_models.py     # once, creates app/artifacts/
    streamlit run app/app.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
from src import config  # noqa: E402
from src.data_loading import clean_transactions, load_raw  # noqa: E402
from src.features import build_snapshot  # noqa: E402

ART = HERE / "artifacts"
FRIENDLY = {"recency_days": "Days since last purchase", "frequency": "Number of orders (90 days)",
            "monetary": "Total spend (GBP, 90 days)", "avg_order_value": "Average order value (GBP)",
            "total_quantity": "Units bought (90 days)", "n_unique_products": "Distinct products (90 days)",
            "customer_age_days": "Days since first purchase", "is_uk": "UK customer"}



NAVY, TEAL, AMBER, SLATE, INK, MUTED = "#0F2A43", "#0E8F83", "#E3A21A", "#94A3B8", "#1F2937", "#64748B"

import altair as alt  # noqa: E402

NAVY, TEAL, AMBER, SLATE, INK, MUTED = "#0F2A43", "#0E8F83", "#E3A21A", "#94A3B8", "#1F2937", "#64748B"
SAMPLE = HERE / "sample_transactions_uci_2010_2011.csv"

st.set_page_config(page_title="Repeat Purchase Predictor", page_icon="🛒", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"], .stMarkdown, button, input, label, textarea, select { font-family: 'Inter', sans-serif !important; }
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stToolbarActions"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent; height: 0; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1340px; }
section[data-testid="stSidebar"] { background: #F6F8FB; border-right: 1px solid #E5EAF0; }
section[data-testid="stSidebar"] .block-container, section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: 1.2rem; }
.logo { display: flex; align-items: center; gap: 10px; margin: -6px 0 6px; }
.logo .mark { width: 38px; height: 38px; border-radius: 10px; background: linear-gradient(135deg, #0F2A43, #0E8F83); display: grid; place-items: center; color: #fff; font-size: 20px; }
.logo .name { font-weight: 800; color: #0F2A43; font-size: 1.02rem; line-height: 1.1; }
.logo .tag { color: #64748B; font-size: .76rem; }
.step { font-size: .74rem; letter-spacing: .08em; text-transform: uppercase; color: #0E8F83; font-weight: 700; margin: 18px 0 2px; }
.effect { background: #fff; border: 1px solid #E5EAF0; border-radius: 8px; padding: 6px 10px; font-size: .82rem; color: #334155; margin: -6px 0 8px; }
.effect b { color: #0F2A43; }
.context { color: #64748B; font-size: .78rem; line-height: 1.5; margin: 14px 0 4px; border-top: 1px solid #E5EAF0; padding-top: 10px; }
.context b { color: #0F2A43; }
.kpi { background: #fff; border: 1px solid #E5EAF0; border-top: 4px solid var(--a); border-radius: 14px; padding: 14px 18px; height: 100%; }
.kpi .l { font-size: .76rem; color: #64748B; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }
.kpi .v { font-size: 1.8rem; font-weight: 800; color: #0F2A43; margin-top: 4px; line-height: 1.15; }
.kpi .s { font-size: .83rem; color: #64748B; margin-top: 4px; }
.section-title { font-size: 1.12rem; font-weight: 700; color: #0F2A43; margin: 22px 0 2px; }
.section-sub { color: #64748B; font-size: .9rem; margin-bottom: 10px; }
.seg { border-radius: 16px; border: 1px solid #E5EAF0; background: #fff; padding: 18px 20px; height: 100%; position: relative; overflow: hidden; }
.seg:before { content: ""; position: absolute; left: 0; top: 0; right: 0; height: 6px; background: var(--c); }
.seg .badge { display: inline-block; font-size: .7rem; font-weight: 700; letter-spacing: .05em; text-transform: uppercase; color: var(--c) !important; background: var(--bg); padding: 4px 10px; border-radius: 999px; }
.seg .tierlbl { font-size: .72rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; color: #64748B; margin-top: 12px; }
.seg .nm { font-size: 1.4rem; font-weight: 800; color: #0F2A43; margin: 0 0 2px; }
.seg .who { color: #64748B; font-size: .86rem; min-height: 2.4em; }
.seg .stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin: 12px 0; }
.seg .stats div { background: #F6F8FB; border-radius: 10px; padding: 8px 10px; }
.seg .stats b { display: block; font-size: 1.15rem; color: #0F2A43; }
.seg .stats span { font-size: .72rem; color: #64748B; }
.seg .goal { font-weight: 700; color: #0F2A43; font-size: .95rem; margin-top: 4px; }
.seg .gap { font-size: .86rem; color: #334155; background: var(--bg); border-radius: 10px; padding: 8px 10px; margin: 8px 0; }
.seg ul { margin: 6px 0 4px 1.05em; padding: 0; color: #334155; font-size: .86rem; }
.seg li { margin-bottom: 3px; }
.seg .foot { border-top: 1px dashed #E5EAF0; margin-top: 10px; padding-top: 8px; font-size: .82rem; color: #475569; display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
.seg .foot b { color: #0F2A43; }
.howto { border-radius: 16px; border: 1px dashed #CBD5E1; background: #F8FAFC; padding: 18px 20px; height: 100%; font-size: .88rem; color: #334155; }
.howto h4 { margin: 0 0 6px; color: #0F2A43; font-size: 1rem; }
.stDownloadButton button, .stButton button { border-radius: 10px; font-weight: 600; }
[data-testid="stDataFrame"] { border: 1px solid #E5EAF0; border-radius: 12px; }
/* segmented controls: soft track with a raised white chip for the selected option */
[data-testid="stButtonGroup"] [role="radiogroup"] { background: #EEF2F6; border-radius: 12px; padding: 4px; gap: 2px; display: inline-flex; flex-wrap: wrap; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"] { border: none !important; background: transparent !important; color: #475569 !important;
  border-radius: 9px !important; padding: 6px 16px; min-height: 0; font-weight: 600; box-shadow: none; transition: background .15s, color .15s, box-shadow .15s; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"]:hover { color: #0F2A43 !important; background: rgba(255,255,255,.55) !important; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-checked="true"] { background: #fff !important; color: #0F2A43 !important;
  box-shadow: 0 1px 2px rgba(15,42,67,.12), 0 1px 6px rgba(15,42,67,.06); }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"] p { font-weight: 600; font-size: .9rem; }
.st-key-view [role="radiogroup"] { background: #0F2A43; padding: 5px; border-radius: 14px; }
.st-key-view button[data-variant="segmented_control"] { color: #CBD5E1 !important; padding: 8px 20px !important; }
.st-key-view button[data-variant="segmented_control"]:hover { color: #fff !important; background: rgba(255,255,255,.08) !important; }
.st-key-view button[data-variant="segmented_control"][aria-checked="true"] { background: #0E8F83 !important; color: #fff !important; box-shadow: 0 2px 8px rgba(14,143,131,.35); }
[data-testid="stButtonGroup"] [role="radiogroup"] button:focus-visible { outline: 2px solid #0E8F83; outline-offset: 1px; }
/* Upgrade focus switch as a card that lights up amber when on */
.st-key-upgrade { background: #fff; border: 1px solid #E5EAF0; border-radius: 12px; padding: 10px 12px 8px; margin: 6px 0 10px; transition: all .2s; }
.st-key-upgrade:has(input:checked) { border-color: #E3A21A; background: #FFFBF1; box-shadow: 0 0 0 3px rgba(227,162,26,.15); }
.st-key-upgrade label > div:first-of-type { background: #CBD5E1 !important; width: 40px !important; height: 22px !important; border-radius: 999px !important; transition: background .2s; }
.st-key-upgrade label > div:first-of-type > div { background: #fff !important; width: 18px !important; height: 18px !important; box-shadow: 0 1px 3px rgba(0,0,0,.25); }
.st-key-upgrade:has(input:checked) label > div:first-of-type { background: #E3A21A !important; }
/* data-source radio as two option rows */
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] { gap: 6px; }
section[data-testid="stSidebar"] .stElementContainer:has([data-testid="stRadio"]), section[data-testid="stSidebar"] [data-testid="stRadio"],
section[data-testid="stSidebar"] [data-testid="stRadioGroup"], section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div { width: 100%; }
section[data-testid="stSidebar"] [data-testid="stRadioOption"] { display: flex; box-sizing: border-box; background: #fff; border: 1px solid #E5EAF0; border-radius: 10px; padding: 8px 10px; margin: 0; width: 100%; transition: border-color .15s, box-shadow .15s; }
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] { border-color: #0E8F83; background: #F3FBFA; box-shadow: 0 0 0 2px rgba(14,143,131,.12); }
/* keep the sidebar re-open button reachable even with the header hidden */
[data-testid="stExpandSidebarButton"] { position: fixed !important; top: 14px; left: 14px; z-index: 1000; width: 38px; height: 38px;
  background: #fff !important; border: 1px solid #E5EAF0 !important; border-radius: 10px; box-shadow: 0 2px 8px rgba(15,42,67,.10); align-items: center; justify-content: center; }
.st-key-howto button { background: #fff; border: 1px solid #CBD5E1; color: #0F2A43; margin-top: 8px; }
.st-key-howto button:hover { border-color: #0E8F83; color: #0E8F83; background: #F3FBFA; }
</style>
""", unsafe_allow_html=True)


def kpi(col, label, value, sub="", accent=TEAL):
    col.markdown(f"<div class='kpi' style='--a:{accent}'><div class='l'>{label}</div><div class='v'>{value}</div><div class='s'>{sub}</div></div>",
                 unsafe_allow_html=True)


def section(title, sub=""):
    st.markdown(f"<div class='section-title'>{title}</div>" + (f"<div class='section-sub'>{sub}</div>" if sub else ""), unsafe_allow_html=True)


def plural(n, word):
    return f"{n:,} {word}{'' if n == 1 else 's'}"


# ---------------------------------------------------------------- segments
# level, name, colour, light background, short action, who, goal, strategies
SEGMENTS = [
    (2, "Loyal", "#0E8F83", "#E3F4F2", "Restock reminder", "Habitual buyers who reorder on their own, usually several times a quarter.",
     "Keep them Loyal, without discounts",
     ["<b>Restock reminder</b> timed to their usual gap between orders",
      "<b>Loyalty perks</b> instead of discounts: early access to new stock, priority delivery",
      "<b>Account check-in</b> for the biggest spenders (a phone call or personal email)",
      "<b>Watch list</b>: anyone close to the cut-off gets a reminder first if their score drops"]),
    (1, "Promising", "#E3A21A", "#FDF3DE", "Targeted offer", "Customers with some history who could go either way. Offers matter most here.",
     "Move them up to Loyal",
     ["<b>Close to Loyal</b>: bundle or volume-tier price that rewards one more order",
      "<b>Further away</b>: spend-threshold incentive, e.g. 10% off above their average basket",
      "<b>Personalised picks</b> from the products and categories they already buy",
      "<b>Timing</b>: send 3 to 4 weeks after their last order, before they drift"]),
    (0, "Occasional", "#94A3B8", "#EEF2F6", "Free nurture only", "Mostly one-off or quiet buyers. Paid offers rarely pay back here.",
     "Earn the next order cheaply and move them up to Promising",
     ["<b>Lapsing regulars</b> (2+ orders): one win-back message with a time-limited offer",
      "<b>One-time buyers</b>: automated welcome-back email with best-sellers, no discount",
      "<b>Ask why</b>: a short survey to learn why they stopped",
      "<b>Stop paid outreach</b> after one attempt if there is no response"]),
]
SEG = {x[1]: x for x in SEGMENTS}
SEG_ORDER = [x[1] for x in SEGMENTS]
SEG_COLOR = {x[1]: x[2] for x in SEGMENTS}
LEVEL = {x[1]: x[0] for x in SEGMENTS}
TIER = {"Loyal": "Top tier", "Promising": "Middle tier", "Occasional": "Bottom tier"}


def segment(p, hi, lo):
    return np.select([p >= hi, p >= lo], ["Loyal", "Promising"], "Occasional")


# ---------------------------------------------------------------- loading
@st.cache_resource
def load_models():
    meta = json.loads((ART / "meta.json").read_text())
    models = {n: joblib.load(ART / f"{n.replace(' ', '_').lower()}.joblib") for n in ("Random Forest", "Logistic Regression")}
    return models, meta


@st.cache_data
def load_bundled() -> pd.DataFrame:
    return pd.read_pickle(ART / "clean_transactions.pkl")


@st.cache_data
def sample_bytes() -> bytes:
    return SAMPLE.read_bytes() if SAMPLE.exists() else b""


@st.cache_data
def load_uploaded(data: bytes, name: str) -> pd.DataFrame:
    suffix = Path(name).suffix.lower()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as fh:
        fh.write(data)
        path = fh.name
    return clean_transactions(load_raw(path))[0]


@st.cache_data
def snapshot_table(tx: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    return build_snapshot(tx, snapshot)


@st.cache_data
def orders_to_reach(feats: pd.DataFrame, targets: np.ndarray, model_name: str, max_k: int = 6) -> np.ndarray:
    """Model what-if: fewest extra orders (1..max_k) that lift each customer's likelihood to its target.

    Each extra order adds one order at the customer's average basket and makes the last purchase recent.
    """
    model = load_models()[0][model_name]
    out = np.full(len(feats), np.nan)
    f = feats["frequency"].clip(lower=1)
    for k in range(1, max_k + 1):
        X = feats.copy()
        X["frequency"] = f + k
        X["monetary"] = feats["monetary"] * (f + k) / f
        X["total_quantity"] = feats["total_quantity"] * (f + k) / f
        X["avg_order_value"] = X["monetary"] / X["frequency"]
        X["recency_days"] = np.minimum(feats["recency_days"], 7)
        p = model.predict_proba(X[config.FEATURES])[:, 1]
        out = np.where(np.isnan(out) & (p >= targets), k, out)
    return out


if not (ART / "meta.json").exists():
    st.error("Model files not found. Run `python app/train_demo_models.py` first.")
    st.stop()
models, meta = load_models()

# ---------------------------------------------------------------- sidebar
main_note = st.empty()   # main-area messages raised while the sidebar is being built


def file_columns(data: bytes, name: str) -> list[str]:
    import io
    try:
        if Path(name).suffix.lower() in (".xlsx", ".xls"):
            return [str(c) for c in pd.read_excel(io.BytesIO(data), nrows=0).columns]
        return [str(c) for c in pd.read_csv(io.BytesIO(data), nrows=0, encoding="latin-1").columns]
    except Exception:  # noqa: BLE001
        return []


def upload_help(extra: str = "", found: list[str] | None = None):
    rows = "".join(f"<li>{'✅' if (found is not None and c in found) else ('❌' if found is not None else '•')} <code>{c}</code></li>"
                   for c in config.RAW_COLUMNS)
    with main_note.container():
        st.markdown(f"<div class='howto' style='max-width:760px'><h4>Upload your transactions</h4>{extra}"
                    "Use the uploader in the sidebar (CSV or Excel). One row per product line, with these columns:"
                    f"<ul style='columns:2;margin:8px 0;list-style:none;padding-left:0'>{rows}</ul>"
                    "Include each customer's full purchase history, because <i>days since first purchase</i> is measured from your file. "
                    "The model is not retrained: it scores your customers with the model trained on UCI Online Retail.<br><br>"
                    "Want to try it first? Download the sample CSV from the sidebar and upload it.</div>", unsafe_allow_html=True)
    st.stop()


with st.sidebar:
    st.markdown("<div class='logo'><div class='mark'>🛒</div><div><div class='name'>Repeat Purchase Predictor</div>"
                "<div class='tag'>Customer retention planner</div></div></div>", unsafe_allow_html=True)

    st.markdown("<div class='step'>1 · Data source</div>", unsafe_allow_html=True)
    source = st.radio("Data source", ["Use sample data", "Upload a CSV or Excel file"], label_visibility="collapsed",
                      help="Sample data = the UCI Online Retail transactions the model was built on.")
    if source.startswith("Upload"):
        up = st.file_uploader("Transaction file", type=["csv", "xlsx"], label_visibility="collapsed",
                              help="One row per product line. Required columns: " + ", ".join(config.RAW_COLUMNS) + ".")
        if SAMPLE.exists():
            st.download_button("Download sample CSV (UCI Online Retail)", sample_bytes(), file_name=SAMPLE.name, mime="text/csv", width="stretch")
        if up is None:
            upload_help()
        cols_found = file_columns(up.getvalue(), up.name)
        if cols_found and set(config.RAW_COLUMNS) - set(cols_found):
            upload_help(f"<div class='gap' style='--bg:#FDECEC;margin:0 0 10px'><b>{up.name}</b> is missing some required columns "
                        "(❌ below). Rename them to match, then upload again.</div>", cols_found)
        try:
            with st.spinner("Reading and cleaning your file…"):
                tx = load_uploaded(up.getvalue(), up.name)
        except Exception as exc:  # noqa: BLE001
            upload_help(f"<div class='gap' style='--bg:#FDECEC;margin:0 0 10px'>Could not read <b>{up.name}</b>: {exc}</div>", cols_found or None)
        data_label = up.name
    else:
        tx = load_bundled()
        data_label = "UCI Online Retail sample"

    first, last = tx["InvoiceDate"].min(), tx["InvoiceDate"].max()
    months = pd.date_range((first + pd.Timedelta(days=90)).to_period("M").to_timestamp() + pd.offsets.MonthBegin(1),
                           last.normalize(), freq="MS")
    if len(months) == 0:
        upload_help("<div class='gap' style='--bg:#FDECEC;margin:0 0 10px'>The file needs at least 90 days of transactions "
                    "before a prediction date, plus some time after it.</div>", list(config.RAW_COLUMNS))
    default_idx = list(months).index(pd.Timestamp("2011-11-01")) if pd.Timestamp("2011-11-01") in months else len(months) - 1

    st.markdown("<div class='step'>2 · Prediction date</div>", unsafe_allow_html=True)
    snap = st.selectbox("**Prediction date**", months, index=default_idx, format_func=lambda d: d.strftime("%d %b %Y"),
                        help="Customers who bought in the 90 days before this date are scored on their chance of buying again in the 30 days after it.")
    eff_date = st.empty()

    st.markdown("<div class='step'>3 · Campaign settings</div>", unsafe_allow_html=True)
    top_pct = st.slider("**Contact capacity** · % of customers your team can contact", 5, 50, 10, step=5, format="%d%%",
                        help="Your campaign capacity. The app picks this share of customers, most likely buyers first, as the priority contact list.")
    upgrade_focus = st.toggle("**Upgrade focus** · spend the contact list on Promising customers", value=False, key="upgrade",
                              help="Off: the contact list holds your most likely buyers, so Loyal customers come first (keep track of the base). "
                                   "On: the whole contact list goes to Promising customers, closest to Loyal first (grow the base). "
                                   "Loyal reminders and Occasional nurture emails are automated either way.")
    eff_contact = st.empty()
    tier_hi = st.slider("**Loyal threshold** · top tier starts at this likelihood", 50, 95, 80, step=5, format="%d%%",
                        help="Customers at or above this likelihood buy anyway, so they get a reminder, not a discount.") / 100
    eff_hi = st.empty()
    tier_lo = st.slider("**Occasional threshold** · bottom tier is below this likelihood", 5, 50, 30, step=5, format="%d%%",
                        help="Below this likelihood, offers rarely pay off. These customers only get free, automated messages.") / 100
    tier_lo = min(tier_lo, tier_hi - 0.05)
    eff_lo = st.empty()
    with st.expander("Model"):
        model_name = st.selectbox("Prediction model", ["Random Forest", "Logistic Regression"],
                                  help="Both were tuned on the same data. Random Forest is the default.")
        st.caption("Trained on the UCI Online Retail dataset (UK online gift retailer): Mar–Sep 2011 for training, "
                   "Oct 2011 for tuning, Nov 2011 for the final test. Uploaded files are scored with this model, not retrained.")

# ---------------------------------------------------------------- scoring
model = models[model_name]
thr = meta[model_name]["threshold"]
when = pd.Timestamp(snap)
snap_df = snapshot_table(tx, when)
X = snap_df[config.FEATURES]
snap_df = snap_df.assign(probability=model.predict_proba(X)[:, 1])
snap_df = snap_df.sort_values("probability", ascending=False, kind="stable").reset_index(drop=True)
snap_df.insert(0, "rank", np.arange(1, len(snap_df) + 1))
n_contact = int(np.ceil(len(snap_df) * top_pct / 100))
snap_df["contact"] = snap_df["rank"] <= n_contact
snap_df["segment"] = segment(snap_df.probability.to_numpy(), tier_hi, tier_lo)
snap_df["level"] = snap_df.segment.map(LEVEL)
snap_df["next_step"] = snap_df.segment.map({x[1]: x[4] for x in SEGMENTS})
next_target = snap_df.segment.map({"Promising": tier_hi, "Occasional": tier_lo}).fillna(np.inf).to_numpy()
snap_df["orders_to_next_level"] = orders_to_reach(snap_df[config.FEATURES], next_target, model_name)
label_complete = when + pd.Timedelta(days=30) <= last + pd.Timedelta(days=1)
counts = snap_df.segment.value_counts().reindex(SEG_ORDER, fill_value=0)

# per-customer suggested action and priority within each tier
_seg, _p, _k = snap_df.segment, snap_df.probability, snap_df.orders_to_next_level
_big = snap_df.monetary >= snap_df.loc[_seg == "Loyal", "monetary"].quantile(0.75) if counts["Loyal"] else False
snap_df["suggested_action"] = np.select(
    [(_seg == "Loyal") & (_p < tier_hi + 0.05), (_seg == "Loyal") & _big, _seg == "Loyal",
     (_seg == "Promising") & (_k == 1), (_seg == "Promising") & (_k == 2), _seg == "Promising",
     (_seg == "Occasional") & (snap_df.frequency >= 2)],
    ["Reminder first: close to the cut-off", "Account check-in (top spender)", "Restock reminder",
     "Bundle offer: 1 order from Loyal", "Bundle or volume price: 2 orders from Loyal", "Spend-threshold offer",
     "Win-back message, time-limited offer"],
    "Welcome-back email, no discount")
# Loyal: most at risk first · Promising: closest to Loyal first · Occasional: lapsing regulars first
snap_df["_prio"] = np.where(_seg == "Loyal", _p, np.where(_seg == "Promising", _k.fillna(99) - _p / 10,
                            -(snap_df.frequency >= 2).astype(float) - _p / 10))


snap_df["top_likely"] = snap_df["contact"]          # likelihood ranking, used for model checks
if upgrade_focus:
    _up = snap_df[snap_df.segment == "Promising"].sort_values(["_prio", "rank"], kind="stable").index[:n_contact]
    snap_df["contact"] = snap_df.index.isin(_up)


def tier_list(name: str) -> pd.DataFrame:
    """Customers of one tier in the order the team should contact them."""
    g = snap_df[snap_df.segment == name].sort_values(["_prio", "rank"], kind="stable").copy()
    g.insert(0, "priority", np.arange(1, len(g) + 1))
    return g


LIST_COLS = {"priority": st.column_config.NumberColumn("#", width="small"),
             "rank": st.column_config.NumberColumn("#", width="small"),
             "CustomerID": st.column_config.TextColumn("Customer"),
             "tier": st.column_config.TextColumn("Tier"),
             "probability": st.column_config.ProgressColumn("Likelihood to buy again", format="%.0f%%", min_value=0, max_value=100),
             "orders_to_next_level": st.column_config.NumberColumn("Orders to next tier", format="%.0f"),
             "suggested_action": st.column_config.TextColumn("Suggested action", width="large"),
             "contact": st.column_config.CheckboxColumn("In contact list"),
             "frequency": st.column_config.NumberColumn("Orders (90d)"),
             "recency_days": st.column_config.NumberColumn("Days since last order", format="%.0f"),
             "monetary": st.column_config.NumberColumn("Spend (90d)", format="£%.0f")}
TIER_DOT = {"Loyal": "🟢 Loyal · top", "Promising": "🟡 Promising · middle", "Occasional": "⚪ Occasional · bottom"}


def show_list(df: pd.DataFrame, cols: list[str], key: str, file: str, height: int = 380, search: bool = True):
    """Searchable table plus an export of exactly the rows shown."""
    view_df = df
    if search:
        q = st.text_input("Search customer ID", key=f"q_{key}", placeholder="Search customer ID", label_visibility="collapsed")
        if q.strip():
            view_df = df[df.CustomerID.astype(int).astype(str).str.contains(q.strip(), regex=False)]
    show = view_df[cols].copy()
    show["CustomerID"] = show["CustomerID"].astype(int).astype(str)
    if "segment" in show:
        show = show.rename(columns={"segment": "tier"})
        show["tier"] = show["tier"].map(TIER_DOT)
    exp = show.copy()
    show["probability"] = show["probability"] * 100
    st.dataframe(show, hide_index=True, height=height, width="stretch",
                 column_config={c: LIST_COLS[c] for c in show.columns if c in LIST_COLS})
    if "tier" in exp:
        exp["tier"] = view_df["segment"].to_numpy()
    st.download_button(f"⬇  Export these {len(exp):,} customers (CSV)", exp.to_csv(index=False).encode(),
                       file_name=f"{file}_{when:%Y%m%d}.csv", mime="text/csv", key=f"dl_{key}")


# last month's movement
prev = when - pd.DateOffset(months=1)
movement = None
if prev - pd.Timedelta(days=90) >= first.normalize():
    pdf = snapshot_table(tx, prev)
    pp = model.predict_proba(pdf[config.FEATURES])[:, 1]
    pdf = pdf.assign(prev_segment=segment(pp, tier_hi, tier_lo))
    pdf["prev_level"] = pdf.prev_segment.map(LEVEL)
    mv = pdf[["CustomerID", "prev_segment", "prev_level"]].merge(snap_df[["CustomerID", "level"]], on="CustomerID", how="left")
    mv["move"] = np.select([mv.level.isna(), mv.level > mv.prev_level, mv.level == mv.prev_level], ["Stopped buying", "Moved up", "Stayed"], "Moved down")
    movement = pd.crosstab(mv.prev_segment, mv.move, normalize="index").reindex(index=SEG_ORDER, columns=["Moved up", "Stayed", "Moved down", "Stopped buying"]).fillna(0)
    movement["Customers"] = mv.prev_segment.value_counts().reindex(SEG_ORDER).fillna(0).astype(int)

eff_date.markdown(f"<div class='effect'>Scores <b>{len(snap_df):,}</b> customers active {when - pd.Timedelta(days=90):%d %b}–{when - pd.Timedelta(days=1):%d %b %Y} "
                  f"on buying between <b>{when:%d %b}</b> and <b>{when + pd.Timedelta(days=29):%d %b %Y}</b>.</div>", unsafe_allow_html=True)
cap_split = snap_df.loc[snap_df.contact, "segment"].value_counts().reindex(SEG_ORDER, fill_value=0)
if upgrade_focus:
    n_up = int(snap_df.contact.sum())
    spare = f"<br>{n_contact - n_up:,} slots unused: every Promising customer fits" if n_up < n_contact else ""
    eff_contact.markdown(f"<div class='effect'>→ contact list of <b>{n_up:,}</b> Promising customers, closest to Loyal first{spare}</div>",
                         unsafe_allow_html=True)
else:
    eff_contact.markdown(f"<div class='effect'>→ contact list of <b>{n_contact:,}</b> customers, most likely buyers first:<br>"
                         f"<b>{cap_split['Loyal']:,}</b> Loyal · <b>{cap_split['Promising']:,}</b> Promising · <b>{cap_split['Occasional']:,}</b> Occasional</div>",
                         unsafe_allow_html=True)
eff_hi.markdown(f"<div class='effect'>→ <b>{counts['Loyal']:,}</b> Loyal customers (top tier) get reminders, not discounts</div>", unsafe_allow_html=True)
eff_lo.markdown(f"<div class='effect'>→ <b>{counts['Occasional']:,}</b> Occasional customers (bottom tier) get free messages only</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- navigation
view = st.segmented_control("View", ["Overview", "Action plan", "Model performance"], default="Overview", key="view", label_visibility="collapsed") or "Overview"
show_howto = st.sidebar.button("ⓘ  How it works", key="howto", width="stretch",
                               help="What the score means, how tiers are set, and how accurate the model is")
st.sidebar.markdown(f"<div class='context'>Data: <b>{data_label}</b><br>Prediction date: <b>{when:%d %b %Y}</b><br>"
                    f"Model: <b>{model_name}</b>, trained on UCI Online Retail (Mar–Sep 2011), tested on Nov 2011</div>", unsafe_allow_html=True)
st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- overview
if view == "Overview":
    quick = int((snap_df.orders_to_next_level == 1).sum())
    c = st.columns(4)
    kpi(c[0], "Active customers", f"{len(snap_df):,}", "bought in the last 90 days", NAVY)
    kpi(c[1], "Expected buyers", f"≈ {snap_df.probability.sum():,.0f}", f"sum of likelihoods, next 30 days ({snap_df.probability.mean():.0%})", TEAL)
    n_in = int(snap_df.contact.sum())
    kpi(c[2], "Contact list", f"{n_in:,}", ("Upgrade focus: Promising only, " if upgrade_focus else f"top {top_pct}%, ")
        + f"avg likelihood {snap_df.loc[snap_df.contact, 'probability'].mean():.0%}", AMBER)
    kpi(c[3], "Quick wins", f"{quick:,}", "one more order moves them up a tier", "#2C7FB8")

    left, right = st.columns([1, 1], gap="large")
    with left:
        section("Customers by tier", "Loyal (top) · Promising (middle) · Occasional (bottom)")
        mix = counts.rename("customers").reset_index().rename(columns={"index": "segment"})
        mix["segment"] = mix["segment"].map(lambda x: f"{x} ({TIER[x].split()[0].lower()})")
        mix["share"] = mix.customers / mix.customers.sum()
        bars = alt.Chart(mix).mark_bar(cornerRadiusEnd=4, height=40).encode(
            y=alt.Y("segment:N", sort=[f"{x} ({TIER[x].split()[0].lower()})" for x in SEG_ORDER], title=None, axis=alt.Axis(labelFontSize=13, labelColor=INK, labelLimit=220)),
            x=alt.X("customers:Q", title="Customers", scale=alt.Scale(domain=[0, float(mix.customers.max()) * 1.22])),
            color=alt.Color("segment:N", scale=alt.Scale(domain=[f"{x} ({TIER[x].split()[0].lower()})" for x in SEG_ORDER], range=[SEG_COLOR[x] for x in SEG_ORDER]), legend=None),
            tooltip=["segment", "customers", alt.Tooltip("share:Q", format=".0%")])
        txt = bars.mark_text(align="left", dx=6, color=INK, fontWeight=600).encode(text=alt.Text("label:N")).transform_calculate(
            label="format(datum.customers, ',') + '  (' + format(datum.share, '.0%') + ')'")
        st.altair_chart((bars + txt).properties(height=250).configure_view(strokeWidth=0)
                        .configure_axis(grid=False, labelColor=MUTED, titleColor=MUTED), width="stretch")
    with right:
        section("Likelihood distribution", "Dashed lines: tier cut-offs" + ("" if upgrade_focus else " · blue line: where your contact list starts"))
        dist = snap_df.assign(bin=(snap_df.probability.clip(0, 0.9999) * 20).astype(int) / 20)
        dist = dist.groupby(["bin", "segment"]).size().rename("customers").reset_index()
        dist["bin2"], dist["zero"] = dist["bin"] + 0.046, 0
        ch = alt.Chart(dist).mark_rect(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("bin:Q", title="Likelihood to buy again", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            x2="bin2:Q", y=alt.Y("customers:Q", title="Customers", stack=None), y2="zero:Q",
            color=alt.Color("segment:N", scale=alt.Scale(domain=SEG_ORDER, range=[SEG_COLOR[s] for s in SEG_ORDER]), legend=None),
            tooltip=["segment", "customers"])
        rules = alt.Chart(pd.DataFrame({"x": [tier_lo, tier_hi]})).mark_rule(strokeDash=[4, 4], color=NAVY).encode(x="x:Q")
        layers = ch + rules
        if not upgrade_focus:
            cut_p = float(snap_df.loc[snap_df.contact, "probability"].min())
            right_side = cut_p < 0.7
            cline = alt.Chart(pd.DataFrame({"x": [cut_p], "t": [f"contact list ≥ {cut_p:.0%}"]}))
            layers = layers + cline.mark_rule(color="#2C7FB8", strokeWidth=2.5).encode(x="x:Q") + cline.mark_text(
                align="left" if right_side else "right", dx=5 if right_side else -5, dy=-6, color="#2C7FB8", fontWeight=700,
                fontSize=12).encode(x="x:Q", y=alt.value(8), text="t:N")
        st.altair_chart(layers.properties(height=250).configure_view(strokeWidth=0)
                        .configure_axis(grid=False, labelColor=MUTED, titleColor=MUTED), width="stretch")

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    lists = ["Contact list", "Upgrade list · Promising"]
    which = st.segmented_control("List", lists, default=lists[1] if upgrade_focus else lists[0], key=f"olist_{upgrade_focus}",
                                 label_visibility="collapsed") or lists[0]
    if which == lists[0]:
        cl_df = snap_df[snap_df.contact]
        if upgrade_focus:
            cl_df = cl_df.sort_values(["_prio", "rank"], kind="stable")
            section("Contact list · Upgrade focus", f"{len(cl_df):,} Promising customers, closest to Loyal first. "
                    "Loyal and Occasional customers get automated messages and are not in this list.")
        else:
            cs = cl_df.segment.value_counts().reindex(SEG_ORDER, fill_value=0)
            section("Contact list", f"The {len(cl_df):,} customers your team can reach, most likely buyers first: "
                    f"🟢 {cs['Loyal']:,} Loyal to keep · 🟡 {cs['Promising']:,} Promising to upgrade · ⚪ {cs['Occasional']:,} Occasional")
        show_list(cl_df, ["rank", "CustomerID", "probability", "segment", "suggested_action", "frequency", "recency_days", "monetary"],
                  "contact", "contact_list")
    else:
        up_df = tier_list("Promising")
        section("Upgrade list · Promising customers", f"All {len(up_df):,} Promising customers, closest to Loyal first. "
                f"{int(up_df.contact.sum()):,} are in your contact list"
                + ("." if upgrade_focus else "; turn on Upgrade focus in the sidebar to give them the whole list."))
        show_list(up_df, ["priority", "CustomerID", "orders_to_next_level", "probability", "suggested_action", "contact",
                          "recency_days", "monetary"], "upgrade", "upgrade_list")
    st.caption("New here? **ⓘ How it works** in the sidebar explains the score, the tiers and how accurate the model is.")

# ---------------------------------------------------------------- action plan
if view == "Action plan":
    st.markdown(f"<div style='font-size:1.45rem;font-weight:800;color:#0F2A43'>Action plan</div>"
                f"<div class='section-sub'>Recommended actions by tier · {when:%d %b %Y}</div>", unsafe_allow_html=True)
    quick = int((snap_df.orders_to_next_level == 1).sum())
    c = st.columns(4)
    kpi(c[0], "Customers to move up", f"{len(snap_df) - counts['Loyal']:,}", "Promising and Occasional", AMBER)
    kpi(c[1], "Quick wins", f"{quick:,}", "one more order lifts them a tier", TEAL)
    kpi(c[2], "Loyal to protect", f"{counts['Loyal']:,}", "reminders only, no discount", NAVY)
    if movement is not None:
        below = movement.drop(index="Loyal")
        up_rate = float((below["Moved up"] * below["Customers"]).sum() / max(below["Customers"].sum(), 1))
        kpi(c[3], "Moved up last month", f"{up_rate:.0%}", f"of Promising and Occasional customers on {prev:%d %b %Y}", "#2C7FB8")
    else:
        kpi(c[3], "Moved up last month", "—", "needs a month of earlier data", "#2C7FB8")

    in_list = snap_df.loc[snap_df.contact]
    mode = ("Upgrade focus is on: the list goes to Promising customers, closest to Loyal first" if upgrade_focus
            else "Most likely buyers first, so Loyal customers are covered before Promising ones")
    st.markdown(f"<div class='section-title'>Your contact capacity: {n_contact:,} customers (top {top_pct}%)</div>"
                f"<div class='section-sub'>{mode}. Customers your contact list reaches in each tier:</div>",
                unsafe_allow_html=True)
    cc = st.columns(3, gap="medium")
    for col, name in zip(cc, SEG_ORDER):
        g_all = snap_df[snap_df.segment == name]
        g_in = in_list[in_list.segment == name]
        act = SEG[name][4]
        cover = len(g_in) / max(len(g_all), 1)
        extra = f" · {g_in.label.mean():.0%} of them actually bought" if (label_complete and len(g_in)) else ""
        if upgrade_focus and name != "Promising":
            act = "Automated restock reminders" if name == "Loyal" else "Automated nurture emails"
            extra = f" go to all {len(g_all):,}, outside the contact list"
        col.markdown(f"<div class='kpi' style='--a:{SEG_COLOR[name]}'><div class='l'>{name} · {TIER[name].lower()}</div>"
                     f"<div class='v'>{len(g_in):,} <span style='font-size:1rem;color:#64748B;font-weight:600'>of {len(g_all):,} ({cover:.0%})</span></div>"
                     f"<div class='s'>{act}{extra if (upgrade_focus and name != 'Promising') else ' for these customers' + extra}</div></div>", unsafe_allow_html=True)
    left_over = counts["Promising"] - int((in_list.segment == "Promising").sum())
    if left_over > 0:
        st.caption(f"{left_over:,} Promising customers are outside your capacity. "
                   + ("Raise contact capacity to reach more of them." if upgrade_focus else
                      "Turn on Upgrade focus in the sidebar to spend the list on them, or raise contact capacity.")
                   + " The list below shows who to add first.")

    def stat(v, lbl):
        return f"<div><b>{v}</b><span>{lbl}</span></div>"

    def card(name, only_list):
        lvl, nm, col, bg, act, who, goal, strat = SEG[name]
        g_all = snap_df[snap_df.segment == name]
        g = g_all[g_all.contact] if only_list else g_all
        n = len(g)
        rng = {"Loyal": f"≥ {tier_hi:.0%}", "Promising": f"{tier_lo:.0%} – {tier_hi:.0%}", "Occasional": f"< {tier_lo:.0%}"}[name]
        share = f"{n / max(len(g_all), 1):.0%} of tier" if only_list else f"{n / len(snap_df):.0%} of all"
        stats = (stat(f"{n:,}", f"customers ({share})") + stat(f"{g.probability.mean():.0%}" if n else "—", "avg likelihood")
                 + stat(f"{g.label.mean():.0%}" if (label_complete and n) else "—", "bought again")
                 + stat(f"{g.frequency.median():.0f}" if n else "—", "median orders")
                 + stat(f"£{g.monetary.median():,.0f}" if n else "—", "median spend")
                 + stat(f"{g.recency_days.median():.0f} d" if n else "—", "since last order"))
        if name == "Loyal":
            at_risk = int((g.probability < tier_hi + 0.05).sum())
            gap = (f"<b>{at_risk:,}</b> are within 5 points of the cut-off: remind them first.<br>"
                   f"Median <b>{g.n_unique_products.median():.0f}</b> different products per customer.") if n else (
                   "None of this tier is in your contact list." if only_list else "No customers in this tier.")
        else:
            k = g.orders_to_next_level
            q = int((k == 1).sum())
            target = "Loyal" if name == "Promising" else "Promising"
            if only_list and n == 0:
                gap = "None of this tier is in your contact list."
            elif k.notna().any():
                gap = (f"To reach {target}: median <b>{k.median():.0f} more order{'s' if k.median() != 1 else ''}</b> · "
                       f"<b>{q:,}</b> quick wins (1 order away)")
            else:
                gap = f"To reach {target}: more than 6 orders for most"
            if n == 0:
                pass
            elif name == "Promising":
                mid = (tier_hi + tier_lo) / 2
                close = int((g.probability >= mid).sum())
                gap += f"<br><b>{close:,}</b> close to Loyal (≥ {mid:.0%}) · <b>{n - close:,}</b> further away"
            else:
                lap = int((g.frequency >= 2).sum())
                gap += f"<br><b>{lap:,}</b> lapsing regulars (2+ orders) · <b>{n - lap:,}</b> one-time buyers"
        n_in = int(g_all.contact.sum())
        gap += f"<br>In your contact list: <b>{n_in:,}</b> of {len(g_all):,}"
        foot = ""
        if movement is not None and name in movement.index and movement.loc[name, "Customers"] > 0:
            m = movement.loc[name]
            parts = [f"<b>{m['Stayed']:.0%}</b> stayed"] if name == "Loyal" else [f"<b>{m['Moved up']:.0%}</b> moved up", f"<b>{m['Stayed']:.0%}</b> stayed"]
            if name != "Occasional":
                parts.append(f"<b>{m['Moved down']:.0%}</b> moved down")
            parts.append(f"<b>{m['Stopped buying']:.0%}</b> stopped buying")
            foot = f"<div class='foot'><span>Last month ({prev:%b}, whole tier): " + " · ".join(parts) + "</span></div>"
        lis = "".join(f"<li>{x}</li>" for x in strat)
        return (f"<div class='seg' style='--c:{col};--bg:{bg}'><span class='badge'>Likelihood {rng} · {act}</span>"
                f"<div class='tierlbl'>{TIER[nm]}</div><div class='nm'>{nm}</div><div class='who'>{who}</div><div class='stats'>{stats}</div>"
                f"<div class='goal'>🎯 {goal}</div><div class='gap'>{gap}</div>"
                f"<div class='goal' style='margin-top:10px'>Strategies</div><ul>{lis}</ul>{foot}</div>")

    st.markdown("<div class='section-title'>Tier details</div>", unsafe_allow_html=True)
    scope = st.segmented_control("Show details for", ["Whole tier", "My contact list only"], default="Whole tier", key="scope") or "Whole tier"
    only_list = scope != "Whole tier"
    cols = st.columns(3, gap="medium")
    for col, name in zip(cols, SEG_ORDER):
        col.markdown(card(name, only_list), unsafe_allow_html=True)
    st.markdown("")
    st.caption("Order gaps are model estimates. Adjust tier cut-offs and contact capacity in the sidebar.")

    section("Who to contact first", "Each tier in its own order. Loyal: closest to dropping out first · "
            "Promising: fewest orders from Loyal first · Occasional: lapsing regulars first")
    pick = st.segmented_control("Tier list", [f"{TIER_DOT[n]}" for n in SEG_ORDER], default=TIER_DOT["Promising"],
                                key="tierlist", label_visibility="collapsed") or TIER_DOT["Promising"]
    pick_name = pick.split(" ")[1]
    cols_list = ["priority", "CustomerID", "probability", "suggested_action", "contact", "recency_days", "frequency", "monetary"]
    if pick_name != "Loyal":
        cols_list.insert(2, "orders_to_next_level")
    show_list(tier_list(pick_name), cols_list, f"tier_{pick_name}", f"{pick_name.lower()}_list", height=340)
    if movement is not None:
        with st.expander(f"How customers moved between tiers, {prev:%b} → {when:%b %Y}"):
            mt = movement.copy()
            for cname in ["Moved up", "Stayed", "Moved down", "Stopped buying"]:
                mt[cname] = (mt[cname] * 100).round(0).astype(int).astype(str) + "%"
            st.dataframe(mt[["Customers", "Moved up", "Stayed", "Moved down", "Stopped buying"]], width="stretch")
            st.caption("Rows: tier one month earlier. 'Stopped buying' = no purchase in the 90 days before this date.")
    out_t = snap_df[["rank", "CustomerID", "probability", "segment", "suggested_action", "contact", "orders_to_next_level",
                     "frequency", "monetary", "recency_days"]].copy()
    out_t["CustomerID"] = out_t["CustomerID"].astype(int)
    out_t = out_t.rename(columns={"rank": "likelihood_rank", "segment": "tier", "contact": "in_contact_list"})
    st.download_button("⬇  Export full action plan, all customers (CSV)", out_t.to_csv(index=False).encode(),
                       file_name=f"action_plan_{when:%Y%m%d}.csv", mime="text/csv")

# ---------------------------------------------------------------- performance
if view == "Model performance":
    st.markdown(f"<div class='howto' style='margin-bottom:14px'><h4>About the model</h4>{model_name} trained on the UCI Online Retail dataset "
                "(Chen, 2015; a UK online gift retailer). Training snapshots Mar–Sep 2011, tuned on Oct 2011, tested once on Nov 2011: "
                "average precision 0.688 and lift 2.01× at the top 10% (Random Forest). Features use only the 90 days before the prediction date, "
                "so no future information leaks in.</div>", unsafe_allow_html=True)
    if not label_complete:
        st.warning("The 30 days after this date are not fully in the data yet, so predictions cannot be checked against outcomes.")
    else:
        y = snap_df["label"].to_numpy()
        base = y.mean()
        hit = snap_df.loc[snap_df.top_likely, "label"].mean()
        c = st.columns(4)
        kpi(c[0], "Bought again: everyone", f"{base:.0%}", "actual rate, all active customers", SLATE)
        kpi(c[1], f"Bought again: top {top_pct}%", f"{hit:.0%}", "actual rate, top-ranked customers", TEAL)
        kpi(c[2], "Lift vs random list", f"{hit / base:.2f}×", "target: at least 1.20×", AMBER)
        kpi(c[3], "Average precision", f"{average_precision_score(y, snap_df['probability']):.3f}", "ranking quality (higher is better)", NAVY)
        section("Actual repeat-purchase rate by score decile", "Decile 1 holds the 10% of customers the model scored highest")
        nb = min(10, len(snap_df))
        dec = pd.qcut(snap_df["rank"], nb, labels=[str(i) for i in range(1, nb + 1)])
        rate = snap_df.groupby(dec, observed=True)["label"].mean().rename("rate").reset_index().rename(columns={"rank": "decile"})
        bars = alt.Chart(rate).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=TEAL).encode(
            x=alt.X("decile:N", sort=None, title="Score decile (1 = highest)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("rate:Q", title="Bought again", axis=alt.Axis(format="%")), tooltip=[alt.Tooltip("rate:Q", format=".0%")])
        labels = bars.mark_text(dy=-8, color=INK, fontWeight=600).encode(text=alt.Text("rate:Q", format=".0%"))
        base_rule = alt.Chart(pd.DataFrame({"b": [base]})).mark_rule(strokeDash=[5, 4], color=NAVY).encode(y="b:Q")
        st.altair_chart((bars + labels + base_rule).properties(height=340).configure_view(strokeWidth=0)
                        .configure_axis(grid=False, labelColor=MUTED, titleColor=MUTED), width="stretch")
        st.caption(f"Dashed line: overall rate ({base:.0%}). Rates fall from left to right, so the ranking puts real buyers first.")
        seg_rate = snap_df.groupby("segment")["label"].agg(["size", "mean"]).reindex(SEG_ORDER)
        if upgrade_focus:
            st.caption("These figures always use the likelihood ranking (top customers by score), whether or not Upgrade focus is on.")
        st.markdown("**Actual repeat rate by tier:** " + " · ".join(f"{s} {r['mean']:.0%}" for s, r in seg_rate.dropna().iterrows()))

# ---------------------------------------------------------------- how it works
@st.dialog("How it works", width="large")
def how_it_works():
    st.markdown("<div class='section-sub'>What the app does, where the numbers come from, and what it cannot tell you</div>",
                unsafe_allow_html=True)
    steps = [("1 · Score", "Every customer who bought in the last 90 days gets a <b>likelihood to buy again</b> in the next 30 days, "
              "from a machine-learning model that learned from past customer behaviour."),
             ("2 · Group", "Customers are split into three tiers by that likelihood: <b>Loyal</b> (top), <b>Promising</b> (middle) "
              "and <b>Occasional</b> (bottom). You set the cut-offs in the sidebar."),
             ("3 · Act", "Each tier gets its own goal and actions, and your contact capacity decides who your team reaches first. "
              "Turn on <b>Upgrade focus</b> to spend it on Promising customers.")]
    cs = st.columns(3, gap="medium")
    for col, (h, t) in zip(cs, steps):
        col.markdown(f"<div class='howto'><h4>{h}</h4>{t}</div>", unsafe_allow_html=True)

    tier_rates = ""
    if label_complete:
        r = snap_df.groupby("segment")["label"].mean().reindex(SEG_ORDER)
        tier_rates = (f" On {when:%d %b %Y} the tiers really did behave differently: "
                      + ", ".join(f"<b>{r[n]:.0%}</b> of {n}" for n in SEG_ORDER if pd.notna(r[n])) + " customers bought again.")
    feats = "".join(f"<li>{FRIENDLY[f]}</li>" for f in config.FEATURES)
    faq = [
        ("What is the likelihood score?",
         "The model's estimate of the chance that a customer places at least one more order in the 30 days after the prediction date. "
         "70% means: of 100 customers who look like this one, about 70 usually come back within a month."),
        ("What is the score based on?",
         f"Only each customer's own purchases in the 90 days before the prediction date. No demographics, no personal data:<ul>{feats}</ul>"
         "The number of orders matters most, followed by days since the last purchase, how long they have been a customer, and spend."),
        ("How are the tiers decided?",
         f"By the likelihood score alone. Right now: <b>Loyal</b> ≥ {tier_hi:.0%}, <b>Promising</b> {tier_lo:.0%}–{tier_hi:.0%}, "
         f"<b>Occasional</b> below {tier_lo:.0%}. The defaults (80% and 30%) mark where customers buy back almost always "
         "and where they rarely do. Move the sliders to match your budget." + tier_rates),
        ("How accurate is it?",
         "The model was trained on Mar–Sep 2011 and tested once, on November 2011, on customers it had never seen. "
         "Of the top 10% it ranked highest, <b>86%</b> bought again, against <b>43%</b> of all customers: about <b>2× better</b> than "
         "picking at random. It also clearly beat a simple “most recent buyers first” rule. See the <b>Model performance</b> tab for any date "
         "with known outcomes. It is a ranking tool, not a guarantee: some high scorers will not buy."),
        ("What does “orders to next tier” mean?",
         "A what-if estimate. The app adds 1, 2, 3… orders at the customer's usual basket size to their history and re-scores them. "
         "The first number that lifts them over the next cut-off is shown. “Quick wins” need just one more order."),
        ("Why does the contact list start with Loyal customers?",
         "By default the list is ranked by likelihood, so the customers most likely to buy, and worth keeping, come first. "
         "To grow the base instead, turn on <b>Upgrade focus</b>: the list then goes to Promising customers, closest to Loyal first."),
        ("Will the suggested offers make customers buy?",
         "Not necessarily. The model predicts who is likely to buy, not who will respond to an offer. The suggested actions are "
         "sensible retail rules. To prove they work, keep a small random group with no offer and compare the two."),
        ("Does uploading my file retrain the model?",
         "No. Your file is cleaned (cancelled invoices, returns, non-product lines and rows without a customer ID are removed), turned into the same features "
         "and scored with the model trained on UCI Online Retail. Nothing is stored after you close the page."),
        ("Will it work for my shop?",
         "It learned from one UK online gift retailer in 2011, so treat scores on other data as a starting point. If the actual "
         "outcomes are in your file, the Model performance tab shows how well it ranks your customers. For long-term use, "
         "retrain it on your own history."),
    ]
    section("Common questions")
    for q, a in faq:
        with st.expander(q):
            st.markdown(f"<div style='font-size:.92rem;color:#334155'>{a}</div>", unsafe_allow_html=True)
    st.caption("Data: Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository, CC BY 4.0.")


if show_howto:
    how_it_works()
