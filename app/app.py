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

import altair as alt  # noqa: E402

NAVY, TEAL, AMBER, SLATE, INK, MUTED = "#0F2A43", "#0E8F83", "#E3A21A", "#94A3B8", "#1F2937", "#64748B"

st.set_page_config(page_title="Repeat Purchase Predictor", page_icon="🛒", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"], .stMarkdown, .stText, button, input, label, textarea, select { font-family: 'Inter', sans-serif !important; }
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stToolbar"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent; height: 0; }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1320px; }
section[data-testid="stSidebar"] { background: #F6F8FB; border-right: 1px solid #E5EAF0; }
section[data-testid="stSidebar"] h3 { font-size: 0.78rem; letter-spacing: .08em; text-transform: uppercase; color: #64748B; margin: 1.1rem 0 .2rem; }
.hero { background: linear-gradient(120deg, #0F2A43 0%, #12405E 55%, #0E8F83 120%); border-radius: 18px; padding: 26px 32px; color: #fff;
        display: flex; justify-content: space-between; align-items: center; gap: 24px; box-shadow: 0 10px 30px rgba(15,42,67,.18); }
.hero .brand { display: flex; align-items: center; gap: 16px; }
.hero .logo { width: 52px; height: 52px; border-radius: 14px; background: rgba(255,255,255,.14); display: grid; place-items: center; font-size: 28px; }
.hero h1 { font-size: 1.75rem; font-weight: 800; margin: 0; padding: 0; color: #fff; letter-spacing: -.01em; }
.hero p { margin: 2px 0 0; color: #C9DDEA; font-size: .98rem; }
.hero .chips { display: flex; gap: 8px; flex-wrap: wrap; justify-content: flex-end; }
.chip { background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.22); padding: 6px 12px; border-radius: 999px; font-size: .85rem; white-space: nowrap; }
div[role="radiogroup"]:has(> label) { gap: 6px; }
.st-key-view div[role="radiogroup"] { background: #EEF2F6; padding: 5px; border-radius: 12px; display: inline-flex; margin: 18px 0 6px; }
.st-key-view div[role="radiogroup"] > label { padding: 8px 18px; border-radius: 9px; margin: 0 !important; cursor: pointer; }
.st-key-view div[role="radiogroup"] > label > div:first-child { display: none; }
.st-key-view div[role="radiogroup"] > label:has(input:checked) { background: #fff; box-shadow: 0 1px 4px rgba(15,42,67,.15); }
.st-key-view div[role="radiogroup"] > label:has(input:checked) p { color: #0F2A43; font-weight: 700; }
.st-key-view div[role="radiogroup"] p { font-size: .95rem; color: #475569; font-weight: 500; }
.kpi { background: #fff; border: 1px solid #E5EAF0; border-radius: 14px; padding: 16px 18px; height: 100%; box-shadow: 0 1px 2px rgba(15,42,67,.04); }
.kpi .l { font-size: .8rem; color: #64748B; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }
.kpi .v { font-size: 1.9rem; font-weight: 800; color: #0F2A43; margin-top: 4px; line-height: 1.15; }
.kpi .s { font-size: .85rem; color: #64748B; margin-top: 4px; }
.kpi.accent { border-top: 4px solid var(--a); }
.section-title { font-size: 1.15rem; font-weight: 700; color: #0F2A43; margin: 22px 0 2px; }
.section-sub { color: #64748B; font-size: .92rem; margin-bottom: 10px; }
.tier { border-radius: 16px; border: 1px solid #E5EAF0; padding: 20px 22px; background: #fff; height: 100%; position: relative; overflow: hidden; }
.tier:before { content: ""; position: absolute; left: 0; top: 0; right: 0; height: 6px; background: var(--c); }
.tier .badge { display: inline-block; color: var(--c) !important; font-size: .75rem; font-weight: 700; letter-spacing: .05em; text-transform: uppercase; color: var(--c); background: var(--bg); padding: 4px 10px; border-radius: 999px; }
.tier .act { font-size: 1.35rem; font-weight: 800; color: #0F2A43; margin: 12px 0 4px; }
.tier .why { color: #64748B; font-size: .9rem; min-height: 2.6em; }
.tier .big { font-size: 2.2rem; font-weight: 800; color: #0F2A43; margin-top: 12px; }
.tier .big span { font-size: 1rem; font-weight: 600; color: #64748B; }
.tier .row { display: flex; justify-content: space-between; border-top: 1px dashed #E5EAF0; padding: 8px 0 0; margin-top: 8px; font-size: .9rem; color: #475569; }
.tier .row b { color: #0F2A43; }
.result { border-radius: 16px; padding: 22px 24px; background: #fff; border: 1px solid #E5EAF0; border-left: 8px solid var(--c); }
.result .p { font-size: 3rem; font-weight: 800; color: #0F2A43; line-height: 1; }
.result .t { margin-top: 10px; font-size: 1.15rem; font-weight: 700; color: var(--c); }
.result ul { margin: 12px 0 0 1.1em; color: #475569; }
.stDownloadButton button, .stFormSubmitButton button { border-radius: 10px; font-weight: 600; }
[data-testid="stDataFrame"] { border: 1px solid #E5EAF0; border-radius: 12px; }
</style>
""", unsafe_allow_html=True)


def kpi(col, label, value, sub="", accent=TEAL):
    col.markdown(f"<div class='kpi accent' style='--a:{accent}'><div class='l'>{label}</div><div class='v'>{value}</div><div class='s'>{sub}</div></div>",
                 unsafe_allow_html=True)


def section(title, sub=""):
    st.markdown(f"<div class='section-title'>{title}</div>" + (f"<div class='section-sub'>{sub}</div>" if sub else ""), unsafe_allow_html=True)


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
def load_uploaded(data: bytes, name: str) -> tuple[pd.DataFrame, dict]:
    suffix = Path(name).suffix.lower()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as fh:
        fh.write(data)
        path = fh.name
    return clean_transactions(load_raw(path))


@st.cache_data
def snapshot_table(tx: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    return build_snapshot(tx, snapshot)


if not (ART / "meta.json").exists():
    st.error("Model files not found. Run `python app/train_demo_models.py` first.")
    st.stop()
models, meta = load_models()

# ---------------------------------------------------------------- sidebar: settings
with st.sidebar:
    st.markdown("<div style='font-size:1.15rem;font-weight:800;color:#0F2A43;margin-top:-8px'>Campaign settings</div>"
                "<div style='color:#64748B;font-size:.85rem'>Choose the data, date and how many customers to act on.</div>", unsafe_allow_html=True)
    st.markdown("### Data")
    source = st.radio("Transaction data", ["Built-in sample (UCI Online Retail)", "Upload my own file"], label_visibility="collapsed")
    if source.startswith("Upload"):
        up = st.file_uploader("CSV or Excel with the Online Retail columns", type=["csv", "xlsx"])
        if up is None:
            st.info("Upload a transaction file (InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country) to continue.")
            st.stop()
        tx, _ = load_uploaded(up.getvalue(), up.name)
    else:
        tx = load_bundled()
    first, last = tx["InvoiceDate"].min(), tx["InvoiceDate"].max()
    months = pd.date_range((first + pd.Timedelta(days=90)).to_period("M").to_timestamp() + pd.offsets.MonthBegin(1),
                           last.normalize(), freq="MS")
    default_idx = list(months).index(pd.Timestamp("2011-11-01")) if pd.Timestamp("2011-11-01") in months else len(months) - 1
    st.markdown("### Scoring")
    snap = st.selectbox("Scoring date", months, index=default_idx, format_func=lambda d: d.strftime("%d %b %Y"))
    model_name = st.selectbox("Prediction model", ["Random Forest", "Logistic Regression"])
    st.markdown("### Contact list")
    top_pct = st.slider("Contact list size (% of customers)", 5, 50, 10, step=5)
    st.markdown("### Action tiers")
    tier_hi = st.slider("Reminder-only from (likelihood %)", 50, 95, 80, step=5) / 100
    tier_lo = st.slider("Skip below (likelihood %)", 5, 50, 30, step=5) / 100
    tier_lo = min(tier_lo, tier_hi)
    st.caption(f"{len(tx):,} transaction lines · {first:%d %b %Y} – {last:%d %b %Y}")

# ---------------------------------------------------------------- scoring
model = models[model_name]
thr = meta[model_name]["threshold"]
snap_df = snapshot_table(tx, pd.Timestamp(snap))
X = snap_df[config.FEATURES]
snap_df = snap_df.assign(probability=model.predict_proba(X)[:, 1])
snap_df = snap_df.sort_values("probability", ascending=False, kind="stable").reset_index(drop=True)
snap_df.insert(0, "rank", np.arange(1, len(snap_df) + 1))
n_contact = int(np.ceil(len(snap_df) * top_pct / 100))
snap_df["contact"] = snap_df["rank"] <= n_contact
TIERS = [("Top", "Restock reminder", "Likely to buy anyway. Send a low-cost reminder; no discount needed.", TEAL, "#E3F4F2"),
         ("Middle", "Targeted offer", "Undecided. An incentive here is most likely to change the outcome.", AMBER, "#FDF3DE"),
         ("Bottom", "Skip for now", "Unlikely to buy soon. Save the budget for better prospects.", SLATE, "#EEF2F6")]
ACTION = {t: a for t, a, *_ in TIERS}
COLOR = {t: c for t, _, _, c, _ in TIERS}
snap_df["tier"] = np.where(snap_df["probability"] >= tier_hi, "Top", np.where(snap_df["probability"] >= tier_lo, "Middle", "Bottom"))
snap_df["action"] = snap_df["tier"].map(ACTION)
label_complete = pd.Timestamp(snap) + pd.Timedelta(days=30) <= last + pd.Timedelta(days=1)
when = pd.Timestamp(snap)

# ---------------------------------------------------------------- header
st.markdown(f"""
<div class="hero">
  <div class="brand"><div class="logo">🛒</div>
    <div><h1>Repeat Purchase Predictor</h1><p>Know who will buy again in the next 30 days, and what to do about each customer.</p></div></div>
  <div class="chips"><span class="chip">📅 {when:%d %b %Y}</span><span class="chip">🧠 {model_name}</span><span class="chip">👥 {len(snap_df):,} active customers</span></div>
</div>""", unsafe_allow_html=True)

view = st.radio("View", ["Overview", "Action plan", "Customer lookup", "Model performance"], horizontal=True, key="view", label_visibility="collapsed")


def tier_counts():
    return {t: int((snap_df.tier == t).sum()) for t, *_ in TIERS}


# ---------------------------------------------------------------- overview
if view == "Overview":
    c = st.columns(4)
    kpi(c[0], "Active customers", f"{len(snap_df):,}", "bought in the last 90 days", NAVY)
    kpi(c[1], "Expected to buy again", f"{snap_df['probability'].mean():.0%}", "average likelihood, next 30 days", TEAL)
    kpi(c[2], "Priority contact list", f"{n_contact:,}", f"top {top_pct}% by likelihood", AMBER)
    kpi(c[3], "Likelihood in list", f"{snap_df.loc[snap_df.contact, 'probability'].mean():.0%}", "average for the contact list", TEAL)

    left, right = st.columns([3, 2], gap="large")
    with left:
        section("Priority contact list", f"Highest-likelihood customers first · showing {min(n_contact, 50)} of {n_contact:,}")
        show = snap_df.loc[snap_df.contact, ["rank", "CustomerID", "probability", "action", "frequency", "recency_days", "monetary"]].head(50).copy()
        show["CustomerID"] = show["CustomerID"].astype(int).astype(str)
        show["probability"] = show["probability"] * 100
        st.dataframe(show, hide_index=True, height=430, use_container_width=True,
                     column_config={"rank": st.column_config.NumberColumn("#", width="small"),
                                    "CustomerID": st.column_config.TextColumn("Customer"),
                                    "probability": st.column_config.ProgressColumn("Likelihood to buy again", format="%.0f%%", min_value=0, max_value=100),
                                    "action": st.column_config.TextColumn("Recommended action"),
                                    "frequency": st.column_config.NumberColumn("Orders (90d)"),
                                    "recency_days": st.column_config.NumberColumn("Days since last order", format="%.0f"),
                                    "monetary": st.column_config.NumberColumn("Spend (90d)", format="£%.0f")})
    with right:
        section("Likelihood distribution", "How many customers fall at each score, coloured by action tier")
        dist = snap_df.assign(bin=(snap_df.probability.clip(0, 0.9999) * 20).astype(int) / 20)
        dist = dist.groupby(["bin", "tier"]).size().rename("customers").reset_index()
        dist["bin2"] = dist["bin"] + 0.046
        dist["zero"] = 0
        ch = alt.Chart(dist).mark_rect(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("bin:Q", title="Likelihood to buy again", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            x2="bin2:Q", y=alt.Y("customers:Q", title="Customers"), y2="zero:Q",
            color=alt.Color("tier:N", scale=alt.Scale(domain=list(COLOR), range=list(COLOR.values())), legend=alt.Legend(title=None, orient="top")),
            tooltip=["tier", "customers"])
        rules = alt.Chart(pd.DataFrame({"x": [tier_lo, tier_hi]})).mark_rule(strokeDash=[4, 4], color=NAVY).encode(x="x:Q")
        st.altair_chart((ch + rules).properties(height=400).configure_view(strokeWidth=0).configure_axis(grid=False, labelColor=MUTED, titleColor=MUTED),
                        use_container_width=True)
    out = snap_df[["rank", "CustomerID", "probability", "tier", "action", "contact"] + config.FEATURES]
    st.download_button("⬇  Export ranked customers (CSV)", out.to_csv(index=False).encode(), file_name=f"ranked_customers_{when:%Y%m%d}.csv", mime="text/csv")

# ---------------------------------------------------------------- action plan
if view == "Action plan":
    section("Tiered retention action plan",
            f"Each customer gets the cheapest action that fits their likelihood: ≥ {tier_hi:.0%} reminder only · {tier_lo:.0%}–{tier_hi:.0%} targeted offer · below {tier_lo:.0%} skip.")
    cols = st.columns(3, gap="medium")
    for col, (t, act, why, colour, bg) in zip(cols, TIERS):
        g = snap_df[snap_df.tier == t]
        rng = f"≥ {tier_hi:.0%}" if t == "Top" else (f"{tier_lo:.0%} – {tier_hi:.0%}" if t == "Middle" else f"< {tier_lo:.0%}")
        mo = g.frequency.median() if len(g) else 0
        rows = (f"<div class='row'><span>Median orders (90d)</span><b>{mo:.0f}</b></div>"
                f"<div class='row'><span>Median spend (90d)</span><b>£{(g.monetary.median() if len(g) else 0):,.0f}</b></div>")
        if label_complete and len(g):
            rows += f"<div class='row'><span>Actually bought again</span><b>{g.label.mean():.0%}</b></div>"
        col.markdown(f"<div class='tier' style='--c:{colour};--bg:{bg}'><span class='badge'>{t} tier · {rng}</span>"
                     f"<div class='act'>{act}</div><div class='why'>{why}</div>"
                     f"<div class='big'>{len(g):,} <span>customers ({len(g) / len(snap_df):.0%})</span></div>{rows}</div>", unsafe_allow_html=True)
    tc = tier_counts()
    st.markdown("")
    if label_complete:
        st.info(f"**Budget focus:** discounts go to {tc['Middle']:,} undecided customers instead of everyone. "
                f"The {tc['Top']:,} top-tier customers get a free reminder, and {tc['Bottom']:,} are skipped. "
                f"'Actually bought again' uses the real outcome in the 30 days after {when:%d %b %Y} (overall {snap_df.label.mean():.0%}).", icon="💡")
    else:
        st.info(f"**Budget focus:** discounts go to {tc['Middle']:,} undecided customers instead of everyone; "
                f"{tc['Top']:,} get a free reminder and {tc['Bottom']:,} are skipped.", icon="💡")
    out_t = snap_df[["rank", "CustomerID", "probability", "tier", "action"]].copy()
    out_t["CustomerID"] = out_t["CustomerID"].astype(int)
    st.download_button("⬇  Export action list (CSV)", out_t.to_csv(index=False).encode(), file_name=f"retention_actions_{when:%Y%m%d}.csv", mime="text/csv")

# ---------------------------------------------------------------- lookup
if view == "Customer lookup":
    section("Customer lookup", "Enter a customer's activity over the last 90 days to get their likelihood and the recommended action.")
    med = X.median()
    left, right = st.columns([3, 2], gap="large")
    with left:
        with st.form("one", border=True):
            cols = st.columns(2)
            vals = {}
            inputs = [f for f in config.FEATURES if f != "avg_order_value"]
            for i, f in enumerate(inputs):
                with cols[i % 2]:
                    if f == "is_uk":
                        vals[f] = 1 if st.selectbox(FRIENDLY[f], ["Yes", "No"]) == "Yes" else 0
                    else:
                        vals[f] = float(st.number_input(FRIENDLY[f], min_value=1 if f == "frequency" else 0,
                                                        value=int(max(round(med[f]), 1 if f == "frequency" else 0)), step=1))
            vals["avg_order_value"] = 0.0
            go = st.form_submit_button("Predict", type="primary", use_container_width=True)
    with right:
        if go:
            row = pd.DataFrame([vals])[config.FEATURES]
            row["avg_order_value"] = row["monetary"] / row["frequency"].clip(lower=1)
            p = float(model.predict_proba(row)[:, 1][0])
            pct = float((snap_df["probability"] < p).mean())
            tier = "Top" if p >= tier_hi else ("Middle" if p >= tier_lo else "Bottom")
            follow = "Above the follow-up threshold" if p >= thr else "Below the follow-up threshold"
            st.markdown(f"<div class='result' style='--c:{COLOR[tier]}'><div style='color:#64748B;font-weight:600;font-size:.85rem;text-transform:uppercase;letter-spacing:.04em'>Likelihood to buy again (30 days)</div>"
                        f"<div class='p'>{p:.0%}</div><div class='t'>{tier} tier → {ACTION[tier]}</div><ul>"
                        f"<li>Higher than <b>{pct:.0%}</b> of the {len(snap_df):,} active customers</li>"
                        f"<li>{follow} ({thr:.0%})</li>"
                        f"<li>Average order value used: <b>£{row['avg_order_value'].iloc[0]:,.0f}</b></li></ul></div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='result' style='--c:#CBD5E1'><div class='p' style='color:#CBD5E1'>—</div>"
                        "<div class='t' style='color:#64748B'>Fill in the form and press Predict</div></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- performance
if view == "Model performance":
    if not label_complete:
        st.warning("The 30 days after this date are not fully in the data yet, so results cannot be checked.")
    else:
        y = snap_df["label"].to_numpy()
        base = y.mean()
        hit = snap_df.loc[snap_df.contact, "label"].mean()
        c = st.columns(4)
        kpi(c[0], "Bought again: everyone", f"{base:.0%}", "actual rate, all active customers", SLATE)
        kpi(c[1], f"Bought again: top {top_pct}%", f"{hit:.0%}", "actual rate in the contact list", TEAL)
        kpi(c[2], "Lift vs random list", f"{hit / base:.2f}×", "target: at least 1.20×", AMBER)
        kpi(c[3], "Average precision", f"{average_precision_score(y, snap_df['probability']):.3f}", "ranking quality (higher is better)", NAVY)
        section("Actual repeat-purchase rate by score decile", "Decile 1 holds the 10% of customers the model scored highest")
        dec = pd.qcut(snap_df["rank"], 10, labels=[str(i) for i in range(1, 11)])
        rate = snap_df.groupby(dec, observed=True)["label"].mean().rename("rate").reset_index().rename(columns={"rank": "decile"})
        bars = alt.Chart(rate).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=TEAL).encode(
            x=alt.X("decile:N", sort=None, title="Score decile (1 = highest)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("rate:Q", title="Bought again", axis=alt.Axis(format="%")), tooltip=[alt.Tooltip("rate:Q", format=".0%")])
        labels = bars.mark_text(dy=-8, color=INK, fontWeight=600).encode(text=alt.Text("rate:Q", format=".0%"))
        base_rule = alt.Chart(pd.DataFrame({"b": [base]})).mark_rule(strokeDash=[5, 4], color=NAVY).encode(y="b:Q")
        st.altair_chart((bars + labels + base_rule).properties(height=360).configure_view(strokeWidth=0)
                        .configure_axis(grid=False, labelColor=MUTED, titleColor=MUTED), use_container_width=True)
        st.caption(f"Dashed line: overall rate ({base:.0%}). Rates fall from left to right, so the ranking puts real buyers first.")
