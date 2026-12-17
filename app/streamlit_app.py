"""Streamlit demo: GST Invoice Anomaly & Fraud Detector.

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gst_fraud.gstin import STATE_CODES, validate_gstin  # noqa: E402
from gst_fraud.hsn import HSN_BY_CODE, applicable_rate, hsn_table  # noqa: E402
from gst_fraud.model import FraudModel  # noqa: E402

DATA = ROOT / "data" / "raw" / "gst_invoices.csv.gz"
MODEL = ROOT / "models" / "gst_fraud_model.joblib"
METRICS = ROOT / "reports" / "metrics.json"
FIGS = ROOT / "reports" / "figures"
SAMPLE = ROOT / "data" / "sample_upload_jan2026.csv"

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
BAND_COLORS = {"Low": "#b8d4f5", "Medium": "#7fb0ec", "High": "#257de0", "Critical": "#0f4c99"}
BAND_ORDER = ["Low", "Medium", "High", "Critical"]

st.set_page_config(page_title="GST Invoice Fraud Detector", page_icon="🧾", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 3.2rem;}
div[data-testid="stMetricValue"] {font-size: 1.6rem;}
.reason {background:#f5f7fb;border-left:3px solid #257de0;padding:6px 10px;margin:4px 0;border-radius:4px;}
</style>""", unsafe_allow_html=True)


def inr(x: float) -> str:
    """Format a rupee amount in lakh / crore."""
    if abs(x) >= 1e7:
        return f"₹{x / 1e7:,.2f} Cr"
    if abs(x) >= 1e5:
        return f"₹{x / 1e5:,.2f} L"
    return f"₹{x:,.0f}"


@st.cache_resource
def load_model() -> FraudModel:
    return FraudModel.load(MODEL)


@st.cache_data
def load_history() -> pd.DataFrame:
    return pd.read_csv(DATA, dtype={"hsn_code": str}, parse_dates=["invoice_date", "supplier_reg_date"])


@st.cache_data(show_spinner="Scoring invoices ...")
def score_history() -> pd.DataFrame:
    return load_model().score(load_history())


def reasons_block(row: pd.Series) -> None:
    rules = row.get("rule_reasons") or []
    model_r = row.get("model_reasons") or []
    if not rules and not model_r:
        st.success("No red flags found.")
    for r in rules:
        st.markdown(f"<div class='reason'>⚖️ <b>Rule</b> {r}</div>", unsafe_allow_html=True)
    for r in model_r:
        st.markdown(f"<div class='reason'>🤖 <b>Model signal</b> {r}</div>", unsafe_allow_html=True)


model = load_model()
scored = score_history()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🧾 GST Fraud Detector")
    st.caption("Rules + Isolation Forest + XGBoost on Indian B2B GST invoices")
    min_d, max_d = scored["invoice_date"].min().date(), scored["invoice_date"].max().date()
    period = st.date_input("Invoice period", value=(date(2025, 10, 1), max_d), min_value=min_d, max_value=max_d)
    sectors = st.multiselect("Sector", sorted(scored["sector"].unique()))
    states = st.multiselect("Supplier state", sorted(scored["supplier_state"].unique()))
    st.divider()
    st.caption(f"Alert threshold: **{model.threshold:.0f}** · Blend weights: "
               f"XGB {model.weights['xgb']:.2f}, IForest {model.weights['iforest']:.2f}, "
               f"Rules {model.weights['rules']:.2f}")
    st.caption("Data is synthetic and generated to mirror GST mechanics. See README.")

view = scored
if isinstance(period, tuple) and len(period) == 2:
    view = view[(view["invoice_date"].dt.date >= period[0]) & (view["invoice_date"].dt.date <= period[1])]
if sectors:
    view = view[view["sector"].isin(sectors)]
if states:
    view = view[view["supplier_state"].isin(states)]

tab_dash, tab_inv, tab_check, tab_batch, tab_gstin, tab_model = st.tabs(
    ["📊 Dashboard", "🔎 Investigate", "🧮 Check an invoice", "📤 Batch upload", "🪪 GSTIN validator",
     "📈 Model performance"])

# ------------------------------------------------------------------ dashboard
with tab_dash:
    flagged = view[view["flagged"]]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Invoices", f"{len(view):,}")
    c2.metric("Flagged for review", f"{len(flagged):,}", f"{len(flagged) / max(1, len(view)):.1%} of invoices",
              delta_color="off")
    c3.metric("Tax value at risk", inr(flagged["total_tax"].sum()))
    c4.metric("ITC claimed on flagged invoices", inr(flagged["itc_claimed"].sum()))

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Invoices by risk band")
        band = view["risk_band"].value_counts().reindex(BAND_ORDER, fill_value=0).reset_index()
        band.columns = ["band", "invoices"]
        fig = px.bar(band, x="band", y="invoices", color="band", color_discrete_map=BAND_COLORS, text="invoices",
                     log_y=True)
        fig.update_layout(showlegend=False, height=330, margin=dict(t=10, b=10), xaxis_title=None,
                          yaxis_title="Invoices (log)")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Why invoices were flagged")
        lanes = flagged["alert_lane"].replace("", "Score").value_counts().reset_index()
        lanes.columns = ["lane", "alerts"]
        fig = px.bar(lanes, y="lane", x="alerts", orientation="h", text="alerts",
                     color_discrete_sequence=[BLUE])
        fig.update_layout(height=330, margin=dict(t=10, b=10), yaxis_title=None, xaxis_title="Alerts")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Model = XGBoost/hybrid score · Hard rule = serious compliance breach · "
                   "Anomaly = unusual vs 99.5% of normal invoices")

    st.subheader("Monthly alerts")
    monthly = (view.set_index("invoice_date").resample("MS")
               .agg(invoices=("invoice_id", "count"), flagged=("flagged", "sum")).reset_index())
    fig = px.line(monthly, x="invoice_date", y="flagged", markers=True, color_discrete_sequence=[BLUE])
    fig.update_layout(height=280, margin=dict(t=10, b=10), xaxis_title=None, yaxis_title="Flagged invoices")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Highest-risk suppliers")
    sup = (view.groupby(["supplier_gstin", "supplier_name", "supplier_state"])
           .agg(invoices=("invoice_id", "count"), flagged=("flagged", "sum"), avg_risk=("risk_score", "mean"),
                tax_at_risk=("total_tax", lambda s: s[view.loc[s.index, "flagged"]].sum()))
           .reset_index())
    sup = sup[sup["flagged"] > 0].sort_values(["tax_at_risk"], ascending=False).head(15)
    sup["tax_at_risk"] = sup["tax_at_risk"].map(inr)
    sup["avg_risk"] = sup["avg_risk"].round(1)
    st.dataframe(sup, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ investigate
with tab_inv:
    c1, c2, c3 = st.columns([1, 1, 2])
    bands = c1.multiselect("Risk band", BAND_ORDER, default=["High", "Critical"])
    lane = c2.selectbox("Alert lane", ["Any", "Model", "Hard rule", "Anomaly"])
    query = c3.text_input("Search GSTIN, supplier, buyer or invoice no.")
    inv = view[view["risk_band"].isin(bands)] if bands else view
    if lane != "Any":
        inv = inv[inv["alert_lane"] == lane]
    if query:
        q = query.strip().lower()
        inv = inv[inv[["supplier_gstin", "buyer_gstin", "supplier_name", "buyer_name", "invoice_no"]]
                  .apply(lambda c: c.str.lower().str.contains(q, regex=False)).any(axis=1)]
    inv = inv.sort_values("risk_score", ascending=False)
    st.caption(f"{len(inv):,} invoices match")
    cols = ["invoice_id", "invoice_no", "invoice_date", "supplier_name", "buyer_name", "item_description",
            "invoice_value", "risk_score", "risk_band", "alert_lane"]
    event = st.dataframe(
        inv[cols].head(500), use_container_width=True, hide_index=True, on_select="rerun",
        selection_mode="single-row",
        column_config={
            "risk_score": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%.0f"),
            "invoice_value": st.column_config.NumberColumn("Invoice value (₹)", format="%.0f"),
            "invoice_date": st.column_config.DateColumn("Date"),
        })
    rows = event.selection.rows if event and event.selection else []
    pick = inv.iloc[rows[0]] if rows else (inv.iloc[0] if len(inv) else None)
    if pick is not None:
        st.divider()
        st.subheader(f"Invoice {pick['invoice_no']}  ·  risk {pick['risk_score']:.0f} ({pick['risk_band']})")
        a, b = st.columns([1, 1])
        with a:
            st.markdown(f"**Supplier:** {pick['supplier_name']} `{pick['supplier_gstin']}` ({pick['supplier_state']})")
            st.markdown(f"**Buyer:** {pick['buyer_name']} `{pick['buyer_gstin']}` ({pick['buyer_state']})")
            st.markdown(f"**Item:** {pick['item_description']} (HSN {pick['hsn_code']}) · "
                        f"{pick['quantity']:,} {pick['unit']} @ ₹{pick['unit_price']:,.2f}")
            st.markdown(f"**Taxable:** {inr(pick['taxable_value'])} · **GST {pick['gst_rate']:.0f}%:** "
                        f"CGST {inr(pick['cgst'])}, SGST {inr(pick['sgst'])}, IGST {inr(pick['igst'])}")
            st.markdown(f"**GSTR-1 filed:** {'Yes' if pick['gstr1_filed'] else 'No'} · **In GSTR-2B:** "
                        f"{'Yes' if pick['in_gstr2b'] else 'No'} · **ITC claimed:** {inr(pick['itc_claimed'])}")
            comp = pd.DataFrame({"component": ["XGBoost probability", "Anomaly score", "Rule score"],
                                 "value": [pick["xgb_prob"], pick["anomaly_score"], pick["rule_score"]]})
            fig = px.bar(comp, x="value", y="component", orientation="h", range_x=[0, 1], text_auto=".2f",
                         color_discrete_sequence=[BLUE])
            fig.update_layout(height=200, margin=dict(t=10, b=10), xaxis_title=None, yaxis_title=None)
            st.plotly_chart(fig, use_container_width=True)
        with b:
            st.markdown("**Reason codes**")
            reasons_block(pick)
            if "fraud_type" in pick and pick["fraud_type"] != "none":
                st.info(f"Ground-truth label (synthetic data): **{pick['fraud_type'].replace('_', ' ')}**")

# ------------------------------------------------------------------ single invoice
with tab_check:
    st.markdown("Enter an invoice. It is scored together with the invoice history, so network and "
                "behaviour signals (duplicates, trade loops, supplier profile) are used too.")
    hist = load_history()
    suppliers = hist.drop_duplicates("supplier_gstin").set_index("supplier_gstin")
    with st.form("check"):
        c1, c2, c3 = st.columns(3)
        s_gstin = c1.selectbox("Supplier GSTIN", suppliers.index,
                               format_func=lambda g: f"{g} · {suppliers.loc[g, 'supplier_name']}")
        b_gstin = c2.text_input("Buyer GSTIN", value=hist["buyer_gstin"].iloc[0])
        inv_date = c3.date_input("Invoice date", value=date(2026, 1, 15))
        c4, c5, c6 = st.columns(3)
        hsn = c4.selectbox("HSN / SAC", list(HSN_BY_CODE), format_func=lambda c: f"{c} · {HSN_BY_CODE[c].description}")
        qty = c5.number_input("Quantity", min_value=0.01, value=100.0)
        price = c6.number_input("Unit price (₹)", min_value=0.01, value=float(HSN_BY_CODE[hsn].base_price))
        c7, c8, c9 = st.columns(3)
        notified = applicable_rate(hsn, inv_date)
        rate = c7.selectbox("GST rate charged (%)", [0, 5, 12, 18, 28, 40],
                            index=[0, 5, 12, 18, 28, 40].index(int(notified)))
        tax_type = c8.radio("Tax charged as", ["Auto (by place of supply)", "CGST + SGST", "IGST"], index=0)
        eway = c9.text_input("E-way bill no. (blank if none)", value="")
        c10, c11, c12 = st.columns(3)
        filed = c10.checkbox("Supplier filed GSTR-1", value=True)
        in2b = c11.checkbox("Appears in buyer's GSTR-2B", value=True)
        itc_mult = c12.slider("ITC claimed (x tax charged)", 0.0, 3.0, 1.0, 0.1)
        submitted = st.form_submit_button("Score invoice", type="primary")
    if submitted:
        s = suppliers.loc[s_gstin]
        b_check = validate_gstin(b_gstin)
        buyer_state = b_check.state_name or STATE_CODES.get(b_gstin[:2], s["supplier_state"])
        taxable = round(qty * price, 2)
        tax = round(taxable * rate / 100, 2)
        intra = s["supplier_state"] == buyer_state
        use_igst = (not intra) if tax_type.startswith("Auto") else tax_type == "IGST"
        row = {
            "invoice_id": "NEW0000001", "invoice_no": "NEW/25-26/00001", "invoice_date": pd.Timestamp(inv_date),
            "supplier_gstin": s_gstin, "supplier_name": s["supplier_name"], "supplier_state": s["supplier_state"],
            "supplier_reg_date": s["supplier_reg_date"], "buyer_gstin": b_gstin.strip().upper(), "buyer_name": "-",
            "buyer_state": buyer_state, "place_of_supply": buyer_state,
            "supply_type": "Intra-State" if intra else "Inter-State", "hsn_code": hsn,
            "item_description": HSN_BY_CODE[hsn].description, "sector": HSN_BY_CODE[hsn].sector,
            "quantity": qty, "unit": HSN_BY_CODE[hsn].unit, "unit_price": price, "taxable_value": taxable,
            "gst_rate": rate, "cgst": 0.0 if use_igst else tax / 2, "sgst": 0.0 if use_igst else tax / 2,
            "igst": tax if use_igst else 0.0, "total_tax": tax, "invoice_value": taxable + tax,
            "eway_bill_no": eway or None, "gstr1_filed": filed, "gstr1_filing_delay_days": 0 if filed else pd.NA,
            "in_gstr2b": in2b, "itc_claimed": round(tax * itc_mult, 2),
        }
        batch = pd.concat([hist.drop(columns=["is_fraud", "fraud_type"]), pd.DataFrame([row])], ignore_index=True)
        with st.spinner("Scoring ..."):
            res = model.score(batch).iloc[-1]
        a, b = st.columns([1, 2])
        a.metric("Risk score", f"{res['risk_score']:.0f} / 100", res["risk_band"], delta_color="off")
        a.metric("Decision", "🚩 Review" if res["flagged"] else "✅ Pass")
        if rate != notified:
            a.warning(f"Notified rate for HSN {hsn} on {inv_date:%d-%b-%Y} is {notified:.0f}%.")
        with b:
            st.markdown("**Reason codes**")
            reasons_block(res)

# ------------------------------------------------------------------ batch upload
with tab_batch:
    st.markdown("Upload a CSV of invoices in the same schema as the dataset (labels not needed). "
                "Include at least a few weeks of history so behaviour features are meaningful.")
    st.download_button("Download a sample file (Jan 2026, unlabelled)", SAMPLE.read_bytes(),
                       file_name=SAMPLE.name, mime="text/csv")
    up = st.file_uploader("Invoice CSV", type=["csv"])
    if up is not None:
        try:
            raw = pd.read_csv(up, dtype={"hsn_code": str}, parse_dates=["invoice_date", "supplier_reg_date"])
            with st.spinner(f"Scoring {len(raw):,} invoices ..."):
                res = model.score(raw)
        except Exception as exc:  # show schema problems to the user instead of a stack trace
            st.error(f"Could not score this file: {exc}")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Invoices", f"{len(res):,}")
            c2.metric("Flagged", f"{int(res['flagged'].sum()):,}")
            c3.metric("Tax at risk", inr(res.loc[res["flagged"], "total_tax"].sum()))
            res = res.sort_values("risk_score", ascending=False)
            out = res.copy()
            for c in ("rule_reasons", "model_reasons"):
                out[c] = out[c].map(lambda v: " | ".join(v))
            st.dataframe(out[["invoice_no", "invoice_date", "supplier_name", "buyer_name", "invoice_value",
                              "risk_score", "risk_band", "alert_lane", "rule_reasons", "model_reasons"]].head(1000),
                         use_container_width=True, hide_index=True)
            st.download_button("Download scored CSV", out.to_csv(index=False).encode(), "scored_invoices.csv",
                               "text/csv")

# ------------------------------------------------------------------ gstin
with tab_gstin:
    st.markdown("Checks format, state code and the mod-36 check character of a GSTIN.")
    g = st.text_input("GSTIN", value="27AAPFU0939F1ZV")
    if g:
        r = validate_gstin(g)
        (st.success if r.is_valid else st.error)(f"{r.gstin}: {r.reason}")
        st.json({k: v for k, v in r.as_dict().items() if k != "gstin"})
    with st.expander("HSN / SAC reference table used for rate checks"):
        st.dataframe(hsn_table(), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ model
with tab_model:
    metrics = json.loads(METRICS.read_text())
    ds = metrics["dataset"]
    st.markdown(f"Temporal split: trained on **{ds['train_period']}**, tested on **{ds['test_period']}** "
                f"({ds['test_invoices']:,} invoices never seen in training).")
    tbl = pd.DataFrame(metrics["models"]).T[["roc_auc", "pr_auc", "precision", "recall", "f1",
                                              "precision_at_top_2pct"]]
    st.dataframe(tbl.style.format("{:.3f}"), use_container_width=True)
    c1, c2 = st.columns(2)
    c1.image(str(FIGS / "pr_curves.png"))
    c2.image(str(FIGS / "recall_by_type.png"))
    c1.image(str(FIGS / "feature_importance.png"))
    c2.image(str(FIGS / "risk_distribution.png"))
    if "unseen_pattern_experiment" in metrics:
        st.subheader("Can it catch a fraud pattern it was never trained on?")
        st.dataframe(pd.DataFrame(metrics["unseen_pattern_experiment"]), use_container_width=True, hide_index=True)
