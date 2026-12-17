"""Feature engineering: turn raw invoices into fraud signals.

Features fall into four families:

1. **Compliance** – outputs of the rule engine (GSTIN, rate, tax type, e-way bill, ITC).
2. **Invoice** – value, rounding, timing, price versus the market price for the HSN.
3. **Entity behaviour** – supplier age, volume, customer base, purchases vs sales
   (shell firms sell without buying), filing discipline.
4. **Network** – reciprocal trade and same-HSN trade cycles (circular trading).

Batch features (counts, cycles) are computed over the frame being scored, so a
batch should contain a reasonable history (e.g. a month or more of invoices).
"""

from __future__ import annotations

from collections import defaultdict

import networkx as nx
import numpy as np
import pandas as pd

from .hsn import HSN_BY_CODE, applicable_rates
from .rules import evaluate_rules, rule_score, split_invoice_group_sizes

FEATURES: list[str] = [
    # compliance
    "supplier_gstin_invalid", "buyer_gstin_invalid", "rate_diff", "tax_type_mismatch",
    "tax_calc_error", "missing_eway_bill", "itc_not_in_gstr2b", "itc_ratio", "rule_score",
    # invoice
    "log_taxable_value", "gst_rate", "is_inter_state", "is_round_amount", "near_eway_threshold",
    "is_sunday", "price_vs_market", "split_group_size", "prior_duplicate_count", "duplicate_gap_days",
    # entity behaviour
    "supplier_age_days", "gstr1_filed", "filing_delay_days", "supplier_invoice_count",
    "supplier_unique_buyers", "supplier_purchase_sale_ratio", "supplier_value_cv",
    "supplier_median_log_value", "value_vs_supplier_median", "supplier_not_filed_share",
    "buyer_supplier_count", "pair_invoice_count", "pair_share_of_supplier",
    # network
    "reciprocal_trade", "hsn_cycle_count", "cycle_value_similarity",
]

FEATURE_LABELS: dict[str, str] = {
    "supplier_gstin_invalid": "Supplier GSTIN invalid",
    "buyer_gstin_invalid": "Buyer GSTIN invalid",
    "rate_diff": "GST rate differs from notified rate",
    "tax_type_mismatch": "Wrong tax type (IGST vs CGST/SGST)",
    "tax_calc_error": "Tax amount mis-computed",
    "missing_eway_bill": "E-way bill missing",
    "itc_not_in_gstr2b": "ITC claimed without GSTR-2B match",
    "itc_ratio": "ITC claimed vs tax charged",
    "rule_score": "Compliance rule score",
    "log_taxable_value": "Invoice size",
    "gst_rate": "GST rate",
    "is_inter_state": "Inter-state supply",
    "is_round_amount": "Round-figure amount",
    "near_eway_threshold": "Value just below e-way bill limit",
    "is_sunday": "Invoice dated on Sunday",
    "price_vs_market": "Unit price vs market price for HSN",
    "split_group_size": "Same-day split invoices",
    "prior_duplicate_count": "Repeat of an earlier invoice",
    "duplicate_gap_days": "Days since the identical earlier invoice",
    "supplier_age_days": "Supplier registration age",
    "gstr1_filed": "Supplier filed GSTR-1",
    "filing_delay_days": "GSTR-1 filing delay",
    "supplier_invoice_count": "Supplier invoice volume",
    "supplier_unique_buyers": "Supplier customer base size",
    "supplier_purchase_sale_ratio": "Supplier purchases vs sales",
    "supplier_value_cv": "Variability of supplier invoice values",
    "supplier_median_log_value": "Supplier typical invoice size",
    "value_vs_supplier_median": "Invoice size vs supplier's usual",
    "supplier_not_filed_share": "Share of supplier invoices not filed",
    "buyer_supplier_count": "Buyer's number of suppliers",
    "pair_invoice_count": "Invoices between this supplier-buyer pair",
    "pair_share_of_supplier": "Pair's share of supplier sales",
    "reciprocal_trade": "Buyer also sells back to supplier",
    "hsn_cycle_count": "Part of a same-HSN trade loop",
    "cycle_value_similarity": "Similar values around trade loop",
}


def fit_reference(df: pd.DataFrame) -> dict:
    """Learn reference statistics (market unit price per HSN) from training data."""
    unit = df["unit_price"].where(df["unit_price"] > 0)
    med = unit.groupby(df["hsn_code"].astype(str)).median()
    ref = {k: float(v) for k, v in med.items()}
    for code, item in HSN_BY_CODE.items():
        ref.setdefault(code, float(item.base_price))
    return {"hsn_median_price": ref}


def _cycle_features(df: pd.DataFrame, max_len: int = 5) -> tuple[pd.Series, pd.Series]:
    """Count short same-HSN trade cycles that each supplier->buyer edge belongs to.

    Circular trading moves the same goods around a loop of related firms with
    near-identical values. For every HSN we build a directed graph of
    supplier->buyer trade, enumerate cycles up to ``max_len`` hops, and score how
    similar the traded values are along each cycle (1 = identical).
    """
    edge_value = (df.groupby(["hsn_code", "supplier_gstin", "buyer_gstin"])["taxable_value"]
                  .median())
    cycle_count: dict[tuple, int] = defaultdict(int)
    cycle_sim: dict[tuple, float] = defaultdict(float)
    for hsn, sub in edge_value.groupby(level=0):
        g = nx.DiGraph()
        for (_, s, b), v in sub.items():
            if s != b:
                g.add_edge(s, b, value=v)
        if g.number_of_edges() < 2:
            continue
        for cycle in nx.simple_cycles(g, length_bound=max_len):
            if len(cycle) < 2:
                continue
            edges = [(cycle[i], cycle[(i + 1) % len(cycle)]) for i in range(len(cycle))]
            values = np.array([g.edges[e]["value"] for e in edges])
            sim = float(values.min() / values.max()) if values.max() > 0 else 0.0
            for s, b in edges:
                key = (hsn, s, b)
                cycle_count[key] += 1
                cycle_sim[key] = max(cycle_sim[key], sim)
    keys = list(zip(df["hsn_code"], df["supplier_gstin"], df["buyer_gstin"]))
    counts = pd.Series([cycle_count.get(k, 0) for k in keys], index=df.index)
    sims = pd.Series([cycle_sim.get(k, 0.0) for k in keys], index=df.index)
    return counts, sims


def build_features(df: pd.DataFrame, reference: dict | None = None) -> pd.DataFrame:
    """Compute the model feature matrix (same index as ``df``)."""
    df = df.copy()
    df["hsn_code"] = df["hsn_code"].astype(str)
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["supplier_reg_date"] = pd.to_datetime(df["supplier_reg_date"])
    reference = reference or fit_reference(df)
    flags = evaluate_rules(df)
    X = pd.DataFrame(index=df.index)

    # --- compliance
    X["supplier_gstin_invalid"] = flags["invalid_supplier_gstin"].astype(int)
    X["buyer_gstin_invalid"] = flags["invalid_buyer_gstin"].astype(int)
    expected = applicable_rates(df["hsn_code"], df["invoice_date"])
    X["rate_diff"] = (df["gst_rate"] - expected).fillna(0.0)
    X["tax_type_mismatch"] = flags["tax_type_mismatch"].astype(int)
    actual_tax = df["cgst"] + df["sgst"] + df["igst"]
    X["tax_calc_error"] = (df["taxable_value"] * df["gst_rate"] / 100 - actual_tax).abs()
    X["missing_eway_bill"] = flags["missing_eway_bill"].astype(int)
    X["itc_not_in_gstr2b"] = flags["itc_not_in_gstr2b"].astype(int)
    X["itc_ratio"] = (df["itc_claimed"] / actual_tax.replace(0, np.nan)).fillna(0.0).clip(0, 10)
    X["rule_score"] = rule_score(flags)

    # --- invoice
    X["log_taxable_value"] = np.log1p(df["taxable_value"].clip(lower=0))
    X["gst_rate"] = df["gst_rate"]
    X["is_inter_state"] = (df["supplier_state"] != df["place_of_supply"]).astype(int)
    tv = df["taxable_value"]
    X["is_round_amount"] = (((tv >= 10_000) & (tv % 1000 == 0)) | ((tv >= 100_000) & (tv % 10_000 == 0))).astype(int)
    X["near_eway_threshold"] = df["invoice_value"].between(40_000, 50_000).astype(int)
    X["is_sunday"] = (df["invoice_date"].dt.dayofweek == 6).astype(int)
    market = df["hsn_code"].map(reference["hsn_median_price"]).astype(float)
    X["price_vs_market"] = np.log((df["unit_price"].clip(lower=0.01) / market).fillna(1.0))
    X["split_group_size"] = split_invoice_group_sizes(df)
    key = ["supplier_gstin", "buyer_gstin", "hsn_code", "taxable_value"]
    ordered = df.sort_values(["invoice_date", "invoice_no"])
    X["prior_duplicate_count"] = ordered.groupby(key).cumcount().reindex(df.index)
    first_seen = ordered.groupby(key)["invoice_date"].transform("min").reindex(df.index)
    gap = (df["invoice_date"] - first_seen).dt.days
    X["duplicate_gap_days"] = gap.where(X["prior_duplicate_count"] > 0, -1)

    # --- entity behaviour
    X["supplier_age_days"] = (df["invoice_date"] - df["supplier_reg_date"]).dt.days.clip(lower=0)
    X["gstr1_filed"] = df["gstr1_filed"].astype(int)
    X["filing_delay_days"] = pd.to_numeric(df["gstr1_filing_delay_days"], errors="coerce").fillna(-1)
    sup = df.groupby("supplier_gstin")
    X["supplier_invoice_count"] = sup["invoice_id"].transform("count")
    X["supplier_unique_buyers"] = sup["buyer_gstin"].transform("nunique")
    purchases = df.groupby("buyer_gstin")["taxable_value"].sum()
    sales = sup["taxable_value"].sum()
    ratio = (purchases.reindex(sales.index).fillna(0) / sales).clip(0, 5)
    X["supplier_purchase_sale_ratio"] = df["supplier_gstin"].map(ratio)
    logv = np.log1p(df["taxable_value"].clip(lower=0))
    X["supplier_value_cv"] = (sup["taxable_value"].transform("std") / sup["taxable_value"].transform("mean")).fillna(0)
    X["supplier_median_log_value"] = logv.groupby(df["supplier_gstin"]).transform("median")
    X["value_vs_supplier_median"] = logv - X["supplier_median_log_value"]
    X["supplier_not_filed_share"] = (1 - df["gstr1_filed"].astype(int)).groupby(df["supplier_gstin"]).transform("mean")
    X["buyer_supplier_count"] = df.groupby("buyer_gstin")["supplier_gstin"].transform("nunique")
    pair = df.groupby(["supplier_gstin", "buyer_gstin"])
    X["pair_invoice_count"] = pair["invoice_id"].transform("count")
    X["pair_share_of_supplier"] = X["pair_invoice_count"] / X["supplier_invoice_count"]

    # --- network
    edges = set(zip(df["supplier_gstin"], df["buyer_gstin"]))
    X["reciprocal_trade"] = [int((b, s) in edges) for s, b in zip(df["supplier_gstin"], df["buyer_gstin"])]
    X["hsn_cycle_count"], X["cycle_value_similarity"] = _cycle_features(df)

    return X[FEATURES].astype(float)
