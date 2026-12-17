"""Deterministic GST compliance checks.

Each rule is a red flag a GST officer or an auditor would check first. Rules are
explainable and cheap, so they run before (and alongside) the ML model and also
produce human-readable reason codes for every flagged invoice.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .gstin import is_valid_gstin
from .hsn import HSN_BY_CODE, applicable_rates

EWAY_BILL_THRESHOLD = 50_000


@dataclass(frozen=True)
class Rule:
    code: str
    name: str
    description: str
    weight: float


RULES: list[Rule] = [
    Rule("R01", "invalid_supplier_gstin", "Supplier GSTIN fails format/checksum validation", 0.9),
    Rule("R02", "invalid_buyer_gstin", "Buyer GSTIN fails format/checksum validation", 0.8),
    Rule("R03", "rate_mismatch", "GST rate differs from the rate notified for the HSN on the invoice date", 0.7),
    Rule("R04", "tax_type_mismatch", "IGST charged on intra-state supply, or CGST/SGST on inter-state supply", 0.7),
    Rule("R05", "tax_computation_error", "Tax amount does not equal taxable value x GST rate", 0.5),
    Rule("R06", "missing_eway_bill", "No e-way bill for movement of goods above INR 50,000", 0.5),
    Rule("R07", "itc_not_in_gstr2b", "ITC claimed but the invoice is not reflected in buyer's GSTR-2B", 0.7),
    Rule("R08", "excess_itc", "ITC claimed exceeds the tax charged on the invoice", 0.9),
    Rule("R09", "split_invoicing", "3+ same-day invoices to one buyer, each just under the e-way bill limit", 0.8),
    Rule("R10", "duplicate_invoice", "Same supplier, buyer, HSN and taxable value already invoiced earlier", 0.8),
    Rule("R11", "unknown_hsn", "HSN/SAC code not found in reference table", 0.2),
]
RULES_BY_NAME = {r.name: r for r in RULES}


def _duplicate_flags(df: pd.DataFrame) -> pd.Series:
    """True for every invoice that repeats an earlier (supplier, buyer, HSN, value) combination."""
    key = ["supplier_gstin", "buyer_gstin", "hsn_code", "taxable_value"]
    order = df.sort_values(["invoice_date", "invoice_no"]).index
    dup = df.loc[order].duplicated(subset=key, keep="first")
    return dup.reindex(df.index).fillna(False).astype(bool)


def split_invoice_group_sizes(df: pd.DataFrame) -> pd.Series:
    """For each invoice, how many same-day invoices between the same pair fall in the 40k-50k band."""
    band = df["invoice_value"].between(40_000, EWAY_BILL_THRESHOLD)
    date_key = pd.to_datetime(df["invoice_date"]).dt.date
    grp = band.groupby([df["supplier_gstin"], df["buyer_gstin"], date_key]).transform("sum")
    return grp.where(band, 0).astype(int)


def evaluate_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Return a boolean frame with one column per rule (same index as ``df``)."""
    out = pd.DataFrame(index=df.index)
    out["invalid_supplier_gstin"] = ~df["supplier_gstin"].map(is_valid_gstin)
    out["invalid_buyer_gstin"] = ~df["buyer_gstin"].map(is_valid_gstin)

    expected_rate = applicable_rates(df["hsn_code"], df["invoice_date"])
    out["unknown_hsn"] = expected_rate.isna()
    out["rate_mismatch"] = expected_rate.notna() & (df["gst_rate"] != expected_rate)

    intra = df["supplier_state"] == df["place_of_supply"]
    out["tax_type_mismatch"] = (intra & (df["igst"] > 0)) | (~intra & ((df["cgst"] + df["sgst"]) > 0))

    expected_tax = df["taxable_value"] * df["gst_rate"] / 100
    actual_tax = df["cgst"] + df["sgst"] + df["igst"]
    out["tax_computation_error"] = (expected_tax - actual_tax).abs() > 2.0

    is_goods = ~df["hsn_code"].astype(str).map(lambda c: HSN_BY_CODE[c].is_service if c in HSN_BY_CODE else False)
    no_eway = df["eway_bill_no"].isna() | (df["eway_bill_no"].astype(str).str.strip().isin(["", "nan", "None"]))
    out["missing_eway_bill"] = is_goods & (df["invoice_value"] > EWAY_BILL_THRESHOLD) & no_eway

    in_2b = df["in_gstr2b"].astype(bool)
    out["itc_not_in_gstr2b"] = (~in_2b) & (df["itc_claimed"] > 0)
    out["excess_itc"] = df["itc_claimed"] > actual_tax + 1.0

    out["split_invoicing"] = (split_invoice_group_sizes(df) >= 3) & no_eway
    out["duplicate_invoice"] = _duplicate_flags(df)
    return out.astype(bool)


def rule_score(flags: pd.DataFrame) -> pd.Series:
    """Combine rule hits into a 0-1 score: 1 - prod(1 - weight) over triggered rules."""
    keep = np.ones(len(flags))
    for rule in RULES:
        if rule.name in flags:
            keep *= np.where(flags[rule.name].to_numpy(), 1 - rule.weight, 1.0)
    return pd.Series(1 - keep, index=flags.index, name="rule_score")


def rule_reasons(flags: pd.DataFrame) -> pd.Series:
    """Human-readable list of triggered rule codes and descriptions per invoice."""
    names = [r.name for r in RULES if r.name in flags]
    arr = flags[names].to_numpy()

    def describe(row) -> list[str]:
        return [f"{RULES_BY_NAME[n].code}: {RULES_BY_NAME[n].description}" for n, hit in zip(names, row) if hit]

    return pd.Series([describe(r) for r in arr], index=flags.index, name="rule_reasons")
