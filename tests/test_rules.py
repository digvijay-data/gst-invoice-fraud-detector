import pandas as pd

from gst_fraud.rules import evaluate_rules, rule_reasons, rule_score


def _invoice(**kw):
    base = dict(invoice_id="I1", invoice_no="A/25-26/00001", invoice_date=pd.Timestamp("2026-01-10"),
                supplier_gstin="27AAPFU0939F1ZV", buyer_gstin="27AAPFU0939F1ZV", supplier_state="Maharashtra",
                place_of_supply="Maharashtra", hsn_code="1905", taxable_value=10000.0, gst_rate=5.0,
                cgst=250.0, sgst=250.0, igst=0.0, invoice_value=10500.0, eway_bill_no=None,
                in_gstr2b=True, itc_claimed=500.0)
    base.update(kw)
    return base


def test_clean_invoice_has_no_flags():
    flags = evaluate_rules(pd.DataFrame([_invoice()]))
    assert not flags.iloc[0].any()
    assert rule_score(flags).iloc[0] == 0


def test_each_rule_fires():
    rows = [
        _invoice(gst_rate=18.0, cgst=900.0, sgst=900.0),                       # pre-reform rate after reform
        _invoice(cgst=0.0, sgst=0.0, igst=500.0),                              # IGST intra-state
        _invoice(cgst=300.0),                                                  # arithmetic error
        _invoice(taxable_value=60000.0, cgst=1500.0, sgst=1500.0, invoice_value=63000.0),  # no e-way bill
        _invoice(in_gstr2b=False),                                             # ITC without 2B
        _invoice(itc_claimed=1500.0),                                          # excess ITC
        _invoice(buyer_gstin="27AAPFU0939F1ZX"),                               # bad checksum
    ]
    flags = evaluate_rules(pd.DataFrame(rows))
    expected = ["rate_mismatch", "tax_type_mismatch", "tax_computation_error", "missing_eway_bill",
                "itc_not_in_gstr2b", "excess_itc", "invalid_buyer_gstin"]
    for i, rule in enumerate(expected):
        assert flags.iloc[i][rule], rule
    reasons = rule_reasons(flags)
    assert any("R03" in r for r in reasons.iloc[0])


def test_split_invoicing_and_duplicates():
    split = [_invoice(invoice_id=f"S{i}", invoice_no=f"A/25-26/0001{i}", taxable_value=45000.0 + i,
                      cgst=1125.0, sgst=1125.0, invoice_value=47250.0 + i) for i in range(3)]
    dup = [_invoice(invoice_id="D1", invoice_no="A/25-26/00100", taxable_value=7000.0, cgst=175.0, sgst=175.0,
                    invoice_value=7350.0, itc_claimed=350.0),
           _invoice(invoice_id="D2", invoice_no="A/25-26/00101", invoice_date=pd.Timestamp("2026-01-20"),
                    taxable_value=7000.0, cgst=175.0, sgst=175.0, invoice_value=7350.0, itc_claimed=350.0)]
    flags = evaluate_rules(pd.DataFrame(split + dup))
    assert flags["split_invoicing"].iloc[:3].all()
    assert flags["duplicate_invoice"].tolist()[3:] == [False, True]
