import numpy as np

from gst_fraud.data_generator import FRAUD_TYPES
from gst_fraud.gstin import is_valid_gstin


def test_schema_and_labels(small_df):
    df = small_df
    assert df["invoice_id"].is_unique
    assert set(df["fraud_type"]) == set(FRAUD_TYPES) | {"none"}
    assert (df["is_fraud"] == (df["fraud_type"] != "none")).all()
    assert 0.03 < df["is_fraud"].mean() < 0.15


def test_tax_arithmetic_for_legit_invoices(small_df):
    legit = small_df[small_df["fraud_type"] == "none"]
    expected = legit["taxable_value"] * legit["gst_rate"] / 100
    assert np.allclose(legit["total_tax"], expected, atol=1.5)
    intra = legit["supplier_state"] == legit["place_of_supply"]
    assert (legit.loc[intra, "igst"] == 0).all()
    assert (legit.loc[~intra, "cgst"] + legit.loc[~intra, "sgst"] == 0).all()


def test_legit_gstins_valid(small_df):
    legit = small_df[small_df["fraud_type"] != "invalid_gstin"]
    assert legit["supplier_gstin"].map(is_valid_gstin).all()
    assert legit["buyer_gstin"].map(is_valid_gstin).all()


def test_reproducible():
    from gst_fraud.data_generator import GeneratorConfig, generate_dataset
    cfg = GeneratorConfig(n_businesses=60, n_legit_invoices=500, n_shell=3, n_rings=2, seed=1,
                          fraud_counts={k: 10 for k in FRAUD_TYPES})
    a, b = generate_dataset(cfg), generate_dataset(cfg)
    assert a.equals(b)
