import pytest

from gst_fraud.data_generator import GeneratorConfig, generate_dataset


@pytest.fixture(scope="session")
def small_df():
    cfg = GeneratorConfig(n_businesses=150, n_legit_invoices=6000, n_shell=8, n_rings=3, seed=7,
                          fraud_counts={"fake_invoice_shell": 120, "circular_trading": 90, "split_invoicing": 60,
                                        "duplicate_invoice": 60, "excess_itc_claim": 50, "rate_mismatch": 60,
                                        "tax_type_mismatch": 40, "invalid_gstin": 30, "value_inflation": 40})
    return generate_dataset(cfg)
