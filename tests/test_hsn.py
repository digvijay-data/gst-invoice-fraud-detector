from gst_fraud.hsn import applicable_rate


def test_rate_changes_on_gst_2_0_date():
    assert applicable_rate("1905", "2025-09-21") == 18  # biscuits before
    assert applicable_rate("1905", "2025-09-22") == 5   # biscuits after
    assert applicable_rate("8415", "2026-01-01") == 18  # ACs moved from 28% to 18%
    assert applicable_rate("2202", "2026-01-01") == 40  # aerated drinks to the 40% slab


def test_unchanged_and_unknown_codes():
    assert applicable_rate("8517", "2024-05-01") == applicable_rate("8517", "2026-01-01") == 18
    assert applicable_rate("0000", "2025-01-01") is None
