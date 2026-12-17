import random

import pytest

from gst_fraud.gstin import compute_check_char, corrupt_gstin, make_gstin, random_pan, validate_gstin


def test_known_valid_gstin():
    r = validate_gstin("27AAPFU0939F1ZV")
    assert r.is_valid
    assert r.state_name == "Maharashtra"
    assert r.entity_type == "Firm / LLP"


@pytest.mark.parametrize("bad, reason", [
    ("27AAPFU0939F1ZX", "Checksum mismatch"),
    ("99AAPFU0939F1ZV", "Unknown state code"),
    ("27AAPFU0939F1Z", "Invalid format"),
    ("", "Invalid format"),
    (None, "Invalid format"),
])
def test_invalid_gstins(bad, reason):
    r = validate_gstin(bad)
    assert not r.is_valid
    assert r.reason == reason


def test_generated_gstins_are_valid_and_corruption_breaks_them():
    rng = random.Random(0)
    for _ in range(200):
        g = make_gstin("29", random_pan(rng))
        assert validate_gstin(g).is_valid
        assert not validate_gstin(corrupt_gstin(g, rng)).is_valid


def test_check_char_requires_14_chars():
    with pytest.raises(ValueError):
        compute_check_char("27AAPFU0939F1")


def test_lowercase_input_is_normalised():
    assert validate_gstin(" 27aapfu0939f1zv ").is_valid
