"""GSTIN (Goods and Services Tax Identification Number) utilities.

A GSTIN is 15 characters long:

    27  AAPFU0939F  1  Z  V
    |   |           |  |  └── check character (mod-36 checksum)
    |   |           |  └───── default 'Z'
    |   |           └──────── entity number for the same PAN in the state (1-9, A-Z)
    |   └──────────────────── PAN of the business
    └──────────────────────── state code

The check character uses the standard mod-36 algorithm published by GSTN.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

GSTIN_REGEX = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")

# State / UT codes used in GSTIN (subset of the official list covering all major states).
STATE_CODES: dict[str, str] = {
    "01": "Jammu and Kashmir",
    "02": "Himachal Pradesh",
    "03": "Punjab",
    "04": "Chandigarh",
    "05": "Uttarakhand",
    "06": "Haryana",
    "07": "Delhi",
    "08": "Rajasthan",
    "09": "Uttar Pradesh",
    "10": "Bihar",
    "18": "Assam",
    "19": "West Bengal",
    "20": "Jharkhand",
    "21": "Odisha",
    "22": "Chhattisgarh",
    "23": "Madhya Pradesh",
    "24": "Gujarat",
    "27": "Maharashtra",
    "29": "Karnataka",
    "30": "Goa",
    "32": "Kerala",
    "33": "Tamil Nadu",
    "36": "Telangana",
    "37": "Andhra Pradesh",
}

# 4th character of a PAN describes the holder type.
PAN_ENTITY_TYPES: dict[str, str] = {
    "C": "Company",
    "P": "Individual / Proprietor",
    "F": "Firm / LLP",
    "H": "Hindu Undivided Family",
    "A": "Association of Persons",
    "T": "Trust",
}


def compute_check_char(gstin14: str) -> str:
    """Return the mod-36 check character for the first 14 characters of a GSTIN."""
    if len(gstin14) != 14:
        raise ValueError("Expected the first 14 characters of a GSTIN")
    total = 0
    for i, ch in enumerate(gstin14.upper()):
        value = CHARSET.index(ch)
        product = value * (2 if i % 2 else 1)
        total += product // 36 + product % 36
    return CHARSET[(36 - total % 36) % 36]


@dataclass(frozen=True)
class GSTINCheck:
    gstin: str
    is_valid: bool
    format_ok: bool
    checksum_ok: bool
    state_code: str | None
    state_name: str | None
    pan: str | None
    entity_type: str | None
    reason: str

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def validate_gstin(gstin: str | None) -> GSTINCheck:
    """Validate format, state code and checksum of a GSTIN."""
    g = (gstin or "").strip().upper()
    if not GSTIN_REGEX.match(g):
        return GSTINCheck(g, False, False, False, None, None, None, None, "Invalid format")
    state_code, pan = g[:2], g[2:12]
    state_name = STATE_CODES.get(state_code)
    entity_type = PAN_ENTITY_TYPES.get(pan[3], "Other")
    checksum_ok = compute_check_char(g[:14]) == g[14]
    if state_name is None:
        return GSTINCheck(g, False, True, checksum_ok, state_code, None, pan, entity_type,
                          "Unknown state code")
    if not checksum_ok:
        return GSTINCheck(g, False, True, False, state_code, state_name, pan, entity_type,
                          "Checksum mismatch")
    return GSTINCheck(g, True, True, True, state_code, state_name, pan, entity_type, "Valid")


def is_valid_gstin(gstin: str | None) -> bool:
    return validate_gstin(gstin).is_valid


def random_pan(rng: random.Random, entity_char: str | None = None) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    entity_char = entity_char or rng.choice("CCCCPPPFFH")
    return (
        "".join(rng.choice(letters) for _ in range(3))
        + entity_char
        + rng.choice(letters)
        + f"{rng.randint(0, 9999):04d}"
        + rng.choice(letters)
    )


def make_gstin(state_code: str, pan: str, entity_no: str = "1") -> str:
    body = f"{state_code}{pan}{entity_no}Z"
    return body + compute_check_char(body)


def corrupt_gstin(gstin: str, rng: random.Random) -> str:
    """Return a GSTIN with a valid format but a wrong check character."""
    wrong = [c for c in CHARSET if c != gstin[14]]
    return gstin[:14] + rng.choice(wrong)
