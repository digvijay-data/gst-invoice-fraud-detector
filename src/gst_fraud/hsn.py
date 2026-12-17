"""HSN / SAC reference table with date-aware GST rates.

GST rates in India were rationalised by the 56th GST Council meeting
("GST 2.0"), effective 22 September 2025: most goods moved to two slabs (5% and
18%) with a 40% slab for sin / luxury goods.  The table below is an
*illustrative subset* used to generate and validate synthetic data. It is not a
tax reference; always confirm rates against the official CBIC notifications.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

GST_2_0_EFFECTIVE = date(2025, 9, 22)


@dataclass(frozen=True)
class HSNItem:
    code: str
    description: str
    sector: str
    unit: str
    base_price: float  # typical price per unit in INR, used to simulate quantities and prices
    rate_before: float  # % GST before 22-Sep-2025
    rate_after: float  # % GST from 22-Sep-2025
    is_service: bool = False


HSN_ITEMS: list[HSNItem] = [
    # Food & FMCG
    HSNItem("1006", "Rice (packaged, branded)", "Food & FMCG", "KG", 62, 5, 5),
    HSNItem("1701", "Sugar", "Food & FMCG", "KG", 44, 5, 5),
    HSNItem("0902", "Tea", "Food & FMCG", "KG", 380, 5, 5),
    HSNItem("1512", "Sunflower oil", "Food & FMCG", "LTR", 140, 5, 5),
    HSNItem("0405", "Butter and ghee", "Food & FMCG", "KG", 560, 12, 5),
    HSNItem("0406", "Cheese", "Food & FMCG", "KG", 720, 12, 5),
    HSNItem("1902", "Pasta and noodles", "Food & FMCG", "KG", 150, 12, 5),
    HSNItem("1905", "Biscuits", "Food & FMCG", "KG", 180, 18, 5),
    HSNItem("1806", "Chocolate products", "Food & FMCG", "KG", 650, 18, 5),
    HSNItem("2202", "Aerated beverages", "Food & FMCG", "LTR", 45, 28, 40),
    HSNItem("3401", "Toilet soap", "Food & FMCG", "KG", 210, 18, 5),
    HSNItem("3306", "Toothpaste", "Food & FMCG", "KG", 320, 18, 5),
    # Electronics & appliances
    HSNItem("8415", "Air conditioners", "Electronics", "NOS", 34000, 28, 18),
    HSNItem("8528", "LED televisions (>32 inch)", "Electronics", "NOS", 28000, 28, 18),
    HSNItem("8517", "Mobile phones", "Electronics", "NOS", 15000, 18, 18),
    HSNItem("8471", "Laptops and computers", "Electronics", "NOS", 52000, 18, 18),
    # Construction & metals
    HSNItem("2523", "Portland cement", "Construction", "BAG", 380, 28, 18),
    HSNItem("7214", "Steel TMT bars", "Construction", "MT", 56000, 18, 18),
    HSNItem("7403", "Refined copper cathodes", "Construction", "KG", 820, 18, 18),
    # Automobile
    HSNItem("8711", "Motorcycles (<=350cc)", "Automobile", "NOS", 85000, 28, 18),
    HSNItem("8701", "Tractors", "Automobile", "NOS", 650000, 12, 5),
    HSNItem("4011", "Pneumatic tyres", "Automobile", "NOS", 4200, 28, 18),
    # Services (SAC)
    HSNItem("998314", "IT consulting & software services", "Services", "HRS", 2200, 18, 18, True),
    HSNItem("998521", "Manpower supply services", "Services", "NOS", 21000, 18, 18, True),
    HSNItem("996511", "Goods transport (GTA, forward charge)", "Services", "TRP", 18000, 12, 18, True),
    HSNItem("998596", "Event management services", "Services", "NOS", 95000, 18, 18, True),
]

HSN_BY_CODE: dict[str, HSNItem] = {item.code: item for item in HSN_ITEMS}

SECTORS = sorted({item.sector for item in HSN_ITEMS})


def applicable_rate(hsn_code: str, invoice_date) -> float | None:
    """Return the GST rate (%) applicable to an HSN/SAC code on a given date."""
    item = HSN_BY_CODE.get(str(hsn_code))
    if item is None:
        return None
    d = pd.Timestamp(invoice_date).date()
    return item.rate_after if d >= GST_2_0_EFFECTIVE else item.rate_before


def applicable_rates(hsn_codes: pd.Series, invoice_dates: pd.Series) -> pd.Series:
    """Vectorised version of :func:`applicable_rate`."""
    before = hsn_codes.astype(str).map({k: v.rate_before for k, v in HSN_BY_CODE.items()})
    after = hsn_codes.astype(str).map({k: v.rate_after for k, v in HSN_BY_CODE.items()})
    is_after = pd.to_datetime(invoice_dates) >= pd.Timestamp(GST_2_0_EFFECTIVE)
    return after.where(is_after, before)


def hsn_table() -> pd.DataFrame:
    return pd.DataFrame([item.__dict__ for item in HSN_ITEMS])
