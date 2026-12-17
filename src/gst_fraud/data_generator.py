"""Synthetic generator for Indian GST B2B invoice data with labelled fraud patterns.

Real GST invoice data is confidential (it sits with GSTN and the tax
departments), so this module simulates a realistic market of businesses and two
financial years of B2B invoices (FY 2024-25 and FY 2025-26). The simulation
follows real GST mechanics:

* valid GSTINs with the official mod-36 checksum and state codes
* CGST + SGST for intra-state supply, IGST for inter-state supply
* date-aware GST rates, including the GST 2.0 rate change of 22-Sep-2025
* e-way bills for movement of goods above INR 50,000
* GSTR-1 filing by the supplier and auto-population into the buyer's GSTR-2B,
  which governs how much input tax credit (ITC) the buyer may claim

On top of the legitimate trade it injects nine fraud / non-compliance patterns
seen in GST enforcement cases (fake invoices from shell firms, circular trading,
split invoicing to dodge e-way bills, duplicate invoices, excess ITC claims,
wrong rates, wrong tax type, invalid GSTINs and value inflation). It also adds
honest noise (late filings, round amounts, weekend invoices, rounding errors)
so that no single rule separates fraud from normal business.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .gstin import STATE_CODES, corrupt_gstin, make_gstin, random_pan
from .hsn import HSN_BY_CODE, HSN_ITEMS, applicable_rate

START_DATE = date(2024, 4, 1)
END_DATE = date(2026, 3, 31)
EWAY_BILL_THRESHOLD = 50_000

FRAUD_TYPES = [
    "fake_invoice_shell",
    "circular_trading",
    "split_invoicing",
    "duplicate_invoice",
    "excess_itc_claim",
    "rate_mismatch",
    "tax_type_mismatch",
    "invalid_gstin",
    "value_inflation",
]

# Weighted towards industrial states, as real GST registrations are.
STATE_WEIGHTS = {
    "27": 14, "24": 10, "29": 9, "33": 9, "07": 8, "09": 8, "36": 6, "19": 5, "08": 5,
    "06": 5, "23": 4, "32": 3, "37": 3, "03": 3, "21": 2, "10": 2, "22": 1, "20": 1,
    "05": 1, "02": 1, "18": 1, "30": 1, "04": 1, "01": 1,
}

_NAME_A = ["Shree", "Sai", "Om", "Balaji", "Krishna", "Ganesh", "Laxmi", "Surya", "Ganga",
           "Annapurna", "Navkar", "Vinayak", "Tirupati", "Kaveri", "Narmada", "Aarav",
           "Siddhi", "Riddhi", "Shubh", "Mangal", "Akshar", "Vardhman", "Pragati", "Unnati",
           "Sahyadri", "Nilgiri", "Deccan", "Indus", "Sapphire", "Evergreen"]
_NAME_B = {
    "Food & FMCG": ["Agro Foods", "Food Products", "Consumer Goods", "Dairy", "Distributors",
                    "Foods", "Provisions", "FMCG Traders"],
    "Electronics": ["Electronics", "Appliances", "Digital", "Infosystems", "Tech Traders"],
    "Construction": ["Steel", "Cement Agencies", "Metals", "Infra Supplies", "Building Materials"],
    "Automobile": ["Motors", "Auto Agencies", "Tyres", "Automobiles", "Farm Equipments"],
    "Services": ["Infotech", "Consultants", "Logistics", "Manpower Services", "Events",
                 "Business Solutions"],
}
_SUFFIX = {"C": "Pvt Ltd", "P": "", "F": "LLP", "H": "& Sons", "A": "Associates", "T": "Trust"}


@dataclass
class Business:
    gstin: str
    name: str
    state_code: str
    sector: str
    reg_date: date
    scale: float
    kind: str = "regular"  # regular | shell | ring
    customers: list[int] = field(default_factory=list)
    inv_seq: int = 0
    prefix: str = ""


@dataclass
class GeneratorConfig:
    n_businesses: int = 650
    n_legit_invoices: int = 38_000
    n_shell: int = 28
    n_rings: int = 7
    seed: int = 42
    fraud_counts: dict[str, int] = field(default_factory=lambda: {
        "fake_invoice_shell": 650,
        "circular_trading": 420,
        "split_invoicing": 360,
        "duplicate_invoice": 300,
        "excess_itc_claim": 260,
        "rate_mismatch": 300,
        "tax_type_mismatch": 200,
        "invalid_gstin": 160,
        "value_inflation": 220,
    })


class GSTInvoiceGenerator:
    def __init__(self, config: GeneratorConfig | None = None):
        self.cfg = config or GeneratorConfig()
        self.rng = random.Random(self.cfg.seed)
        self.np_rng = np.random.default_rng(self.cfg.seed)
        self.businesses: list[Business] = []
        self.rows: list[dict] = []
        self._used_gstins: set[str] = set()
        self._items_by_sector: dict[str, list] = {}
        for item in HSN_ITEMS:
            self._items_by_sector.setdefault(item.sector, []).append(item)

    # ------------------------------------------------------------------ entities
    def _new_business(self, kind: str, sector: str | None = None,
                      reg_date: date | None = None, state: str | None = None) -> Business:
        rng = self.rng
        state = state or rng.choices(list(STATE_WEIGHTS), weights=list(STATE_WEIGHTS.values()))[0]
        sector = sector or rng.choices(
            ["Food & FMCG", "Electronics", "Construction", "Automobile", "Services"],
            weights=[34, 18, 18, 12, 18])[0]
        entity_char = rng.choice("CCCCPPPFFH") if kind == "regular" else rng.choice("CCFP")
        while True:
            gstin = make_gstin(state, random_pan(rng, entity_char), rng.choice("1111112"))
            if gstin not in self._used_gstins:
                self._used_gstins.add(gstin)
                break
        name = f"{rng.choice(_NAME_A)} {rng.choice(_NAME_B[sector])} {_SUFFIX[entity_char]}".strip()
        if reg_date is None:
            reg_date = date(2017, 7, 1) + timedelta(days=rng.randint(0, 365 * 6))
        scale = float(self.np_rng.lognormal(0, 0.9))
        b = Business(gstin, name, state, sector, reg_date, scale, kind)
        b.prefix = "".join(w[0] for w in name.split()[:2]).upper()
        return b

    def _build_market(self) -> None:
        cfg, rng = self.cfg, self.rng
        for _ in range(cfg.n_businesses):
            self.businesses.append(self._new_business("regular"))
        regular_idx = list(range(len(self.businesses)))
        # Each regular business has a set of repeat customers, biased to its own state.
        for i in regular_idx:
            b = self.businesses[i]
            same_state = [j for j in regular_idx if j != i and self.businesses[j].state_code == b.state_code]
            others = [j for j in regular_idx if j != i]
            k = rng.randint(4, 18)
            n_local = int(k * rng.uniform(0.4, 0.8))
            customers = rng.sample(same_state, min(n_local, len(same_state)))
            customers += rng.sample(others, k - len(customers))
            b.customers = list(dict.fromkeys(customers))
        # Shell firms: registered recently, mostly in high-value goods sectors.
        for _ in range(cfg.n_shell):
            reg = START_DATE + timedelta(days=rng.randint(-900, 500))
            self.businesses.append(self._new_business(
                "shell", sector=rng.choice(["Electronics", "Construction", "Construction", "Services"]),
                reg_date=reg))
        # Circular trading rings: 3-5 related firms that pass invoices around in a loop.
        self.rings: list[list[int]] = []
        for _ in range(cfg.n_rings):
            size = rng.randint(3, 5)
            sector = rng.choice(["Construction", "Electronics", "Food & FMCG"])
            reg = START_DATE + timedelta(days=rng.randint(-700, 200))
            members = []
            for _ in range(size):
                self.businesses.append(self._new_business(
                    "ring", sector=sector, reg_date=reg + timedelta(days=rng.randint(0, 60))))
                members.append(len(self.businesses) - 1)
            self.rings.append(members)

    # ------------------------------------------------------------------ helpers
    def _random_date(self, start: date = START_DATE, end: date = END_DATE, weekday_bias=0.93) -> date:
        span = (end - start).days
        for _ in range(10):
            d = start + timedelta(days=self.rng.randint(0, span))
            if d.weekday() < 6 or self.rng.random() > weekday_bias:
                return d
        return d

    def _next_invoice_no(self, b: Business, d: date) -> str:
        b.inv_seq += 1
        fy = d.year if d.month >= 4 else d.year - 1
        return f"{b.prefix}/{str(fy)[2:]}-{str(fy + 1)[2:]}/{b.inv_seq:05d}"

    def _eway_no(self) -> str:
        return str(self.rng.randint(10**11, 10**12 - 1))

    def _make_row(self, supplier: Business, buyer: Business, d: date, item, quantity: float,
                  unit_price: float, *, rate: float | None = None, force_igst: bool | None = None,
                  fraud_type: str | None = None) -> dict:
        rng = self.rng
        taxable = round(quantity * unit_price, 2)
        rate = applicable_rate(item.code, d) if rate is None else rate
        intra = supplier.state_code == buyer.state_code
        use_igst = (not intra) if force_igst is None else force_igst
        tax = round(taxable * rate / 100, 2)
        if use_igst:
            cgst = sgst = 0.0
            igst = tax
        else:
            cgst = sgst = round(tax / 2, 2)
            igst = 0.0
        total_tax = round(cgst + sgst + igst, 2)
        invoice_value = round(taxable + total_tax, 2)
        needs_eway = (not item.is_service) and invoice_value > EWAY_BILL_THRESHOLD
        eway = self._eway_no() if needs_eway and rng.random() > 0.015 else None
        filed = rng.random() < 0.985
        delay = int(max(0, self.np_rng.gamma(1.2, 3.0) - 2)) if filed else None
        if filed and rng.random() < 0.06:
            delay = rng.randint(15, 75)  # honest late filers
        # Buyers sometimes claim ITC before the supplier files (a timing difference).
        claim = total_tax if filed else (total_tax if rng.random() < 0.25 else 0.0)
        return {
            "invoice_no": self._next_invoice_no(supplier, d),
            "invoice_date": d,
            "supplier_gstin": supplier.gstin,
            "supplier_name": supplier.name,
            "supplier_state": STATE_CODES[supplier.state_code],
            "supplier_reg_date": supplier.reg_date,
            "buyer_gstin": buyer.gstin,
            "buyer_name": buyer.name,
            "buyer_state": STATE_CODES[buyer.state_code],
            "place_of_supply": STATE_CODES[buyer.state_code],
            "supply_type": "Intra-State" if intra else "Inter-State",
            "hsn_code": item.code,
            "item_description": item.description,
            "sector": item.sector,
            "quantity": round(quantity, 2),
            "unit": item.unit,
            "unit_price": round(unit_price, 2),
            "taxable_value": taxable,
            "gst_rate": rate,
            "cgst": cgst,
            "sgst": sgst,
            "igst": igst,
            "total_tax": total_tax,
            "invoice_value": invoice_value,
            "eway_bill_no": eway,
            "gstr1_filed": filed,
            "gstr1_filing_delay_days": delay,
            "in_gstr2b": filed,
            "itc_claimed": round(claim, 2),
            "is_fraud": int(fraud_type is not None),
            "fraud_type": fraud_type or "none",
        }

    def _typical_quantity(self, item, supplier: Business) -> float:
        target_value = float(self.np_rng.lognormal(np.log(60_000), 1.0)) * supplier.scale
        q = max(1.0, target_value / item.base_price)
        if item.unit in ("NOS", "MT", "TRP"):
            q = max(1, round(q))
        return q

    def _price(self, item, spread=0.12) -> float:
        return item.base_price * float(self.np_rng.lognormal(0, spread))

    # ------------------------------------------------------------------ legit trade
    def _legit_invoices(self) -> None:
        rng = self.rng
        regular = [b for b in self.businesses if b.kind == "regular"]
        weights = [b.scale for b in regular]
        for _ in range(self.cfg.n_legit_invoices):
            supplier = rng.choices(regular, weights=weights)[0]
            buyer = self.businesses[rng.choice(supplier.customers)]
            item = rng.choice(self._items_by_sector[supplier.sector])
            d = self._random_date(max(START_DATE, supplier.reg_date))
            q = self._typical_quantity(item, supplier)
            price = self._price(item)
            if rng.random() < 0.05:  # honest round-figure pricing
                price = round(price, -1) or price
            rate = None
            item_changed = item.rate_before != item.rate_after
            if item_changed and date(2025, 9, 22) <= d <= date(2025, 11, 15) and rng.random() < 0.10:
                rate = item.rate_before  # honest transition error: still billing the pre-GST 2.0 rate
            if item.is_service and rng.random() < 0.35:  # fixed-fee / retainer billing
                q, price = 1, max(5000.0, round(q * price, -4))
            row = self._make_row(supplier, buyer, d, item, q, price, rate=rate)
            if rng.random() < 0.01 and row["cgst"] > 0:  # honest rupee-rounding difference
                row["cgst"] = round(row["cgst"] + 0.5, 2)
                row["sgst"] = round(row["sgst"] + 0.5, 2)
            self.rows.append(row)

    def _legit_noise_and_cover(self) -> None:
        """Add legitimate behaviour that superficially resembles fraud."""
        rng = self.rng
        by_gstin = {b.gstin: b for b in self.businesses}
        legit = list(self.rows)
        # Standing orders: the same quantity and price re-ordered a few weeks later.
        for src in rng.sample(legit, int(0.006 * len(legit))):
            row = dict(src)
            d = row["invoice_date"] + timedelta(days=rng.randint(7, 60))
            if d > END_DATE:
                continue
            row["invoice_date"] = d
            row["invoice_no"] = self._next_invoice_no(by_gstin[row["supplier_gstin"]], d)
            self.rows.append(row)
        # Genuine same-day multiple deliveries just under INR 50k (small retailers).
        regular = [b for b in self.businesses if b.kind == "regular" and b.sector == "Food & FMCG"]
        for _ in range(40):
            s = rng.choice(regular)
            buyer = self.businesses[rng.choice(s.customers)]
            item = rng.choice(self._items_by_sector[s.sector])
            d = self._random_date(max(START_DATE, s.reg_date))
            for _ in range(rng.randint(2, 3)):
                value = rng.uniform(38_000, 49_000) / (1 + applicable_rate(item.code, d) / 100)
                price = self._price(item)
                self.rows.append(self._make_row(s, buyer, d, item, value / price, price))
        # Shell and ring firms keep some genuine-looking cover trade with regular businesses.
        regular_all = [b for b in self.businesses if b.kind == "regular"]
        for b in self.businesses:
            if b.kind == "regular":
                continue
            n_sales = rng.randint(5, 40) if b.kind == "ring" else rng.choice([0, 0, rng.randint(3, 15)])
            n_purchases = rng.randint(5, 30) if b.kind == "ring" else rng.choice([0, rng.randint(1, 10)])
            for k in range(n_sales + n_purchases):
                other = rng.choice(regular_all)
                seller, buyer = (b, other) if k < n_sales else (other, b)
                item = rng.choice(self._items_by_sector[seller.sector])
                d = self._random_date(max(START_DATE, b.reg_date, other.reg_date))
                self.rows.append(self._make_row(seller, buyer, d, item,
                                                self._typical_quantity(item, seller), self._price(item)))

    # ------------------------------------------------------------------ fraud patterns
    def _fake_invoice_shell(self, n: int) -> None:
        rng = self.rng
        shells = [b for b in self.businesses if b.kind == "shell"]
        regular = [b for b in self.businesses if b.kind == "regular"]
        # Each shell sells to a handful of beneficiary buyers who want ITC.
        beneficiaries = {id(s): rng.sample(regular, rng.randint(2, 6)) for s in shells}
        for _ in range(n):
            s = rng.choice(shells)
            buyer = rng.choice(beneficiaries[id(s)])
            item = rng.choice(self._items_by_sector[s.sector])
            d = self._random_date(max(START_DATE, s.reg_date), weekday_bias=0.8)
            value = float(self.np_rng.lognormal(np.log(900_000), 0.8))
            if rng.random() < 0.55:
                value = round(value, -5) if value > 200_000 else round(value, -4)
            q = max(1, round(value / item.base_price))
            price = value / q
            row = self._make_row(s, buyer, d, item, q, price, fraud_type="fake_invoice_shell")
            if not item.is_service and rng.random() < 0.6:
                row["eway_bill_no"] = None  # no goods actually moved
            if rng.random() < 0.55:  # shell never files GSTR-1, but buyer still claims ITC
                row.update(gstr1_filed=False, gstr1_filing_delay_days=None, in_gstr2b=False,
                           itc_claimed=row["total_tax"])
            elif rng.random() < 0.5:
                row["gstr1_filing_delay_days"] = rng.randint(20, 120)
            if rng.random() < 0.12:  # hand-made invoices with arithmetic slips
                for k in ("cgst", "sgst", "igst"):
                    if row[k]:
                        row[k] = round(row[k] * rng.uniform(0.9, 1.1), 2)
                row["total_tax"] = round(row["cgst"] + row["sgst"] + row["igst"], 2)
                row["invoice_value"] = round(row["taxable_value"] + row["total_tax"], 2)
            self.rows.append(row)

    def _circular_trading(self, n: int) -> None:
        rng = self.rng
        per_ring = max(1, n // len(self.rings))
        for ring in self.rings:
            members = [self.businesses[i] for i in ring]
            item = rng.choice(self._items_by_sector[members[0].sector])
            base_value = float(self.np_rng.lognormal(np.log(1_500_000), 0.5))
            produced = 0
            while produced < per_ring:
                d0 = self._random_date(max(START_DATE, max(m.reg_date for m in members)))
                value = base_value * rng.uniform(0.97, 1.05)
                for k, seller in enumerate(members):
                    if produced >= per_ring:
                        break
                    buyer = members[(k + 1) % len(members)]
                    d = min(END_DATE, d0 + timedelta(days=rng.randint(0, 3) + k))
                    value *= rng.uniform(1.0, 1.03)  # small mark-up each hop
                    q = max(1, round(value / item.base_price))
                    row = self._make_row(seller, buyer, d, item, q, value / q,
                                         fraud_type="circular_trading")
                    self.rows.append(row)
                    produced += 1

    def _split_invoicing(self, n: int) -> None:
        rng = self.rng
        regular = [b for b in self.businesses if b.kind == "regular" and b.sector != "Services"]
        produced = 0
        while produced < n:
            s = rng.choice(regular)
            buyer = self.businesses[rng.choice(s.customers)]
            item = rng.choice([i for i in self._items_by_sector[s.sector] if i.base_price < 40_000])
            d = self._random_date(max(START_DATE, s.reg_date))
            for _ in range(rng.randint(3, 6)):
                target = rng.uniform(44_000, 49_900)
                rate = applicable_rate(item.code, d)
                taxable = target / (1 + rate / 100)
                price = self._price(item, 0.05)
                q = taxable / price
                if item.unit in ("NOS", "MT", "BAG"):
                    q = max(1, int(q))
                    price = taxable / q
                row = self._make_row(s, buyer, d, item, q, price, fraud_type="split_invoicing")
                row["eway_bill_no"] = None
                self.rows.append(row)
                produced += 1

    def _duplicate_invoice(self, n: int, legit_rows: list[dict]) -> None:
        rng = self.rng
        by_gstin = {b.gstin: b for b in self.businesses}
        for src in rng.sample(legit_rows, n):
            row = dict(src)
            supplier = by_gstin[row["supplier_gstin"]]
            d = min(END_DATE, row["invoice_date"] + timedelta(days=rng.randint(0, 25)))
            row["invoice_date"] = d
            row["invoice_no"] = self._next_invoice_no(supplier, d)
            row["gstr1_filed"] = rng.random() < 0.3
            row["in_gstr2b"] = row["gstr1_filed"]
            row["gstr1_filing_delay_days"] = rng.randint(0, 30) if row["gstr1_filed"] else None
            row["itc_claimed"] = row["total_tax"]
            row["is_fraud"], row["fraud_type"] = 1, "duplicate_invoice"
            self.rows.append(row)

    def _excess_itc(self, n: int) -> None:
        for row in self._sample_regular_rows(n, "excess_itc_claim"):
            if self.rng.random() < 0.5:
                row["itc_claimed"] = round(row["total_tax"] * self.rng.uniform(1.3, 3.0), 2)
            else:
                row.update(gstr1_filed=False, gstr1_filing_delay_days=None, in_gstr2b=False,
                           itc_claimed=row["total_tax"])
            self.rows.append(row)

    def _rate_mismatch(self, n: int) -> None:
        rng = self.rng
        produced = 0
        while produced < n:
            row = self._sample_regular_rows(1, "rate_mismatch")[0]
            correct = row["gst_rate"]
            item = HSN_BY_CODE[row["hsn_code"]]
            lower = [r for r in (0, 5, 12, 18) if r < correct]
            if not lower:
                continue
            # Often: charging the new lower GST 2.0 rate before 22-Sep-2025.
            if item.rate_after < item.rate_before and rng.random() < 0.5:
                wrong = item.rate_after
            else:
                wrong = rng.choice(lower)
            self._retax(row, wrong)
            self.rows.append(row)
            produced += 1

    def _tax_type_mismatch(self, n: int) -> None:
        for row in self._sample_regular_rows(n, "tax_type_mismatch"):
            intra = row["supply_type"] == "Intra-State"
            tax = row["total_tax"]
            if intra:
                row.update(cgst=0.0, sgst=0.0, igst=tax)
            else:
                row.update(cgst=round(tax / 2, 2), sgst=round(tax / 2, 2), igst=0.0)
            self.rows.append(row)

    def _invalid_gstin(self, n: int) -> None:
        for row in self._sample_regular_rows(n, "invalid_gstin"):
            key = "buyer_gstin" if self.rng.random() < 0.6 else "supplier_gstin"
            row[key] = corrupt_gstin(row[key], self.rng)
            if key == "supplier_gstin":
                row.update(gstr1_filed=False, in_gstr2b=False, gstr1_filing_delay_days=None,
                           itc_claimed=row["total_tax"])
            self.rows.append(row)

    def _value_inflation(self, n: int) -> None:
        for row in self._sample_regular_rows(n, "value_inflation"):
            factor = self.rng.uniform(3, 12)
            row["unit_price"] = round(row["unit_price"] * factor, 2)
            row["taxable_value"] = round(row["quantity"] * row["unit_price"], 2)
            self._retax(row, row["gst_rate"])
            self.rows.append(row)

    def _retax(self, row: dict, rate: float) -> None:
        tax = round(row["taxable_value"] * rate / 100, 2)
        row["gst_rate"] = rate
        if row["igst"] > 0 or (row["cgst"] == 0 and row["supply_type"] == "Inter-State"):
            row.update(cgst=0.0, sgst=0.0, igst=tax)
        else:
            row.update(cgst=round(tax / 2, 2), sgst=round(tax / 2, 2), igst=0.0)
        row["total_tax"] = round(row["cgst"] + row["sgst"] + row["igst"], 2)
        row["invoice_value"] = round(row["taxable_value"] + row["total_tax"], 2)
        row["itc_claimed"] = row["total_tax"] if row["in_gstr2b"] else 0.0
        item = HSN_BY_CODE[row["hsn_code"]]
        if not item.is_service and row["invoice_value"] > EWAY_BILL_THRESHOLD and not row["eway_bill_no"]:
            row["eway_bill_no"] = self._eway_no()

    def _sample_regular_rows(self, n: int, fraud_type: str) -> list[dict]:
        """Create n fresh, otherwise-normal invoices from regular businesses, tagged as fraud."""
        rng = self.rng
        regular = [b for b in self.businesses if b.kind == "regular"]
        out = []
        for _ in range(n):
            s = rng.choice(regular)
            buyer = self.businesses[rng.choice(s.customers)]
            item = rng.choice(self._items_by_sector[s.sector])
            d = self._random_date(max(START_DATE, s.reg_date))
            out.append(self._make_row(s, buyer, d, item, self._typical_quantity(item, s),
                                      self._price(item), fraud_type=fraud_type))
        return out

    # ------------------------------------------------------------------ public API
    def generate(self) -> pd.DataFrame:
        self._build_market()
        self._legit_invoices()
        legit_rows = list(self.rows)
        self._legit_noise_and_cover()
        fc = self.cfg.fraud_counts
        self._fake_invoice_shell(fc["fake_invoice_shell"])
        self._circular_trading(fc["circular_trading"])
        self._split_invoicing(fc["split_invoicing"])
        self._duplicate_invoice(fc["duplicate_invoice"], legit_rows)
        self._excess_itc(fc["excess_itc_claim"])
        self._rate_mismatch(fc["rate_mismatch"])
        self._tax_type_mismatch(fc["tax_type_mismatch"])
        self._invalid_gstin(fc["invalid_gstin"])
        self._value_inflation(fc["value_inflation"])

        df = pd.DataFrame(self.rows)
        df["invoice_date"] = pd.to_datetime(df["invoice_date"])
        df["supplier_reg_date"] = pd.to_datetime(df["supplier_reg_date"])
        df = df.sort_values(["invoice_date", "supplier_gstin"]).reset_index(drop=True)
        df.insert(0, "invoice_id", [f"INV{i:07d}" for i in range(1, len(df) + 1)])
        df["gstr1_filing_delay_days"] = df["gstr1_filing_delay_days"].astype("Int64")
        return df

    def businesses_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "gstin": b.gstin, "name": b.name, "state": STATE_CODES[b.state_code],
            "sector": b.sector, "reg_date": b.reg_date, "kind": b.kind,
        } for b in self.businesses])


def generate_dataset(config: GeneratorConfig | None = None) -> pd.DataFrame:
    return GSTInvoiceGenerator(config).generate()
