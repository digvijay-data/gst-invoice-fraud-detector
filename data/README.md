# Data card: synthetic GST B2B invoices

| | |
|---|---|
| File | `raw/gst_invoices.csv.gz` (42,583 rows, 32 columns) |
| Businesses | `raw/businesses.csv` (709 GSTINs across 24 states; `kind` = regular / shell / ring) |
| Period | 1-Apr-2024 to 31-Mar-2026 (FY 2024-25 and FY 2025-26) |
| Fraud rate | 6.74% (2,870 invoices, 9 patterns) |
| Generator | `src/gst_fraud/data_generator.py`, seed 42; fully reproducible with `make data` |
| Sample for upload | `sample_upload_jan2026.csv` (January 2026, labels removed) |

## Why synthetic?

Invoice-level GST data (GSTR-1, GSTR-2B, e-way bills) is confidential and held by GSTN and the tax departments; no public labelled dataset exists. The generator therefore simulates a market of businesses and their trade, following real GST mechanics, and injects fraud patterns documented in GST enforcement cases. Business names are randomly composed and do not refer to real firms. GSTINs are random but structurally valid.

## What is simulated

- **Businesses**: state (weighted to industrial states), sector, registration date, size, PAN entity type, repeat customers biased to the same state.
- **GSTIN**: state code + random PAN + entity number + `Z` + mod-36 check character.
- **Tax**: rate from the HSN/SAC table for the invoice date (rates change on 22-Sep-2025, GST 2.0); CGST+SGST if supplier state = place of supply, else IGST.
- **E-way bill**: generated for goods with invoice value above ₹50,000.
- **Returns**: supplier files GSTR-1 (with occasional delays); filed invoices appear in buyer's GSTR-2B; buyer claims ITC.
- **Honest noise**: late filers, standing orders, transition-period rate errors, round fixed-fee service bills, ITC claimed before supplier files, Sunday invoices, small rounding differences.

## Schema

| Column | Description |
|---|---|
| `invoice_id` | Unique row id |
| `invoice_no` | Supplier's invoice number (`PREFIX/FY/sequence`) |
| `invoice_date` | Date of invoice |
| `supplier_gstin`, `supplier_name`, `supplier_state` | Supplier details |
| `supplier_reg_date` | Supplier's GST registration date |
| `buyer_gstin`, `buyer_name`, `buyer_state` | Buyer (recipient) details |
| `place_of_supply` | State of supply (= buyer state for goods here) |
| `supply_type` | Intra-State / Inter-State |
| `hsn_code`, `item_description`, `sector` | HSN/SAC code and item |
| `quantity`, `unit`, `unit_price` | Quantity, unit (KG, NOS, MT, ...) and price per unit (₹) |
| `taxable_value` | Value before tax (₹) |
| `gst_rate` | GST rate charged (%) |
| `cgst`, `sgst`, `igst`, `total_tax` | Tax components (₹) |
| `invoice_value` | Taxable value + tax (₹) |
| `eway_bill_no` | E-way bill number, blank if none |
| `gstr1_filed`, `gstr1_filing_delay_days` | Whether / how late the supplier reported the invoice |
| `in_gstr2b` | Whether the invoice appears in the buyer's GSTR-2B |
| `itc_claimed` | Input tax credit the buyer claimed (₹) |
| `is_fraud`, `fraud_type` | Labels (`none` for legitimate) |

## Fraud patterns (counts)

| fraud_type | invoices |
|---|---:|
| fake_invoice_shell | 650 |
| circular_trading | 420 |
| split_invoicing | 360 |
| duplicate_invoice | 300 |
| rate_mismatch | 300 |
| excess_itc_claim | 260 |
| value_inflation | 220 |
| tax_type_mismatch | 200 |
| invalid_gstin | 160 |

The HSN rate table in `src/gst_fraud/hsn.py` is an illustrative subset. Confirm rates against official CBIC notifications before any real use.
