# 🧾 GST Invoice Anomaly & Fraud Detector

**Catch fake invoices, circular trading and ITC fraud in Indian GST B2B data, with a hybrid of GST compliance rules, anomaly detection and XGBoost, and explain every alert.**

![Python](https://img.shields.io/badge/python-3.12%2B-blue) ![XGBoost](https://img.shields.io/badge/model-XGBoost-orange) ![Streamlit](https://img.shields.io/badge/app-Streamlit-red) ![Tests](https://img.shields.io/badge/tests-pytest-green) ![License](https://img.shields.io/badge/license-MIT-lightgrey)

![Dashboard](docs/screenshots/dashboard.png)

---

## Why this project

GST fraud through **fake invoices and bogus Input Tax Credit (ITC)** is one of the largest sources of tax leakage in India. Shell companies issue invoices with no real supply of goods, buyers use those invoices to claim ITC, and groups of related firms pass the same goods around in loops ("circular trading") to inflate turnover.

This project builds an end-to-end detector that a tax-tech team, CA firm or a company's finance/audit function could use to **prioritise which invoices to review**:

| | |
|---|---|
| **Input** | B2B invoice data (GSTR-1 style) with filing and GSTR-2B status |
| **Output** | Risk score 0-100, risk band, alert lane and plain-English **reason codes** per invoice |
| **Headline result** | Catches **97.4%** of fraudulent invoices in a 6-month unseen test period, flagging **2.6%** of legitimate invoices for review. XGBoost alone reaches **PR-AUC 0.963** |

## Key features

- **GST-aware validation**: GSTIN format + mod-36 checksum + state code, HSN-wise **date-aware GST rates** (including the **GST 2.0 rate change of 22-Sep-2025**), CGST+SGST vs IGST by place of supply, e-way bill rule above ₹50,000, GSTR-1 → GSTR-2B → ITC reconciliation.
- **11 explainable compliance rules** (`R01`-`R11`) producing reason codes.
- **35 engineered features** across compliance, invoice, supplier behaviour and **trade-network** signals (same-HSN trade loops for circular trading, reciprocal trade, purchases vs sales for shell firms).
- **Hybrid model**: rules + Isolation Forest (unsupervised) + XGBoost (supervised), blend weights tuned on a validation period, with three alert lanes (model score, hard rule breach, extreme anomaly).
- **Per-invoice explanations** from XGBoost SHAP contributions.
- **Honest evaluation**: temporal train/validation/test split, baselines, per-pattern recall, and a stress test on fraud patterns the model never saw.
- **Streamlit app**: dashboard, investigation view, single-invoice checker, batch CSV scoring, GSTIN validator, model report.

## Results

Test period: **Oct 2025 to Mar 2026** (10,767 invoices, never seen in training, entirely after the GST 2.0 rate change).

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Rules only | 0.839 | 0.571 | 0.673 | 0.639 | 0.656 |
| Isolation Forest (unsupervised) | 0.952 | 0.739 | 0.758 | 0.624 | 0.684 |
| Logistic Regression (baseline) | 0.976 | 0.887 | 0.893 | 0.897 | 0.895 |
| **XGBoost** | **0.989** | **0.963** | **0.889** | 0.929 | **0.908** |
| **Hybrid alert policy (final)** | 0.985 | 0.917 | 0.747 | **0.974** | 0.846 |

**How to read this:** XGBoost is the best single ranker. The final hybrid policy deliberately trades precision for recall. It also escalates every hard compliance breach and every extreme anomaly, because for a tax team a missed ₹1 crore fake invoice costs far more than reviewing a few extra invoices. Out of 9,994 legitimate test invoices, 255 were flagged; out of 773 fraudulent ones, 753 were caught.

<p float="left">
  <img src="reports/figures/pr_curves.png" width="49%" />
  <img src="reports/figures/recall_by_type.png" width="49%" />
</p>
<p float="left">
  <img src="reports/figures/risk_distribution.png" width="49%" />
  <img src="reports/figures/feature_importance.png" width="49%" />
</p>

### Stress test: fraud the model has never seen

Labels only exist for schemes investigators already know. To simulate a new scheme, each pattern was hidden from training in turn and recall was measured on it (XGBoost compared at the same false-positive rate as the hybrid):

| Held-out pattern | XGBoost recall | Hybrid recall |
|---|---:|---:|
| Duplicate invoice | 0.94 | **1.00** |
| Fake invoice (shell firm) | 0.65 | **0.80** |
| Circular trading | 0.02 | **0.19** |
| Excess ITC claim | **0.98** | 0.65 |
| Rate mismatch | **0.78** | 0.75 |
| Split invoicing / Tax-type mismatch / Invalid GSTIN | 1.00 | 1.00 |
| Value inflation | 0.00 | 0.02 |

No detector reliably catches a scheme it has never seen. The rule and anomaly lanes help most for shell-firm invoices, duplicates and circular trading. Value inflation and circular trading stay hard when unlabelled. The practical lesson is to **feed every confirmed case back as a label and retrain**.

## Fraud patterns covered

| Pattern | What happens | Main signals |
|---|---|---|
| Fake invoices from shell firms | Newly registered firm issues large invoices with no goods movement; buyer claims ITC | supplier age, sells but never buys, not in GSTR-2B, no e-way bill, round amounts |
| Circular trading | 3-5 related firms invoice the same goods around a loop to inflate turnover | same-HSN trade cycles, similar values around the loop |
| Split invoicing | One consignment split into several invoices just under ₹50,000 to avoid an e-way bill | same-day group size, value near threshold |
| Duplicate invoice | Same supply invoiced twice to claim ITC twice | prior identical invoice, gap in days |
| Excess ITC claim | ITC claimed above the tax charged, or without GSTR-2B match | ITC ratio, 2B status |
| Rate mismatch | Lower GST rate than notified for the HSN on that date | date-aware rate table |
| Tax-type mismatch | IGST on intra-state supply or CGST/SGST on inter-state | place of supply |
| Invalid GSTIN | GSTIN fails checksum | mod-36 validation |
| Value inflation | Unit price far above market to inflate ITC or launder money | price vs HSN market median |

Legitimate noise is built in on purpose (standing orders that look like duplicates, honest rate errors in the weeks after GST 2.0, ITC claimed before the supplier files, genuine same-day deliveries under ₹50k, cover trade by shell firms), so no single rule separates fraud from normal business.

## App

```bash
streamlit run app/streamlit_app.py
```

### Screenshots

| Investigate an alert, with reason codes | Check a new invoice before accepting ITC |
|---|---|
| ![Investigate](docs/screenshots/investigate.png) | ![Check an invoice](docs/screenshots/check_invoice.png) |
| **Batch-score your own CSV and download results** | **Validate any GSTIN (format, state, checksum)** |
| ![Batch upload](docs/screenshots/batch_upload.png) | ![GSTIN validator](docs/screenshots/gstin_validator.png) |

**Model performance tab**

![Model performance](docs/screenshots/model_performance.png)

Tabs: **Dashboard** (KPIs, tax at risk, risk bands, alert lanes, top risky suppliers) · **Investigate** (filter, search by GSTIN, drill into reason codes) · **Check an invoice** (form → score) · **Batch upload** (score your own CSV, download results) · **GSTIN validator** · **Model performance**.

## Quick start

```bash
git clone https://github.com/digvijay-data/gst-invoice-fraud-detector.git
cd gst-invoice-fraud-detector
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app/streamlit_app.py      # the trained model and data are included
```

Rebuild everything from scratch (data → features → models → metrics → figures):

```bash
make train          # or: python -m gst_fraud.pipeline   (~1 min; add --skip-experiment for ~15 s)
make test           # pytest
```

Use it from Python:

```python
import pandas as pd
from gst_fraud.model import FraudModel

model = FraudModel.load("models/gst_fraud_model.joblib")
invoices = pd.read_csv("data/sample_upload_jan2026.csv", dtype={"hsn_code": str},
                       parse_dates=["invoice_date", "supplier_reg_date"])
scored = model.score(invoices)
scored.sort_values("risk_score", ascending=False)[["invoice_no", "risk_score", "risk_band", "rule_reasons"]].head()
```

## How it works

```
invoices ──► rule engine (R01-R11) ──────────────┐
    │                                            ├─► features (35) ──► Isolation Forest ─┐
    └──► behaviour + network features ───────────┘                 └─► XGBoost ──────────┤
                                                                                         ▼
                        risk score = blend(XGB, anomaly, rules), floored by hard rule breaches
                        alert if  score ≥ threshold  OR  hard rule  OR  extreme anomaly
                        reasons = rules broken + top SHAP features
```

- **Temporal split**: train Apr-2024 to Jun-2025, validate Jul-Sep 2025 (blend weights + threshold), test Oct-2025 to Mar-2026.
- **No look-ahead**: market reference prices are learned from the training period only.
- **Class imbalance** (6.7% fraud) handled with `scale_pos_weight`; metrics focus on PR-AUC, precision and recall rather than accuracy.

## Project structure

```
├── app/streamlit_app.py          # interactive demo
├── src/gst_fraud/
│   ├── gstin.py                  # GSTIN checksum + validation
│   ├── hsn.py                    # HSN/SAC table with GST 2.0 date-aware rates
│   ├── data_generator.py         # synthetic GST market + 9 fraud patterns
│   ├── rules.py                  # 11 compliance rules + reason codes
│   ├── features.py               # 35 features incl. trade-network cycles
│   ├── model.py                  # hybrid model, evaluation, unseen-pattern test
│   ├── viz.py                    # report figures
│   └── pipeline.py               # end-to-end training CLI
├── notebooks/
│   ├── 01_eda.ipynb              # exploratory analysis
│   └── 02_modeling.ipynb         # modeling, evaluation, explainability
├── data/                         # generated dataset (+ data card)
├── models/gst_fraud_model.joblib # trained model
├── reports/                      # metrics.json + figures
├── tests/                        # pytest suite
└── scripts/take_screenshots.py   # README screenshots (Playwright)
```

## Data

Real GST invoice data is confidential, so the dataset is **synthetic but rule-faithful**: 42,583 invoices between 709 businesses across 24 states, FY 2024-25 and FY 2025-26, 6.7% labelled fraud. See [data/README.md](data/README.md) for the full schema and generation logic. Everything is reproducible from a seed.

## Limitations and next steps

- Synthetic data: real data would have messier patterns, unconfirmed labels and more fraud variety. The pipeline is built to be retrained on real GSTR-1/2B exports.
- Batch features (counts, trade loops) need history: score at least a month of invoices together.
- The HSN table is an illustrative subset of the CBIC rate schedule, not a tax reference.
- Next: graph neural network or community detection for larger fraud rings, e-invoice IRN validation, drift monitoring, and a FastAPI scoring endpoint.

## License

MIT. Built by **Digvijay** as part of a data science portfolio.
