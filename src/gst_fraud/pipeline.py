"""End-to-end pipeline: generate data -> train -> evaluate -> save artifacts and figures.

Run with ``python -m gst_fraud.pipeline`` (or ``make train``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # headless: figures are written to files

from . import viz  # noqa: E402
from .data_generator import GeneratorConfig, GSTInvoiceGenerator  # noqa: E402
from .features import build_features  # noqa: E402
from .model import TEST_START, train, unseen_pattern_experiment  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def run(root: Path = ROOT, seed: int = 42, skip_experiment: bool = False) -> dict:
    data_dir, model_dir, report_dir = root / "data", root / "models", root / "reports"
    fig_dir = report_dir / "figures"

    print("1/5 Generating synthetic GST invoices ...")
    gen = GSTInvoiceGenerator(GeneratorConfig(seed=seed))
    df = gen.generate()
    (data_dir / "raw").mkdir(parents=True, exist_ok=True)
    df.to_csv(data_dir / "raw" / "gst_invoices.csv.gz", index=False)
    gen.businesses_frame().to_csv(data_dir / "raw" / "businesses.csv", index=False)
    print(f"    {len(df):,} invoices, {df['is_fraud'].mean():.2%} fraud")

    print("2/5 Training rules + Isolation Forest + XGBoost ...")
    model, report = train(df, seed=seed)
    model.save(model_dir / "gst_fraud_model.joblib")

    print("3/5 Scoring all invoices ...")
    scored = model.score(df)
    test = scored[pd.to_datetime(scored["invoice_date"]) >= TEST_START]
    (data_dir / "processed").mkdir(parents=True, exist_ok=True)
    cols = ["invoice_id", "invoice_no", "invoice_date", "supplier_gstin", "supplier_name", "supplier_state",
            "buyer_gstin", "buyer_name", "buyer_state", "hsn_code", "item_description", "sector",
            "taxable_value", "gst_rate", "total_tax", "invoice_value", "itc_claimed", "is_fraud", "fraud_type",
            "xgb_prob", "anomaly_score", "rule_score", "risk_score", "risk_band", "flagged", "alert_lane",
            "rule_reasons", "model_reasons"]
    out = scored[cols].copy()
    for c in ("rule_reasons", "model_reasons"):
        out[c] = out[c].map(lambda v: " | ".join(v))
    out.to_csv(data_dir / "processed" / "scored_invoices.csv", index=False)
    # A small unlabelled sample for trying the batch-upload feature in the app.
    sample = df[(df["invoice_date"] >= "2026-01-01") & (df["invoice_date"] < "2026-02-01")]
    sample.drop(columns=["is_fraud", "fraud_type"]).to_csv(data_dir / "sample_upload_jan2026.csv", index=False)

    if not skip_experiment:
        print("4/5 Unseen-pattern experiment (retrains once per pattern) ...")
        exp = unseen_pattern_experiment(df)
        report["unseen_pattern_experiment"] = exp.to_dict(orient="records")
    else:
        print("4/5 Skipping unseen-pattern experiment")

    print("5/5 Writing figures and metrics ...")
    X = build_features(df, model.reference)
    comp = model.component_scores(X)
    te = (pd.to_datetime(df["invoice_date"]) >= TEST_START).to_numpy()
    y = df["is_fraud"].to_numpy()
    viz.fraud_type_counts(df, fig_dir / "fraud_types.png")
    viz.monthly_trend(df, fig_dir / "monthly_fraud_rate.png")
    viz.pr_curves(y[te], {
        "Hybrid (final)": model.final_score(comp).to_numpy()[te],
        "XGBoost": comp["xgb_prob"].to_numpy()[te],
        "Isolation Forest": comp["anomaly_score"].to_numpy()[te],
        "Rules only": comp["rule_score"].to_numpy()[te],
    }, fig_dir / "pr_curves.png")
    viz.feature_importance(report["top_features"], fig_dir / "feature_importance.png")
    viz.recall_by_type(report["hybrid_recall_by_fraud_type"], fig_dir / "recall_by_type.png")
    viz.risk_distribution(test, model.threshold, fig_dir / "risk_distribution.png")
    viz.model_comparison(report["models"], fig_dir / "model_comparison.png")

    report_dir.mkdir(parents=True, exist_ok=True)
    with open(report_dir / "metrics.json", "w") as f:
        json.dump(report, f, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    print(json.dumps(report["models"]["Hybrid (final)"], indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-experiment", action="store_true", help="skip the slow unseen-pattern study")
    args = parser.parse_args()
    run(seed=args.seed, skip_experiment=args.skip_experiment)


if __name__ == "__main__":
    main()
