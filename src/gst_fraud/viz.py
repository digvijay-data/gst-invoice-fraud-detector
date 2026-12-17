"""Matplotlib figures for the README and notebooks (static PNGs, one consistent style)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from .features import FEATURE_LABELS

# Validated categorical palette (fixed order, never cycled).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
NEUTRAL = "#b8b8b8"


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "text.color": TEXT,
        "legend.frameon": False,
    })


def _save(fig, path: str | Path | None):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, facecolor="white")
    return fig


def pretty(name: str) -> str:
    text = name.replace("_", " ").capitalize()
    return text.replace("gstin", "GSTIN").replace("itc", "ITC").replace("Itc", "ITC")


def fraud_type_counts(df: pd.DataFrame, path=None):
    apply_style()
    counts = df.loc[df["is_fraud"] == 1, "fraud_type"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([pretty(i) for i in counts.index], counts.values, color=SERIES[0], height=0.6)
    for y, v in enumerate(counts.values):
        ax.text(v + counts.max() * 0.01, y, f"{v:,}", va="center", color=TEXT_2, fontsize=9)
    ax.set_title("Labelled fraud cases by pattern")
    ax.set_xlabel("Invoices")
    ax.grid(axis="y", visible=False)
    return _save(fig, path)


def monthly_trend(df: pd.DataFrame, path=None):
    apply_style()
    m = df.set_index(pd.to_datetime(df["invoice_date"])).resample("MS")
    rate = m["is_fraud"].mean() * 100
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(rate.index, rate.values, color=SERIES[0], lw=2, marker="o", ms=4)
    ax.axvline(pd.Timestamp("2025-09-22"), color=NEUTRAL, lw=1, ls="--")
    ax.text(pd.Timestamp("2025-09-15"), 0.4, "GST 2.0 rates\n22-Sep-2025", fontsize=8,
            color=TEXT_2, va="bottom", ha="right")
    ax.axvspan(pd.Timestamp("2025-10-01"), rate.index.max() + pd.Timedelta(days=30), color="#f3f3f3", zorder=0)
    ax.text(pd.Timestamp("2025-10-08"), 0.4, "test period", fontsize=8, color=TEXT_2)
    ax.set_title("Share of invoices that are fraudulent, by month")
    ax.set_ylabel("% of invoices")
    ax.set_ylim(bottom=0)
    return _save(fig, path)


def pr_curves(y, scores: dict[str, np.ndarray], path=None):
    apply_style()
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for i, (name, s) in enumerate(scores.items()):
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, color=SERIES[i], lw=2, label=name)
    ax.axhline(np.mean(y), color=NEUTRAL, lw=1, ls="--")
    ax.text(0.99, np.mean(y) + 0.015, f"random guess ({np.mean(y):.1%} fraud)", fontsize=8, color=TEXT_2,
            ha="right")
    ax.set_xlabel("Recall (share of fraud caught)")
    ax.set_ylabel("Precision (share of alerts that are fraud)")
    ax.set_title("Precision-recall on the held-out test period")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left", fontsize=9, bbox_to_anchor=(0.0, 0.12))
    return _save(fig, path)


def feature_importance(importance: dict[str, float], path=None, top=12):
    apply_style()
    s = pd.Series(importance).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh([FEATURE_LABELS.get(k, k) for k in s.index], s.values, color=SERIES[0], height=0.6)
    ax.set_title("What the XGBoost model relies on (gain importance)")
    ax.set_xlabel("Share of total gain")
    ax.grid(axis="y", visible=False)
    return _save(fig, path)


def recall_by_type(recall: dict[str, float], path=None):
    apply_style()
    s = pd.Series(recall).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([pretty(i) for i in s.index], s.values * 100, color=SERIES[0], height=0.6)
    for y, v in enumerate(s.values):
        ax.text(v * 100 - 1, y, f"{v:.0%}", va="center", ha="right", color="white", fontsize=9,
                fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of test-period cases flagged")
    ax.set_title("Detection rate by fraud pattern (final system)")
    ax.grid(axis="y", visible=False)
    return _save(fig, path)


def risk_distribution(scored: pd.DataFrame, threshold: float, path=None):
    apply_style()
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 4.6), sharex=True)
    bins = np.linspace(0, 100, 51)
    groups = [("Legitimate invoices", 0, SERIES[0]), ("Fraud invoices", 1, SERIES[1])]
    for ax, (label, flag, color) in zip(axes, groups):
        vals = scored.loc[scored["is_fraud"] == flag, "risk_score"]
        ax.hist(vals, bins=bins, color=color, edgecolor="white", linewidth=1)
        ax.axvline(threshold, color=TEXT, lw=1, ls="--")
        ax.set_yscale("log")
        ax.set_ylabel("Invoices")
        ax.text(0.01, 0.92, f"{label} (n={len(vals):,})", transform=ax.transAxes, fontsize=9, va="top",
                fontweight="bold")
    axes[0].text(threshold + 1, axes[0].get_ylim()[1] * 0.3, f"alert threshold {threshold:.0f}", fontsize=8,
                 color=TEXT_2)
    axes[1].set_xlabel("Risk score (0-100), log-scale counts")
    axes[0].set_title("Risk score separates fraud from legitimate invoices (test period)")
    fig.tight_layout()
    return _save(fig, path)


def model_comparison(models: dict[str, dict], path=None):
    apply_style()
    names = list(models)
    metrics = [("pr_auc", "PR-AUC"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]
    x = np.arange(len(names))
    w = 0.2
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, (key, label) in enumerate(metrics):
        ax.bar(x + (i - 1.5) * w, [models[n][key] for n in names], width=w - 0.02, color=SERIES[i], label=label)
    ax.set_xticks(x, [n.replace(" (", "\n(") for n in names], fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_title("Model comparison on the test period (Oct 2025 - Mar 2026)")
    ax.legend(ncol=4, loc="upper left", fontsize=9)
    ax.grid(axis="x", visible=False)
    return _save(fig, path)
