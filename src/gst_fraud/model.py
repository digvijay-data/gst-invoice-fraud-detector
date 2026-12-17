"""Hybrid fraud risk model: rules + Isolation Forest + XGBoost.

* **Rule engine** – explainable compliance checks (see :mod:`gst_fraud.rules`).
* **Isolation Forest** – unsupervised anomaly detector; catches unusual invoices
  even for fraud patterns that were never labelled.
* **XGBoost** – supervised classifier trained on labelled (investigated) cases.

The final risk score (0-100) is a weighted blend of the three, and every scored
invoice carries reason codes: the rules it broke plus the features that pushed
its XGBoost score up the most (per-invoice SHAP contributions).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_LABELS, FEATURES, build_features, fit_reference
from .rules import evaluate_rules, rule_reasons

DEFAULT_WEIGHTS = {"xgb": 0.70, "iforest": 0.10, "rules": 0.20}
HARD_RULE_SCORE = 0.8  # rule_score at which a compliance breach is escalated regardless of the model
ANOMALY_QUANTILE = 0.995  # anomaly lane: more unusual than 99.5% of legitimate training invoices
RISK_BANDS = [(0, 30, "Low"), (30, 60, "Medium"), (60, 85, "High"), (85, 101, "Critical")]
TEST_START = pd.Timestamp("2025-10-01")
VALID_START = pd.Timestamp("2025-07-01")


@dataclass
class FraudModel:
    xgb_model: xgb.XGBClassifier
    iforest: IsolationForest
    iforest_range: tuple[float, float]
    reference: dict
    threshold: float
    anomaly_threshold: float = 1.0
    weights: dict = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    metrics: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ scoring
    def _iforest_score(self, X: pd.DataFrame) -> np.ndarray:
        raw = -self.iforest.score_samples(X[self.features])  # higher = more anomalous
        lo, hi = self.iforest_range
        return np.clip((raw - lo) / (hi - lo), 0, 1)

    def component_scores(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({
            "xgb_prob": self.xgb_model.predict_proba(X[self.features])[:, 1],
            "anomaly_score": self._iforest_score(X),
            "rule_score": X["rule_score"].to_numpy(),
        }, index=X.index)

    def blend(self, comp: pd.DataFrame) -> pd.Series:
        w = self.weights
        s = w["xgb"] * comp["xgb_prob"] + w["iforest"] * comp["anomaly_score"] + w["rules"] * comp["rule_score"]
        return (100 * s).round(1)

    def final_score(self, comp: pd.DataFrame) -> pd.Series:
        """Blend score, floored by the rule score for hard compliance breaches."""
        blend = self.blend(comp)
        floor = (100 * comp["rule_score"]).where(comp["rule_score"] >= HARD_RULE_SCORE, 0.0)
        return np.maximum(blend, floor.round(1))

    def decide(self, comp: pd.DataFrame, risk: pd.Series) -> pd.DataFrame:
        """Three alert lanes: model score, hard compliance rule, and pure anomaly."""
        model_lane = self.blend(comp) >= self.threshold
        rule_lane = comp["rule_score"] >= HARD_RULE_SCORE
        anomaly_lane = comp["anomaly_score"] >= self.anomaly_threshold
        lanes = np.select([model_lane, rule_lane, anomaly_lane], ["Model", "Hard rule", "Anomaly"], "")
        return pd.DataFrame({"flagged": model_lane | rule_lane | anomaly_lane | (risk >= self.threshold),
                             "alert_lane": lanes}, index=comp.index)

    def explain(self, X: pd.DataFrame, top_k: int = 3) -> pd.Series:
        """Top features pushing each invoice towards fraud (XGBoost SHAP contributions)."""
        booster = self.xgb_model.get_booster()
        contrib = booster.predict(xgb.DMatrix(X[self.features]), pred_contribs=True)[:, :-1]
        out = []
        for row in contrib:
            idx = np.argsort(row)[::-1][:top_k]
            out.append([FEATURE_LABELS.get(self.features[i], self.features[i]) for i in idx if row[i] > 0.05])
        return pd.Series(out, index=X.index, name="model_reasons")

    def score(self, df: pd.DataFrame, explain: bool = True) -> pd.DataFrame:
        """Score raw invoices. Returns the input with risk columns appended."""
        X = build_features(df, self.reference)
        comp = self.component_scores(X)
        out = df.copy()
        out[comp.columns] = comp
        out["risk_score"] = self.final_score(comp)
        out["risk_band"] = risk_band(out["risk_score"])
        out[["flagged", "alert_lane"]] = self.decide(comp, out["risk_score"])
        if explain:
            out["rule_reasons"] = rule_reasons(evaluate_rules(df))
            reasons = self.explain(X)
            # Only surface model signals when the model actually leans towards fraud.
            out["model_reasons"] = [r if p >= 0.3 else [] for r, p in zip(reasons, comp["xgb_prob"])]
        return out

    # ------------------------------------------------------------------ io
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: str | Path) -> FraudModel:
        return joblib.load(path)


def risk_band(score: pd.Series) -> pd.Series:
    bins = [b[0] for b in RISK_BANDS] + [RISK_BANDS[-1][1]]
    return pd.cut(score, bins=bins, labels=[b[2] for b in RISK_BANDS], right=False).astype(str)


def temporal_split(df: pd.DataFrame):
    d = pd.to_datetime(df["invoice_date"])
    train = d < VALID_START
    valid = (d >= VALID_START) & (d < TEST_START)
    test = d >= TEST_START
    return train.to_numpy(), valid.to_numpy(), test.to_numpy()


def _period(dates: pd.Series) -> str:
    d = pd.to_datetime(dates)
    return f"{d.min():%Y-%m-%d} to {d.max():%Y-%m-%d}"


def _best_f1_threshold(y, score) -> float:
    p, r, t = precision_recall_curve(y, score)
    f1 = 2 * p * r / np.clip(p + r, 1e-9, None)
    return float(t[np.argmax(f1[:-1])])


def _tune_weights(comp: pd.DataFrame, y) -> dict:
    """Pick blend weights on the validation period by PR-AUC.

    The rule weight is kept at >= 0.10 so that hard compliance violations always
    move the score, even when the supervised model has not seen that pattern.
    """
    best, best_ap = dict(DEFAULT_WEIGHTS), -1.0
    for w_iso in np.arange(0.0, 0.21, 0.05):
        for w_rules in np.arange(0.10, 0.31, 0.05):
            w_xgb = 1 - w_iso - w_rules
            s = w_xgb * comp["xgb_prob"] + w_iso * comp["anomaly_score"] + w_rules * comp["rule_score"]
            ap = average_precision_score(y, s)
            if ap > best_ap + 1e-4:
                best_ap = ap
                best = {"xgb": round(float(w_xgb), 2), "iforest": round(float(w_iso), 2),
                        "rules": round(float(w_rules), 2)}
    return best


def evaluate_scores(y, score, threshold, pred=None) -> dict:
    y = np.asarray(y)
    score = np.asarray(score)
    pred = score >= threshold if pred is None else np.asarray(pred)
    k = max(1, int(0.02 * len(score)))
    top = np.argsort(score)[::-1][:k]
    return {
        "roc_auc": round(float(roc_auc_score(y, score)), 4),
        "pr_auc": round(float(average_precision_score(y, score)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "precision_at_top_2pct": round(float(y[top].mean()), 4),
        "threshold": round(float(threshold), 4),
    }


def train(df: pd.DataFrame, seed: int = 42) -> tuple[FraudModel, dict]:
    """Train all components with a temporal split and return the model and a report."""
    y = df["is_fraud"].to_numpy()
    tr, va, te = temporal_split(df)
    # Reference prices only from the training period to avoid look-ahead leakage.
    reference = fit_reference(df[tr])
    X = build_features(df, reference)

    # --- supervised: XGBoost
    pos_weight = (y[tr] == 0).sum() / max(1, (y[tr] == 1).sum())
    clf = xgb.XGBClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        min_child_weight=3, reg_lambda=1.0, scale_pos_weight=pos_weight, eval_metric="aucpr",
        random_state=seed, n_jobs=4, early_stopping_rounds=50,
    )
    clf.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)

    # --- unsupervised: Isolation Forest (fit without labels)
    iso = IsolationForest(n_estimators=300, contamination="auto", random_state=seed, n_jobs=4)
    iso.fit(X[tr])
    raw = -iso.score_samples(X[tr])
    iso_range = (float(np.percentile(raw, 1)), float(np.percentile(raw, 99.9)))

    # --- baseline: logistic regression
    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    logreg.fit(X[tr], y[tr])

    model = FraudModel(clf, iso, iso_range, reference, threshold=50.0)
    comp = model.component_scores(X)
    model.weights = _tune_weights(comp[va], y[va])
    legit_tr = tr & (y == 0)
    model.anomaly_threshold = float(np.quantile(comp["anomaly_score"][legit_tr], ANOMALY_QUANTILE))
    blend = model.blend(comp).to_numpy()
    # Cap the threshold so a hard rule breach (score >= 80) is always an alert.
    model.threshold = min(80.0, round(_best_f1_threshold(y[va], blend[va]), 1))
    hybrid = model.final_score(comp).to_numpy()
    flagged = model.decide(comp, pd.Series(hybrid, index=comp.index))["flagged"].to_numpy()

    candidates = {
        "Rules only": (comp["rule_score"].to_numpy(), None),
        "Isolation Forest (unsupervised)": (comp["anomaly_score"].to_numpy(), None),
        "Logistic Regression": (logreg.predict_proba(X)[:, 1], None),
        "XGBoost": (comp["xgb_prob"].to_numpy(), None),
    }
    results = {}
    for name, (score, thr) in candidates.items():
        thr = thr if thr is not None else _best_f1_threshold(y[va], score[va])
        results[name] = evaluate_scores(y[te], score[te], thr)
    results["Hybrid (final)"] = evaluate_scores(y[te], hybrid[te], model.threshold, pred=flagged[te])

    # Recall of the final model per fraud type on the test period.
    test_df = df[te].assign(flagged=flagged[te])
    per_type = (test_df[test_df["is_fraud"] == 1].groupby("fraud_type")["flagged"].mean()
                .round(4).to_dict())
    fp_rate = float(test_df.loc[test_df["is_fraud"] == 0, "flagged"].mean())

    importance = pd.Series(clf.feature_importances_, index=FEATURES).sort_values(ascending=False)
    report = {
        "dataset": {
            "invoices": int(len(df)),
            "fraud_rate": round(float(y.mean()), 4),
            "train_invoices": int(tr.sum()), "valid_invoices": int(va.sum()), "test_invoices": int(te.sum()),
            "train_period": _period(df.loc[tr, "invoice_date"]),
            "test_period": _period(df.loc[te, "invoice_date"]),
        },
        "models": results,
        "hybrid_recall_by_fraud_type": per_type,
        "hybrid_false_positive_rate": round(fp_rate, 4),
        "xgb_best_iteration": int(clf.best_iteration),
        "blend_weights": model.weights,
        "alert_threshold": model.threshold,
        "top_features": {k: round(float(v), 4) for k, v in importance.head(15).items()},
    }
    model.metrics = report
    return model, report


def unseen_pattern_experiment(df: pd.DataFrame, fraud_types: list[str] | None = None) -> pd.DataFrame:
    """Hide one fraud pattern from training at a time and measure how much of it is still caught.

    This simulates a brand-new fraud scheme that investigators have not labelled yet.
    Compares XGBoost alone (at the same false-positive rate as the hybrid) with the
    full hybrid system.
    """
    fraud_types = fraud_types or sorted(t for t in df["fraud_type"].unique() if t != "none")
    test_mask = pd.to_datetime(df["invoice_date"]) >= TEST_START
    rows = []
    for t in fraud_types:
        train_df = df[(df["fraud_type"] != t) | test_mask]
        train_df = train_df[~((train_df["fraud_type"] == t) & ~test_mask.loc[train_df.index])]
        # rows of type t only exist in the test period, so the model never learns them
        model, _ = train(train_df)
        scored = model.score(df, explain=False)
        te = scored[test_mask]
        legit, target = te[te["is_fraud"] == 0], te[te["fraud_type"] == t]
        fpr = float(legit["flagged"].mean())
        xgb_thr = float(np.quantile(legit["xgb_prob"], 1 - fpr))
        rows.append({
            "held_out_pattern": t,
            "xgboost_recall": round(float((target["xgb_prob"] >= xgb_thr).mean()), 3),
            "hybrid_recall": round(float(target["flagged"].mean()), 3),
            "false_positive_rate": round(fpr, 4),
        })
    return pd.DataFrame(rows)
