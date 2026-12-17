import numpy as np

from gst_fraud.features import FEATURES, build_features
from gst_fraud.model import FraudModel, train


def test_feature_matrix(small_df):
    X = build_features(small_df)
    assert list(X.columns) == FEATURES
    assert len(X) == len(small_df)
    assert np.isfinite(X.to_numpy()).all()


def test_circular_trading_detected_by_network_features(small_df):
    X = build_features(small_df)
    circ = small_df["fraud_type"] == "circular_trading"
    assert (X.loc[circ, "hsn_cycle_count"] > 0).mean() > 0.9
    assert (X.loc[~circ, "hsn_cycle_count"] > 0).mean() < 0.1


def test_train_score_roundtrip(small_df, tmp_path):
    model, report = train(small_df)
    assert report["models"]["XGBoost"]["roc_auc"] > 0.85
    path = tmp_path / "m.joblib"
    model.save(path)
    loaded = FraudModel.load(path)
    scored = loaded.score(small_df.head(2000))
    assert scored["risk_score"].between(0, 100).all()
    assert set(scored["risk_band"]) <= {"Low", "Medium", "High", "Critical"}
    assert {"rule_reasons", "model_reasons", "alert_lane", "flagged"} <= set(scored.columns)
