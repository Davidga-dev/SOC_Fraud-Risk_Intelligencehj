from typing import Dict, List

import numpy as np
import pandas as pd


def predict_fraud_probability(df: pd.DataFrame, models: Dict[str, object], feature_cols: List[str]) -> pd.DataFrame:
    work = df.copy()
    x = pd.get_dummies(
        work,
        columns=["country", "device_type", "channel", "transaction_type"],
        drop_first=True,
    )
    x = x.reindex(columns=feature_cols, fill_value=0)

    probabilities = []

    if "random_forest" in models:
        rf_probs = models["random_forest"].predict_proba(x)[:, 1]
        probabilities.append(rf_probs)
        work["prob_random_forest"] = rf_probs

    if "xgboost" in models:
        xgb_probs = models["xgboost"].predict_proba(x)[:, 1]
        probabilities.append(xgb_probs)
        work["prob_xgboost"] = xgb_probs

    if "isolation_forest" in models:
        anomaly = models["isolation_forest"].decision_function(x)
        anomaly_prob = ((-anomaly - (-anomaly).min()) / (np.ptp(-anomaly) + 1e-9)).clip(0, 1)
        probabilities.append(anomaly_prob)
        work["prob_isolation_forest"] = anomaly_prob

    if not probabilities:
        work["ml_fraud_probability"] = 0.0
        work["model_confidence"] = 0.0
        return work

    stacked = np.vstack(probabilities)
    work["ml_fraud_probability"] = stacked.mean(axis=0).clip(0, 1)
    work["ml_prediction"] = (work["ml_fraud_probability"] >= 0.5).astype(int)
    work["model_confidence"] = (2 * np.abs(work["ml_fraud_probability"] - 0.5)).clip(0, 1)

    return work
