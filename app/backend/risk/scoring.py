import pandas as pd

from app.backend.config import COUNTRY_RISK, DEVICE_RISK


def calculate_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()

    amount_component = (work["amount"].clip(0, 5000) / 5000) * 25
    frequency_component = work.get("user_tx_count_24h", 1).clip(1, 40) / 40 * 20
    country_component = work["country"].map(COUNTRY_RISK).fillna(0.1) * 20
    device_component = work["device_type"].map(DEVICE_RISK).fillna(0.1) * 15
    behavior_component = work.get("amount_vs_user_avg", 1).clip(0, 10) / 10 * 10
    network_component = work.get("network_risk", 0).clip(0, 1) * 10

    ml_component = work.get("ml_fraud_probability", 0.0).clip(0, 1) * 20
    rules_component = work.get("rules_score", 0).clip(0, 100) / 100 * 20

    raw_score = (
        amount_component
        + frequency_component
        + country_component
        + device_component
        + behavior_component
        + network_component
        + ml_component
        + rules_component
    )

    work["risk_score"] = raw_score.clip(0, 100).round(2)
    work["risk_level"] = pd.cut(
        work["risk_score"],
        bins=[-1, 40, 70, 100],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    )

    return work
