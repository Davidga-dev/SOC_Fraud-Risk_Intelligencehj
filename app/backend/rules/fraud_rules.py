import pandas as pd

from app.backend.config import COUNTRY_RISK, DEVICE_RISK


def apply_fraud_rules(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()

    work["rule_high_amount"] = (work["amount"] > 2500).astype(int)
    work["rule_risky_country"] = work["country"].map(COUNTRY_RISK).fillna(0.1).gt(0.2).astype(int)
    work["rule_risky_device"] = work["device_type"].map(DEVICE_RISK).fillna(0.1).gt(0.3).astype(int)
    work["rule_night_activity"] = pd.to_datetime(work["timestamp"]).dt.hour.between(0, 5).astype(int)

    work = work.sort_values(["user_id", "timestamp"])
    previous_country = work.groupby("user_id")["country"].shift(1).fillna(work["country"])
    previous_device = work.groupby("user_id")["device_type"].shift(1).fillna(work["device_type"])

    work["rule_country_jump"] = (previous_country != work["country"]).astype(int)
    work["rule_device_change"] = (previous_device != work["device_type"]).astype(int)

    work["rules_score"] = (
        work["rule_high_amount"] * 25
        + work["rule_risky_country"] * 20
        + work["rule_risky_device"] * 20
        + work["rule_night_activity"] * 10
        + work["rule_country_jump"] * 15
        + work["rule_device_change"] * 10
    )

    return work
