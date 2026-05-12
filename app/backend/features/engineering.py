import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    work = work.sort_values(["user_id", "timestamp"])

    work["hour"] = work["timestamp"].dt.hour
    work["day_of_week"] = work["timestamp"].dt.dayofweek
    work["is_night"] = work["hour"].between(0, 5).astype(int)

    # Approximate 24h activity by cumulative activity and recency flag.
    work["user_tx_count_24h"] = work.groupby("user_id").cumcount() + 1

    work["user_avg_amount"] = work.groupby("user_id")["amount"].transform("mean")
    work["amount_vs_user_avg"] = work["amount"] / work["user_avg_amount"].clip(lower=1.0)

    work["country_change"] = (
        work.groupby("user_id")["country"].shift(1).fillna(work["country"]) != work["country"]
    ).astype(int)
    work["device_change"] = (
        work.groupby("user_id")["device_type"].shift(1).fillna(work["device_type"]) != work["device_type"]
    ).astype(int)

    work["seconds_since_prev_tx"] = (
        work.groupby("user_id")["timestamp"]
        .diff()
        .dt.total_seconds()
        .fillna(999999)
    )
    work["velocity_1h"] = (work["seconds_since_prev_tx"] < 3600).astype(int)

    return work.fillna(0)
