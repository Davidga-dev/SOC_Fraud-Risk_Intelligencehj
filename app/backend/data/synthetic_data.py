from datetime import datetime, timedelta
from typing import List

import numpy as np
import pandas as pd
from faker import Faker

from app.backend.config import COUNTRY_RISK, DEVICE_RISK, RANDOM_STATE


fake = Faker()
Faker.seed(RANDOM_STATE)
rng = np.random.default_rng(RANDOM_STATE)


def _sample_country() -> str:
    countries: List[str] = list(COUNTRY_RISK.keys())
    probs = np.array([1 - COUNTRY_RISK[c] for c in countries], dtype=float)
    probs = probs / probs.sum()
    return rng.choice(countries, p=probs)


def generate_transactions(n_rows: int = 8000) -> pd.DataFrame:
    base_time = datetime.now() - timedelta(days=30)
    records = []

    for tx_id in range(1, n_rows + 1):
        user_id = f"U{rng.integers(1, 1200):05d}"
        account_id = f"A{rng.integers(1, 1800):05d}"
        amount = max(1.0, rng.lognormal(mean=4.0, sigma=1.0))
        country = _sample_country()
        device = rng.choice(list(DEVICE_RISK.keys()), p=[0.60, 0.25, 0.08, 0.07])
        ip = ".".join(str(int(x)) for x in rng.integers(1, 255, size=4))
        merchant_id = f"M{rng.integers(1, 700):04d}"
        channel = rng.choice(["mobile_app", "web", "atm", "pos"], p=[0.35, 0.40, 0.10, 0.15])
        transaction_type = rng.choice(["p2p", "purchase", "cashout", "transfer"], p=[0.2, 0.45, 0.1, 0.25])
        lat = float(rng.uniform(-90, 90))
        lon = float(rng.uniform(-180, 180))
        event_time = base_time + timedelta(minutes=int(rng.integers(0, 60 * 24 * 30)))

        risk_seed = (
            (amount > 1500) * 0.35
            + COUNTRY_RISK[country]
            + DEVICE_RISK[device]
            + (channel == "web") * 0.05
            + (transaction_type == "cashout") * 0.18
        )
        fraud_probability = min(0.95, max(0.01, risk_seed + rng.normal(0, 0.04)))
        is_fraud = int(rng.random() < fraud_probability * 0.30)

        records.append(
            {
                "tx_id": f"T{tx_id:07d}",
                "timestamp": event_time.isoformat(),
                "user_id": user_id,
                "account_id": account_id,
                "merchant_id": merchant_id,
                "ip_address": ip,
                "country": country,
                "device_type": device,
                "channel": channel,
                "transaction_type": transaction_type,
                "amount": round(float(amount), 2),
                "latitude": lat,
                "longitude": lon,
                "is_fraud": is_fraud,
            }
        )

    return pd.DataFrame(records).sort_values("timestamp").reset_index(drop=True)
