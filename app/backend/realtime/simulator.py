from datetime import datetime
from typing import Dict

import numpy as np
import pandas as pd


def generate_live_transaction() -> Dict:
    rng = np.random.default_rng()
    return {
        "tx_id": f"RT{rng.integers(10**7, 10**8 - 1)}",
        "timestamp": datetime.utcnow().isoformat(),
        "user_id": f"U{rng.integers(1, 1200):05d}",
        "account_id": f"A{rng.integers(1, 1800):05d}",
        "merchant_id": f"M{rng.integers(1, 700):04d}",
        "ip_address": ".".join(str(int(x)) for x in rng.integers(1, 255, size=4)),
        "country": rng.choice(["US", "GB", "DE", "NG", "RU", "BR", "MX"]),
        "device_type": rng.choice(["known_device", "new_device", "emulator", "rooted_device"]),
        "channel": rng.choice(["mobile_app", "web", "atm", "pos"]),
        "transaction_type": rng.choice(["p2p", "purchase", "cashout", "transfer"]),
        "amount": round(float(max(1.0, rng.lognormal(4.2, 1.1))), 2),
        "latitude": float(rng.uniform(-90, 90)),
        "longitude": float(rng.uniform(-180, 180)),
        "is_fraud": int(rng.random() < 0.08),
    }


def stream_transactions(batch_size: int = 20) -> pd.DataFrame:
    return pd.DataFrame([generate_live_transaction() for _ in range(batch_size)])
