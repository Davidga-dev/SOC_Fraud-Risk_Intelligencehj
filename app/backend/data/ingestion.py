from pathlib import Path
from typing import List

import pandas as pd

from app.backend.config import DATA_DIR
from app.backend.data.synthetic_data import generate_transactions


EXPECTED_COLUMNS: List[str] = [
    "tx_id",
    "timestamp",
    "user_id",
    "account_id",
    "merchant_id",
    "ip_address",
    "country",
    "device_type",
    "channel",
    "transaction_type",
    "amount",
    "latitude",
    "longitude",
    "is_fraud",
]


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    rename_map = {
        "TransactionID": "tx_id",
        "Time": "timestamp",
        "Amount": "amount",
        "Class": "is_fraud",
        "country_code": "country",
        "device": "device_type",
        "ip": "ip_address",
    }
    work = work.rename(columns=rename_map)

    for col in EXPECTED_COLUMNS:
        if col not in work.columns:
            if col in {"country"}:
                work[col] = "US"
            elif col in {"device_type"}:
                work[col] = "known_device"
            elif col in {"channel"}:
                work[col] = "web"
            elif col in {"transaction_type"}:
                work[col] = "purchase"
            elif col in {"user_id"}:
                work[col] = "U00001"
            elif col in {"account_id"}:
                work[col] = "A00001"
            elif col in {"merchant_id"}:
                work[col] = "M0001"
            elif col in {"ip_address"}:
                work[col] = "10.0.0.1"
            elif col in {"tx_id"}:
                work[col] = [f"T{i:07d}" for i in range(1, len(work) + 1)]
            elif col in {"timestamp"}:
                work[col] = pd.Timestamp.utcnow().isoformat()
            elif col in {"latitude", "longitude"}:
                work[col] = 0.0
            elif col in {"is_fraud"}:
                work[col] = 0
            else:
                work[col] = 0

    return work[EXPECTED_COLUMNS]


def load_or_generate_transactions(n_rows: int = 8000) -> pd.DataFrame:
    external_dir = DATA_DIR / "external"
    candidates = [
        external_dir / "financial_fraud.csv",
        external_dir / "creditcard.csv",
        external_dir / "transactions.csv",
    ]
    for dataset_path in candidates:
        if Path(dataset_path).exists():
            df = pd.read_csv(dataset_path)
            return _normalize_columns(df)

    return generate_transactions(n_rows=n_rows)
