from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_DATA_PATH = DATA_DIR / "transactions.csv"
FEATURE_DATA_PATH = DATA_DIR / "transactions_features.csv"

RANDOM_STATE = 42

COUNTRY_RISK = {
    "US": 0.05,
    "GB": 0.08,
    "DE": 0.07,
    "FR": 0.07,
    "ES": 0.06,
    "BR": 0.15,
    "MX": 0.14,
    "NG": 0.30,
    "RU": 0.22,
    "CN": 0.18,
    "PK": 0.28,
}

DEVICE_RISK = {
    "known_device": 0.05,
    "new_device": 0.25,
    "emulator": 0.35,
    "rooted_device": 0.40,
}
