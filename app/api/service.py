from datetime import datetime
from typing import Dict, List

import pandas as pd

from app.backend.features.engineering import build_features
from app.backend.ml.inference import predict_fraud_probability
from app.backend.network.graph_analysis import compute_network_risk
from app.backend.risk.scoring import calculate_risk_score
from app.backend.rules.fraud_rules import apply_fraud_rules


def _normalize_transactions(transactions: List[Dict]) -> pd.DataFrame:
    work = []
    now_iso = datetime.utcnow().isoformat()
    for idx, tx in enumerate(transactions, start=1):
        tx = dict(tx)
        tx["tx_id"] = tx.get("tx_id") or f"API{idx:07d}"
        tx["timestamp"] = tx.get("timestamp") or now_iso
        work.append(tx)
    return pd.DataFrame(work)


def score_transactions(transactions: List[Dict], models: Dict[str, object], feature_cols: List[str]) -> pd.DataFrame:
    raw = _normalize_transactions(transactions)
    featured = build_features(raw)
    ruled = apply_fraud_rules(featured)
    net_scored, _ = compute_network_risk(ruled)
    ml_scored = predict_fraud_probability(net_scored, models, feature_cols)
    final = calculate_risk_score(ml_scored)
    return final
