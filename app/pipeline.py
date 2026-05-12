from typing import Dict, Tuple

import pandas as pd

from app.backend.config import FEATURE_DATA_PATH, RAW_DATA_PATH
from app.backend.data.ingestion import load_or_generate_transactions
from app.backend.features.engineering import build_features
from app.backend.ml.inference import predict_fraud_probability
from app.backend.ml.train import save_evaluation_artifacts, save_models, train_models
from app.backend.network.graph_analysis import compute_network_risk
from app.backend.risk.scoring import calculate_risk_score
from app.backend.rules.fraud_rules import apply_fraud_rules
from app.backend.utils.io import save_dataframe


def run_training_pipeline(n_rows: int = 8000) -> Tuple[pd.DataFrame, Dict[str, str]]:
    raw_df = load_or_generate_transactions(n_rows=n_rows)
    save_dataframe(raw_df, RAW_DATA_PATH)

    featured = build_features(raw_df)
    ruled = apply_fraud_rules(featured)
    graph_df, _ = compute_network_risk(ruled)

    models, metrics, feature_cols = train_models(graph_df)
    scored_ml = predict_fraud_probability(graph_df, models, feature_cols)
    scored = calculate_risk_score(scored_ml)

    save_models(models, feature_cols)
    save_evaluation_artifacts(metrics)
    save_dataframe(scored, FEATURE_DATA_PATH)

    return scored, metrics
