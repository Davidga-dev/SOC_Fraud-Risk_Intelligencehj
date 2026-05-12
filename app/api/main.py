from typing import Dict, List

from fastapi import FastAPI

from app.api.schemas import BatchScoreRequest, BatchScoreResponse, ScoreResponse, TransactionInput
from app.api.service import score_transactions
from app.backend.realtime.simulator import stream_transactions
from app.backend.utils.io import load_artifact
from app.pipeline import run_training_pipeline

app = FastAPI(
    title="AI Fraud Detection API",
    description="Real-time fraud scoring and risk intelligence endpoints for AML/Fraud teams.",
    version="1.0.0",
)


def _load_or_train() -> Dict[str, object]:
    try:
        models = load_artifact("models/fraud_models.joblib")
        feature_cols = load_artifact("models/feature_columns.joblib")
    except Exception:
        run_training_pipeline()
        models = load_artifact("models/fraud_models.joblib")
        feature_cols = load_artifact("models/feature_columns.joblib")
    return {"models": models, "feature_cols": feature_cols}


STATE = _load_or_train()


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": "fraud-risk-api"}


@app.post("/score", response_model=ScoreResponse)
def score_single(transaction: TransactionInput) -> ScoreResponse:
    scored = score_transactions([transaction.model_dump()], STATE["models"], STATE["feature_cols"])
    row = scored.iloc[0]
    return ScoreResponse(
        tx_id=str(row["tx_id"]),
        user_id=str(row["user_id"]),
        risk_score=float(row["risk_score"]),
        risk_level=str(row["risk_level"]),
        ml_fraud_probability=float(row["ml_fraud_probability"]),
        model_confidence=float(row.get("model_confidence", 0.0)),
        rules_score=float(row["rules_score"]),
    )


@app.post("/score/batch", response_model=BatchScoreResponse)
def score_batch(request: BatchScoreRequest) -> BatchScoreResponse:
    scored = score_transactions([tx.model_dump() for tx in request.transactions], STATE["models"], STATE["feature_cols"])
    payload: List[ScoreResponse] = []
    for _, row in scored.iterrows():
        payload.append(
            ScoreResponse(
                tx_id=str(row["tx_id"]),
                user_id=str(row["user_id"]),
                risk_score=float(row["risk_score"]),
                risk_level=str(row["risk_level"]),
                ml_fraud_probability=float(row["ml_fraud_probability"]),
                model_confidence=float(row.get("model_confidence", 0.0)),
                rules_score=float(row["rules_score"]),
            )
        )
    high_risk_count = sum(1 for r in payload if r.risk_level == "High Risk")
    return BatchScoreResponse(scored=payload, high_risk_count=high_risk_count)


@app.get("/realtime/simulated-alerts")
def realtime_alerts(batch_size: int = 30) -> Dict[str, object]:
    live_batch = stream_transactions(batch_size=batch_size).to_dict(orient="records")
    scored = score_transactions(live_batch, STATE["models"], STATE["feature_cols"])
    alerts = scored[scored["risk_level"] == "High Risk"].sort_values("risk_score", ascending=False)
    return {
        "batch_size": batch_size,
        "high_risk_alerts": len(alerts),
        "alerts": alerts[
            ["tx_id", "user_id", "amount", "country", "device_type", "risk_score", "ml_fraud_probability", "model_confidence"]
        ]
        .head(20)
        .to_dict(orient="records"),
    }
