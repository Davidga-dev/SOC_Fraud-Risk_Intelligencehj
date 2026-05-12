from typing import List, Optional

from pydantic import BaseModel, Field


class TransactionInput(BaseModel):
    tx_id: Optional[str] = None
    timestamp: Optional[str] = None
    user_id: str
    account_id: str
    merchant_id: str
    ip_address: str
    country: str
    device_type: str
    channel: str
    transaction_type: str
    amount: float = Field(gt=0)
    latitude: float
    longitude: float
    is_fraud: Optional[int] = 0


class ScoreResponse(BaseModel):
    tx_id: str
    user_id: str
    risk_score: float
    risk_level: str
    ml_fraud_probability: float
    model_confidence: float
    rules_score: float


class BatchScoreRequest(BaseModel):
    transactions: List[TransactionInput]


class BatchScoreResponse(BaseModel):
    scored: List[ScoreResponse]
    high_risk_count: int
