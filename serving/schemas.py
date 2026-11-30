"""Pydantic v2 input/output contracts for the fraud-scoring API.

Validation policy (each rule has a test in tests/test_schemas.py):
  * unknown fields            -> 422 (extra="forbid"; catches client-side schema drift)
  * NaN / +-inf in any number  -> 422 (allow_inf_nan=False)
  * Amount missing / < 0 / > 1e6 -> 422 (business-critical, never imputed)
  * V1..V28 individually missing -> accepted, imputed with the TRAIN median, and
                                    reported back in `warnings`
  * fewer than 14 of V1..V28 present -> 422 (too little signal to score honestly)
  * Time missing -> accepted (time-of-day imputed), warning returned
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from src.config import AMOUNT_MAX, MAX_BATCH, PCA_FEATURES

MIN_PCA_PRESENT = 14


class _TransactionBase(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "transaction_id": "tx_demo_001", "Time": 151400.0, "Amount": 49.99,
                **{f"V{i}": 0.0 for i in range(1, 29)},
            }
        },
    )

    transaction_id: str = Field(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_\-:.]+$")
    Time: Optional[float] = Field(None, ge=0, description="Seconds since the reference epoch; only time-of-day is used.")
    Amount: float = Field(..., ge=0, le=AMOUNT_MAX, description="Transaction amount in EUR.")

    @model_validator(mode="after")
    def _enough_signal(self):
        present = sum(getattr(self, c) is not None for c in PCA_FEATURES)
        if present < MIN_PCA_PRESENT:
            raise ValueError(
                f"only {present}/28 of V1..V28 supplied; at least {MIN_PCA_PRESENT} are required to score"
            )
        return self


Transaction = create_model(
    "Transaction",
    __base__=_TransactionBase,
    **{c: (Optional[float], Field(None, description=f"PCA component {c}")) for c in PCA_FEATURES},
)


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: list[Transaction] = Field(..., min_length=1, max_length=MAX_BATCH)


class Prediction(BaseModel):
    transaction_id: str
    fraud_score: float = Field(..., ge=0, le=1, description="Model risk score (ranking score, not a calibrated probability).")
    is_fraud: bool
    decision: Literal["REVIEW", "APPROVE"]
    threshold: float
    scoring_path: Literal["model", "fallback_rule"]
    model_version: str
    warnings: list[str] = []


class PredictResponse(Prediction):
    latency_ms: float


class BatchResponse(BaseModel):
    n: int
    n_flagged: int
    latency_ms: float
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    fallback_available: bool
    model_version: str
    uptime_s: float


class ErrorResponse(BaseModel):
    error: str
    detail: list | str
    request_id: str
