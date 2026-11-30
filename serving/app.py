"""FastAPI online scoring service.

Run:  uvicorn serving.app:app --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs

Endpoints
  GET  /health         liveness + readiness (model vs fallback)
  GET  /metadata       model card (version, threshold, features)
  POST /predict        score one transaction
  POST /predict/batch  score up to 1,000 transactions in one call
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from serving.model_service import ModelService
from serving.schemas import (
    BatchRequest, BatchResponse, ErrorResponse, HealthResponse, Prediction, PredictResponse,
    Transaction,
)
from src.config import LOG_DIR, RAW_INPUT_FEATURES

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(message)s")
log = logging.getLogger("fraud_api")

# Every scored request is appended as one JSON line. This log is the input to the
# drift monitor (monitoring/drift.py) and to latency / error-rate dashboards.
pred_log = logging.getLogger("prediction_log")
pred_log.propagate = False
if os.getenv("PREDICTION_LOG", "1") == "1":
    LOG_DIR.mkdir(exist_ok=True)
    _h = logging.FileHandler(LOG_DIR / "predictions.jsonl")
    _h.setFormatter(logging.Formatter("%(message)s"))
    pred_log.addHandler(_h)
    pred_log.setLevel(logging.INFO)

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["started"] = time.time()
    try:
        STATE["svc"] = ModelService.load()
    except Exception as e:  # noqa: BLE001
        # Hard failure: even the fallback rule is unusable. Stay up and answer 503 so the
        # caller (payment gateway / load balancer) applies its own default instead of timing out.
        STATE["svc"] = None
        log.critical(json.dumps({"event": "startup_failed", "error": str(e)[:300]}))
    else:
        svc = STATE["svc"]
        log.info(json.dumps({"event": "startup", "model_version": svc.model_version,
                             "model_loaded": svc.model_ready, "load_errors": svc.load_errors}))
    yield
    STATE.clear()


app = FastAPI(title="Fraud Scoring Service", version="1.0.0", lifespan=lifespan)


def _svc() -> ModelService:
    svc = STATE.get("svc")
    if svc is None:
        raise HTTPException(status_code=503, detail="scoring unavailable: model and fallback rule failed to load")
    return svc


# ------------------------------------------------------------------ middleware
@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    request.state.request_id = rid
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["x-request-id"] = rid
    response.headers["x-latency-ms"] = f"{ms:.3f}"
    log.info(json.dumps({"event": "request", "rid": rid, "path": request.url.path,
                         "status": response.status_code, "latency_ms": round(ms, 3)}))
    return response


# ------------------------------------------------------------------ error handling
@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    detail = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]
    body = ErrorResponse(error="invalid_payload", detail=detail, request_id=request.state.request_id)
    return JSONResponse(status_code=422, content=body.model_dump())


@app.exception_handler(StarletteHTTPException)
async def http_handler(request: Request, exc: StarletteHTTPException):
    # Same structured body as every other error (404 unknown route, 503 unavailable, ...).
    body = ErrorResponse(error="unavailable" if exc.status_code == 503 else "http_error",
                         detail=str(exc.detail), request_id=getattr(request.state, "request_id", "-"))
    return JSONResponse(status_code=exc.status_code, content=body.model_dump())


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    log.exception("unhandled error")
    body = ErrorResponse(error="internal_error", detail=str(exc)[:200],
                         request_id=getattr(request.state, "request_id", "-"))
    return JSONResponse(status_code=500, content=body.model_dump())


# ------------------------------------------------------------------ endpoints
@app.get("/health", response_model=HealthResponse)
def health():
    svc = STATE.get("svc")
    if svc is None:
        return JSONResponse(status_code=503, content={"status": "unavailable"})
    return HealthResponse(
        status="ok" if svc.model_ready else "degraded",
        model_loaded=svc.model_ready, fallback_available=bool(svc.rule),
        model_version=svc.model_version, uptime_s=round(time.time() - STATE["started"], 1),
    )


@app.get("/metadata")
def metadata():
    c = _svc().card
    keys = ["model_version", "created_utc", "algorithm", "decision_threshold", "threshold_policy",
            "raw_input_features", "val_pr_auc", "test_pr_auc"]
    return {k: c.get(k) for k in keys} | {"fallback_rule": _svc().rule}


def _score(txs: list) -> list[Prediction]:
    svc = _svc()
    # Validated Pydantic objects -> float matrix in the training feature order (None -> NaN).
    raw = np.array([[getattr(t, c) for c in RAW_INPUT_FEATURES] for t in txs], dtype=float)
    r = svc.score_array(raw)
    preds = [
        Prediction(transaction_id=t.transaction_id, fraud_score=float(r["fraud_score"][i]),
                   is_fraud=bool(r["is_fraud"][i]), decision=str(r["decision"][i]),
                   threshold=r["threshold"], scoring_path=r["scoring_path"],
                   model_version=svc.model_version, warnings=r["warnings"][i])
        for i, t in enumerate(txs)
    ]
    if pred_log.handlers:
        now = time.time()
        for t, p in zip(txs, preds):
            pred_log.info(json.dumps({"ts": now, **t.model_dump(), "fraud_score": p.fraud_score,
                                      "is_fraud": p.is_fraud, "scoring_path": p.scoring_path}))
    return preds


@app.post("/predict", response_model=PredictResponse,
          responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse},
                     503: {"model": ErrorResponse}})
def predict(tx: Transaction):
    t0 = time.perf_counter()
    p = _score([tx])[0]
    return PredictResponse(**p.model_dump(), latency_ms=round((time.perf_counter() - t0) * 1000, 3))


@app.post("/predict/batch", response_model=BatchResponse,
          responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse},
                     503: {"model": ErrorResponse}})
def predict_batch(req: BatchRequest):
    t0 = time.perf_counter()
    preds = _score(req.transactions)
    return BatchResponse(n=len(preds), n_flagged=sum(p.is_fraud for p in preds),
                         latency_ms=round((time.perf_counter() - t0) * 1000, 3), predictions=preds)
