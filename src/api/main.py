"""
FastAPI Application — Fraud Detection Engine
Exposes REST endpoints for real-time transaction scoring.
"""

import time
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

from src.api.schemas import TransactionRequest, TransactionResponse, BatchRequest, BatchResponse
from src.model.inference import detector
from src.utils.logger import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Fraud Detection Engine...")
    detector.load()
    logger.info("Model loaded and ready")
    yield
    logger.info("Shutting down...")


app = FastAPI(
    title="Real-Time Fraud Detection Engine",
    description="Scores UPI/credit card transactions for fraud in <50ms using XGBoost + SHAP",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_request_count = 0
_fraud_count = 0
_total_latency = 0.0


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_ready": detector.is_ready,
        "timestamp": time.time(),
    }


@app.get("/model/info")
async def model_info():
    """Returns model version, metrics, and threshold."""
    return detector.get_model_info()


@app.post("/predict", response_model=TransactionResponse)
async def predict_single(request: TransactionRequest, background_tasks: BackgroundTasks):
    """
    Score a single transaction for fraud.
    
    - **Returns** fraud probability, risk level, SHAP explanations
    - **Latency target**: < 50ms P99
    - **Use case**: Real-time payment gateway integration
    """
    global _request_count, _fraud_count, _total_latency

    if not detector.is_ready:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training first.")

    try:
        raw = request.model_dump()
        result = detector.predict(raw)

        _request_count += 1
        _total_latency += result["latency_ms"]
        if result["is_fraud"]:
            _fraud_count += 1

        background_tasks.add_task(log_prediction, result)

        return TransactionResponse(**result)

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchResponse)
async def predict_batch(request: BatchRequest):
    """
    Score multiple transactions in one call.
    
    - **Max batch size**: 100 transactions
    - **Use case**: Batch risk scoring, backfill, analytics
    """
    if len(request.transactions) > 100:
        raise HTTPException(status_code=400, detail="Max batch size is 100 transactions.")

    if not detector.is_ready:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    try:
        raw_list = [t.model_dump() for t in request.transactions]
        results = detector.predict_batch(raw_list)

        fraud_count = sum(1 for r in results if r["is_fraud"])

        return BatchResponse(
            results=[TransactionResponse(**r) for r in results],
            total=len(results),
            fraud_detected=fraud_count,
            fraud_rate=round(fraud_count / len(results), 4) if results else 0,
        )
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/explain/{transaction_id}")
async def explain_transaction(transaction_id: str):
    """
    Returns SHAP-based explanation for a previously scored transaction.
    
    - **Use case**: Compliance, customer dispute resolution, audit trails
    """
    return JSONResponse({
        "transaction_id": transaction_id,
        "message": "In production, this fetches the stored SHAP values from DB for this txn_id.",
        "shap_docs": "https://shap.readthedocs.io/",
    })


@app.get("/metrics")
async def get_metrics():
    """Live operational metrics for the Grafana dashboard."""
    avg_latency = round(_total_latency / max(_request_count, 1), 2)
    fraud_rate = round(_fraud_count / max(_request_count, 1) * 100, 3)

    return {
        "total_requests": _request_count,
        "fraud_detected": _fraud_count,
        "fraud_rate_percent": fraud_rate,
        "avg_latency_ms": avg_latency,
        "model_info": detector.get_model_info(),
    }


def log_prediction(result: dict):
    """Background task: log prediction to DB, trigger alert if high-confidence fraud."""
    if result.get("is_high_confidence"):
        logger.warning(
            f"HIGH CONFIDENCE FRAUD | txn={result['transaction_id']} | "
            f"user={result['user_id']} | prob={result['fraud_probability']}"
        )
    else:
        logger.debug(
            f"Scored txn={result['transaction_id']} | "
            f"prob={result['fraud_probability']} | latency={result['latency_ms']}ms"
        )


if __name__ == "__main__":
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)
