"""
Pydantic Schemas — Request & Response models for FastAPI endpoints.
Strong typing ensures data validation happens before model inference.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, field_validator


class TransactionRequest(BaseModel):
    transaction_id: str = Field(..., example="txn_abc123")
    user_id: str = Field(..., example="USER_00042")
    timestamp: str = Field(..., example="2024-06-01T14:32:00")
    amount: float = Field(..., gt=0, example=4999.0)
    merchant_category: str = Field(..., example="electronics")
    merchant_id: str = Field(..., example="MERCH_001")
    payment_method: str = Field(..., example="upi")
    city: str = Field(..., example="Mumbai")
    is_international: int = Field(default=0, ge=0, le=1)
    device_mismatch: int = Field(default=0, ge=0, le=1)

    @field_validator("payment_method")
    @classmethod
    def validate_payment_method(cls, v):
        allowed = ["upi", "credit_card", "debit_card", "netbanking"]
        if v not in allowed:
            raise ValueError(f"payment_method must be one of {allowed}")
        return v

    @field_validator("merchant_category")
    @classmethod
    def validate_merchant_category(cls, v):
        allowed = [
            "grocery", "electronics", "fuel", "restaurant", "travel",
            "healthcare", "utilities", "entertainment", "fashion", "jewellery"
        ]
        if v not in allowed:
            raise ValueError(f"merchant_category must be one of {allowed}")
        return v

    model_config = {
        "json_schema_extra": {
            "example": {
                "transaction_id": "txn_20240601_001",
                "user_id": "USER_00042",
                "timestamp": "2024-06-01T02:15:00",
                "amount": 89999.0,
                "merchant_category": "jewellery",
                "merchant_id": "MERCH_JWL_007",
                "payment_method": "credit_card",
                "city": "Dubai",
                "is_international": 1,
                "device_mismatch": 1,
            }
        }
    }


class ShapReason(BaseModel):
    feature: str
    shap_value: float
    direction: str
    feature_value: float


class TransactionResponse(BaseModel):
    transaction_id: str
    user_id: str
    fraud_probability: float
    is_fraud: bool
    is_high_confidence: bool
    risk_level: str
    top_reasons: List[ShapReason]
    latency_ms: float


class BatchRequest(BaseModel):
    transactions: List[TransactionRequest] = Field(...)


class BatchResponse(BaseModel):
    results: List[TransactionResponse]
    total: int
    fraud_detected: int
    fraud_rate: float
