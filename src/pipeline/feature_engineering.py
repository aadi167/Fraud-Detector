"""
Feature Engineering Pipeline
Transforms raw transaction data into ML-ready features.
Redis is used as a real-time feature store for velocity/aggregation features.
"""

import json
import time
from typing import Dict, Any, Optional
import redis
import pandas as pd
import numpy as np

from src.utils.config import settings
from src.utils.logger import logger


FEATURE_COLUMNS = [
    "amount",
    "txn_hour",
    "txn_day_of_week",
    "txn_hour_deviation",
    "amount_deviation_from_avg",
    "velocity_1hr",
    "velocity_24hr",
    "is_high_risk_category",
    "is_odd_hour",
    "is_international",
    "device_mismatch",
    "payment_method_encoded",
    "merchant_category_encoded",
]

PAYMENT_METHOD_MAP = {"upi": 0, "credit_card": 1, "debit_card": 2, "netbanking": 3}
MERCHANT_CATEGORY_MAP = {
    "grocery": 0, "electronics": 1, "fuel": 2, "restaurant": 3,
    "travel": 4, "healthcare": 5, "utilities": 6,
    "entertainment": 7, "fashion": 8, "jewellery": 9
}


class FeatureStore:
    """
    Redis-backed feature store for real-time per-user aggregations.
    Stores: transaction velocity, running avg amount, last transaction metadata.
    TTL windows: 1hr = 3600s, 24hr = 86400s
    """

    def __init__(self):
        try:
            self.redis = redis.Redis(
                host=settings.REDIS_HOST,
                port=settings.REDIS_PORT,
                db=settings.REDIS_DB,
                password=settings.REDIS_PASSWORD or None,
                decode_responses=True,
                socket_connect_timeout=2,
            )
            self.redis.ping()
            logger.info("Redis feature store connected")
        except Exception as e:
            logger.warning(f"Redis unavailable, using in-memory fallback: {e}")
            self.redis = None
        self._memory_store: Dict = {}

    def _set(self, key: str, value: str, ttl: Optional[int] = None):
        if self.redis:
            self.redis.set(key, value, ex=ttl)
        else:
            self._memory_store[key] = value

    def _get(self, key: str) -> Optional[str]:
        if self.redis:
            return self.redis.get(key)
        return self._memory_store.get(key)

    def _incr(self, key: str, ttl: int) -> int:
        if self.redis:
            val = self.redis.incr(key)
            if val == 1:
                self.redis.expire(key, ttl)
            return val
        current = int(self._memory_store.get(key, 0))
        self._memory_store[key] = str(current + 1)
        return current + 1

    def get_user_velocity(self, user_id: str) -> Dict[str, int]:
        """Count transactions in last 1hr and 24hr windows."""
        key_1hr = f"velocity:1hr:{user_id}"
        key_24hr = f"velocity:24hr:{user_id}"
        return {
            "velocity_1hr": int(self._get(key_1hr) or 0),
            "velocity_24hr": int(self._get(key_24hr) or 0),
        }

    def increment_velocity(self, user_id: str):
        """Increment user's transaction velocity counters."""
        self._incr(f"velocity:1hr:{user_id}", ttl=3600)
        self._incr(f"velocity:24hr:{user_id}", ttl=86400)

    def get_user_avg_amount(self, user_id: str) -> float:
        """Get exponential moving average of user's transaction amount."""
        key = f"avg_amount:{user_id}"
        val = self._get(key)
        return float(val) if val else 1000.0

    def update_user_avg_amount(self, user_id: str, amount: float):
        """Update EMA of user's transaction amount (alpha=0.1)."""
        current_avg = self.get_user_avg_amount(user_id)
        alpha = 0.1
        new_avg = alpha * amount + (1 - alpha) * current_avg
        self._set(f"avg_amount:{user_id}", str(round(new_avg, 2)), ttl=86400 * 30)


feature_store = FeatureStore()


def engineer_features(raw_txn: Dict[str, Any]) -> Dict[str, Any]:
    """
    Transform a raw transaction dict into ML-ready features.
    Also updates Redis feature store after feature extraction.
    """
    user_id = raw_txn["user_id"]
    amount = float(raw_txn["amount"])
    timestamp = raw_txn.get("timestamp", "")

    import datetime
    try:
        dt = datetime.datetime.fromisoformat(timestamp)
    except Exception:
        dt = datetime.datetime.now()

    txn_hour = dt.hour
    txn_dow = dt.weekday()

    velocity = feature_store.get_user_velocity(user_id)
    avg_amount = feature_store.get_user_avg_amount(user_id)

    features = {
        "amount": amount,
        "txn_hour": txn_hour,
        "txn_day_of_week": txn_dow,
        "txn_hour_deviation": abs(txn_hour - 14),
        "amount_deviation_from_avg": round(amount / (avg_amount + 1e-9), 4),
        "velocity_1hr": velocity["velocity_1hr"],
        "velocity_24hr": velocity["velocity_24hr"],
        "is_high_risk_category": int(raw_txn.get("merchant_category", "") in ["jewellery", "electronics", "travel"]),
        "is_odd_hour": int(0 <= txn_hour <= 5),
        "is_international": int(raw_txn.get("is_international", 0)),
        "device_mismatch": int(raw_txn.get("device_mismatch", 0)),
        "payment_method_encoded": PAYMENT_METHOD_MAP.get(raw_txn.get("payment_method", "upi"), 0),
        "merchant_category_encoded": MERCHANT_CATEGORY_MAP.get(raw_txn.get("merchant_category", "grocery"), 0),
    }

    feature_store.increment_velocity(user_id)
    feature_store.update_user_avg_amount(user_id, amount)

    return features


def features_to_array(features: Dict[str, Any]) -> np.ndarray:
    """Convert feature dict to numpy array in model's expected column order."""
    return np.array([[features[col] for col in FEATURE_COLUMNS]])


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess a full dataframe for batch training."""
    df = df.copy()
    df["payment_method_encoded"] = df["payment_method"].map(PAYMENT_METHOD_MAP).fillna(0).astype(int)
    df["merchant_category_encoded"] = df["merchant_category"].map(MERCHANT_CATEGORY_MAP).fillna(0).astype(int)
    df["is_high_risk_category"] = df["merchant_category"].isin(["jewellery", "electronics", "travel"]).astype(int)
    df["is_odd_hour"] = df["txn_hour"].apply(lambda h: int(0 <= h <= 5))
    return df
