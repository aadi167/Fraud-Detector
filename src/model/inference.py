"""
Inference Engine
Loads trained model + scaler, runs predictions, generates SHAP explanations.
Designed for sub-50ms latency on a single transaction.
"""

import json
import time
import joblib
import numpy as np
import pandas as pd
import shap
from typing import Dict, Any, List, Optional

from src.pipeline.feature_engineering import engineer_features, features_to_array, FEATURE_COLUMNS
from src.utils.config import settings
from src.utils.logger import logger


class FraudDetector:
    """
    Singleton inference class.
    Loads model artifacts once at startup to avoid per-request disk I/O.
    """
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    def load(self, model_path: str = None):
        if self._loaded:
            return

        model_path = model_path or settings.MODEL_PATH
        try:
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(model_path.replace("fraud_model", "scaler"))
            self.explainer = joblib.load(model_path.replace("fraud_model", "shap_explainer"))
            with open("models/metrics.json") as f:
                self.model_metrics = json.load(f)
            self._loaded = True
            logger.info(f"Model loaded from {model_path} | AUC: {self.model_metrics.get('auc_roc')}")
        except FileNotFoundError:
            logger.warning("Model files not found. Run src/model/train.py first.")
            self._loaded = False

    @property
    def is_ready(self) -> bool:
        return self._loaded

    def predict(self, raw_transaction: Dict[str, Any]) -> Dict[str, Any]:
        """
        Score a single raw transaction.
        Returns fraud probability, decision, and top SHAP reasons.
        
        Typical latency breakdown:
          - Feature engineering:  ~5ms  (Redis lookups)
          - Model inference:      ~8ms  (XGBoost, 500 trees)
          - SHAP explanation:     ~5ms  (TreeExplainer, fast)
          Total:                  ~18ms
        """
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call .load() first.")

        t0 = time.time()

        features = engineer_features(raw_transaction)
        feature_array = features_to_array(features)
        feature_df = pd.DataFrame(feature_array, columns=FEATURE_COLUMNS)
        feature_scaled = self.scaler.transform(feature_df)
        feature_scaled_df = pd.DataFrame(feature_scaled, columns=FEATURE_COLUMNS)

        fraud_probability = float(self.model.predict_proba(feature_scaled_df)[0][1])
        is_fraud = fraud_probability >= settings.MODEL_THRESHOLD
        is_high_confidence_fraud = fraud_probability >= settings.FRAUD_ALERT_THRESHOLD

        shap_explanation = self._explain(feature_scaled_df)

        latency_ms = round((time.time() - t0) * 1000, 2)

        return {
            "transaction_id": raw_transaction.get("transaction_id", "unknown"),
            "user_id": raw_transaction.get("user_id", "unknown"),
            "fraud_probability": round(fraud_probability, 4),
            "is_fraud": is_fraud,
            "is_high_confidence": is_high_confidence_fraud,
            "risk_level": self._risk_level(fraud_probability),
            "top_reasons": shap_explanation,
            "features_used": features,
            "latency_ms": latency_ms,
        }

    def predict_batch(self, transactions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Score multiple transactions. Useful for backfill or bulk scoring."""
        return [self.predict(txn) for txn in transactions]

    def _explain(self, feature_df: pd.DataFrame) -> List[Dict]:
        """
        Return top 5 SHAP feature contributions.
        Positive SHAP = pushed toward fraud. Negative = pushed toward legit.
        
        This is critical for compliance — RBI mandates explainability
        when blocking/flagging financial transactions.
        """
        try:
            shap_values = self.explainer.shap_values(feature_df)
            contributions = list(zip(FEATURE_COLUMNS, shap_values[0]))
            contributions.sort(key=lambda x: abs(x[1]), reverse=True)

            top_reasons = []
            for feat, val in contributions[:5]:
                top_reasons.append({
                    "feature": feat,
                    "shap_value": round(float(val), 4),
                    "direction": "toward_fraud" if val > 0 else "toward_legit",
                    "feature_value": round(float(feature_df[feat].iloc[0]), 4),
                })
            return top_reasons
        except Exception as e:
            logger.warning(f"SHAP explanation failed: {e}")
            return []

    def _risk_level(self, probability: float) -> str:
        if probability < 0.3:
            return "LOW"
        elif probability < 0.5:
            return "MEDIUM"
        elif probability < 0.8:
            return "HIGH"
        else:
            return "CRITICAL"

    def get_model_info(self) -> Dict:
        if not self._loaded:
            return {"status": "not_loaded"}
        return {
            "status": "loaded",
            "threshold": settings.MODEL_THRESHOLD,
            "metrics": self.model_metrics,
            "feature_count": len(FEATURE_COLUMNS),
        }


detector = FraudDetector()
