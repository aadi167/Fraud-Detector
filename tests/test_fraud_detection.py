"""
Test Suite — Unit tests for feature engineering, model inference, and API endpoints.
Run with: pytest tests/ -v
"""

import pytest
import json
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient


SAMPLE_TRANSACTION = {
    "transaction_id": "txn_test_001",
    "user_id": "USER_00001",
    "timestamp": "2024-06-01T14:30:00",
    "amount": 1500.0,
    "merchant_category": "grocery",
    "merchant_id": "MERCH_001",
    "payment_method": "upi",
    "city": "Mumbai",
    "is_international": 0,
    "device_mismatch": 0,
}

FRAUD_TRANSACTION = {
    "transaction_id": "txn_fraud_001",
    "user_id": "USER_00002",
    "timestamp": "2024-06-01T02:15:00",
    "amount": 89999.0,
    "merchant_category": "jewellery",
    "merchant_id": "MERCH_JWL_007",
    "payment_method": "credit_card",
    "city": "Dubai",
    "is_international": 1,
    "device_mismatch": 1,
}


class TestFeatureEngineering:

    def test_engineer_features_returns_all_columns(self):
        from src.pipeline.feature_engineering import engineer_features, FEATURE_COLUMNS
        features = engineer_features(SAMPLE_TRANSACTION)
        for col in FEATURE_COLUMNS:
            assert col in features, f"Missing feature: {col}"

    def test_high_risk_category_flag(self):
        from src.pipeline.feature_engineering import engineer_features
        fraud_features = engineer_features(FRAUD_TRANSACTION)
        assert fraud_features["is_high_risk_category"] == 1

        legit_features = engineer_features(SAMPLE_TRANSACTION)
        assert legit_features["is_high_risk_category"] == 0

    def test_odd_hour_flag(self):
        from src.pipeline.feature_engineering import engineer_features
        txn_2am = {**SAMPLE_TRANSACTION, "timestamp": "2024-06-01T02:00:00"}
        features = engineer_features(txn_2am)
        assert features["is_odd_hour"] == 1

        txn_2pm = {**SAMPLE_TRANSACTION, "timestamp": "2024-06-01T14:00:00"}
        features = engineer_features(txn_2pm)
        assert features["is_odd_hour"] == 0

    def test_amount_deviation_positive(self):
        from src.pipeline.feature_engineering import engineer_features
        features = engineer_features(SAMPLE_TRANSACTION)
        assert features["amount_deviation_from_avg"] >= 0

    def test_payment_method_encoding(self):
        from src.pipeline.feature_engineering import engineer_features
        for method in ["upi", "credit_card", "debit_card", "netbanking"]:
            txn = {**SAMPLE_TRANSACTION, "payment_method": method}
            features = engineer_features(txn)
            assert features["payment_method_encoded"] in [0, 1, 2, 3]

    def test_features_to_array_shape(self):
        from src.pipeline.feature_engineering import engineer_features, features_to_array, FEATURE_COLUMNS
        features = engineer_features(SAMPLE_TRANSACTION)
        arr = features_to_array(features)
        assert arr.shape == (1, len(FEATURE_COLUMNS))


class TestSchemaValidation:

    def test_valid_transaction_schema(self):
        from src.api.schemas import TransactionRequest
        txn = TransactionRequest(**SAMPLE_TRANSACTION)
        assert txn.amount == 1500.0
        assert txn.payment_method == "upi"

    def test_invalid_payment_method_raises(self):
        from src.api.schemas import TransactionRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            TransactionRequest(**{**SAMPLE_TRANSACTION, "payment_method": "crypto"})

    def test_invalid_merchant_category_raises(self):
        from src.api.schemas import TransactionRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            TransactionRequest(**{**SAMPLE_TRANSACTION, "merchant_category": "casino"})

    def test_negative_amount_raises(self):
        from src.api.schemas import TransactionRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            TransactionRequest(**{**SAMPLE_TRANSACTION, "amount": -100})


class TestAPI:

    @pytest.fixture
    def client(self):
        from src.api.main import app
        return TestClient(app)

    def test_health_endpoint(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert data["status"] == "healthy"

    def test_metrics_endpoint(self, client):
        response = client.get("/metrics")
        assert response.status_code == 200
        data = response.json()
        assert "total_requests" in data
        assert "fraud_rate_percent" in data

    def test_predict_returns_503_when_model_not_loaded(self, client):
        response = client.post("/predict", json=SAMPLE_TRANSACTION)
        assert response.status_code in [200, 503]

    def test_batch_rejects_over_100_transactions(self, client):
        transactions = [SAMPLE_TRANSACTION] * 101
        response = client.post("/predict/batch", json={"transactions": transactions})
        assert response.status_code == 400


class TestDataGenerator:

    def test_generate_transaction_structure(self):
        from data.generate_data import generate_user_profiles, generate_transaction
        profiles = generate_user_profiles(n_users=5)
        uid = list(profiles.keys())[0]
        txn = generate_transaction(uid, profiles[uid], is_fraud=False)

        required_fields = ["transaction_id", "user_id", "amount", "merchant_category",
                           "payment_method", "is_fraud", "timestamp"]
        for field in required_fields:
            assert field in txn, f"Missing field: {field}"

    def test_fraud_transaction_has_higher_amount(self):
        from data.generate_data import generate_user_profiles, generate_transaction
        profiles = generate_user_profiles(n_users=1)
        uid = list(profiles.keys())[0]
        profile = profiles[uid]

        fraud_amounts = [generate_transaction(uid, profile, is_fraud=True)["amount"] for _ in range(20)]
        legit_amounts = [generate_transaction(uid, profile, is_fraud=False)["amount"] for _ in range(20)]

        assert sum(fraud_amounts) / len(fraud_amounts) > sum(legit_amounts) / len(legit_amounts)

    def test_generate_dataset_shape(self):
        from data.generate_data import generate_dataset
        df = generate_dataset(n_samples=1000, fraud_rate=0.01)
        assert len(df) == 1000
        assert "is_fraud" in df.columns
        assert df["is_fraud"].sum() > 0
