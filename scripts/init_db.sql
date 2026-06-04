-- Fraud Detection Database Schema
-- Run automatically by Docker on first start

CREATE TABLE IF NOT EXISTS transactions (
    id              SERIAL PRIMARY KEY,
    transaction_id  VARCHAR(100) UNIQUE NOT NULL,
    user_id         VARCHAR(50) NOT NULL,
    amount          NUMERIC(12, 2) NOT NULL,
    merchant_category VARCHAR(50),
    payment_method  VARCHAR(30),
    city            VARCHAR(100),
    is_international BOOLEAN DEFAULT FALSE,
    device_mismatch  BOOLEAN DEFAULT FALSE,
    timestamp       TIMESTAMP NOT NULL,
    created_at      TIMESTAMP DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS fraud_predictions (
    id                  SERIAL PRIMARY KEY,
    transaction_id      VARCHAR(100) REFERENCES transactions(transaction_id),
    fraud_probability   NUMERIC(6, 4) NOT NULL,
    is_fraud            BOOLEAN NOT NULL,
    risk_level          VARCHAR(20) NOT NULL,
    top_reasons         JSONB,
    latency_ms          NUMERIC(8, 2),
    model_version       VARCHAR(50) DEFAULT 'v1.0',
    scored_at           TIMESTAMP DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS fraud_alerts (
    id              SERIAL PRIMARY KEY,
    transaction_id  VARCHAR(100),
    user_id         VARCHAR(50),
    alert_type      VARCHAR(50),
    action          VARCHAR(20),
    risk_level      VARCHAR(20),
    fraud_probability NUMERIC(6, 4),
    resolved        BOOLEAN DEFAULT FALSE,
    resolved_at     TIMESTAMP,
    created_at      TIMESTAMP DEFAULT NOW()
);

CREATE INDEX idx_transactions_user_id ON transactions(user_id);
CREATE INDEX idx_transactions_timestamp ON transactions(timestamp);
CREATE INDEX idx_predictions_transaction_id ON fraud_predictions(transaction_id);
CREATE INDEX idx_alerts_user_id ON fraud_alerts(user_id);
CREATE INDEX idx_alerts_resolved ON fraud_alerts(resolved);
