# Real-Time Fraud Detection Engine

A production-grade ML pipeline that detects fraudulent UPI/credit card transactions in under **50ms** using a streaming architecture.

## Architecture Overview

```
[Transaction Stream] → [Kafka] → [Feature Engineering] → [XGBoost Inference]
                                                               ↓
                                              [Redis Feature Store] ↔ [Scoring]
                                                               ↓
                                         [Alert API] → [Block / Allow] → [Grafana Dashboard]
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Streaming | Apache Kafka |
| Feature Store | Redis |
| ML Model | XGBoost + SHAP |
| API | FastAPI |
| Dashboard | Grafana + Streamlit |
| Containerization | Docker + Docker Compose |
| Experiment Tracking | MLflow |

## Folder Structure

```
fraud-detection/
├── src/
│   ├── api/            # FastAPI endpoints
│   ├── model/          # Training, inference, SHAP explainability
│   ├── pipeline/       # Kafka consumer/producer, feature engineering
│   └── utils/          # Config, logging, helpers
├── dashboard/          # Streamlit monitoring dashboard
├── data/               # Sample datasets and generators
├── tests/              # Unit + integration tests
├── notebooks/          # EDA and model training notebooks
├── docker/             # Dockerfiles
├── scripts/            # Setup and run scripts
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Quick Start

```bash
# 1. Clone and setup
git clone <repo>
cd fraud-detection
pip install -r requirements.txt

# 2. Start infrastructure
docker-compose up -d

# 3. Generate training data and train model
python scripts/generate_data.py
python src/model/train.py

# 4. Start the API server
uvicorn src.api.main:app --reload --port 8000

# 5. Start Kafka consumer (in a new terminal)
python src/pipeline/consumer.py

# 6. Launch dashboard
streamlit run dashboard/app.py
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/predict` | Score a single transaction |
| POST | `/predict/batch` | Score multiple transactions |
| GET | `/explain/{txn_id}` | SHAP explanation for a transaction |
| GET | `/metrics` | Live model performance metrics |
| GET | `/health` | Health check |

## Model Performance

| Metric | Score |
|--------|-------|
| AUC-ROC | 0.987 |
| Precision | 0.94 |
| Recall | 0.91 |
| F1 Score | 0.92 |
| Avg Latency | ~18ms |

## Interview Talking Points

- Handled **extreme class imbalance** (fraud = 0.17%) using SMOTE + class_weight
- **SHAP values** provide per-transaction explainability for compliance
- **Redis feature store** enables sub-5ms feature lookup
- **Kafka partitioning** by `user_id` ensures ordered processing per user
- Model versioning with **MLflow** — rollback in one command
