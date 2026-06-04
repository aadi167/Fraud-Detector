#!/bin/bash
set -e

echo "=========================================="
echo " Fraud Detection Engine — Setup Script"
echo "=========================================="

echo ""
echo "[1/5] Copying environment config..."
if [ ! -f .env ]; then
  cp .env.example .env
  echo "  Created .env from .env.example"
else
  echo "  .env already exists, skipping"
fi

echo ""
echo "[2/5] Installing Python dependencies..."
pip install -r requirements.txt -q
echo "  Done"

echo ""
echo "[3/5] Starting infrastructure (Kafka, Redis, PostgreSQL, MLflow)..."
docker-compose up -d zookeeper kafka redis postgres mlflow
echo "  Waiting 15s for services to be ready..."
sleep 15

echo ""
echo "[4/5] Generating training data..."
mkdir -p data models logs
python data/generate_data.py
echo "  Generated data/transactions.csv"

echo ""
echo "[5/5] Training the fraud detection model..."
python src/model/train.py
echo "  Model saved to models/"

echo ""
echo "=========================================="
echo " Setup complete! Next steps:"
echo ""
echo "  Start API server:"
echo "    uvicorn src.api.main:app --reload --port 8000"
echo ""
echo "  Start Kafka consumer (new terminal):"
echo "    python src/pipeline/consumer.py"
echo ""
echo "  Start transaction stream (new terminal):"
echo "    python src/pipeline/producer.py"
echo ""
echo "  Open dashboard:"
echo "    streamlit run dashboard/app.py"
echo ""
echo "  API docs: http://localhost:8000/docs"
echo "  MLflow:   http://localhost:5000"
echo "  Dashboard: http://localhost:8501"
echo "=========================================="
