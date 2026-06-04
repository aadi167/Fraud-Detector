"""
Model Training Pipeline
- XGBoost classifier with SMOTE oversampling for class imbalance
- SHAP explainability
- MLflow experiment tracking
- Saves model + preprocessor artifacts
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.xgboost
import shap
import matplotlib
matplotlib.use("Agg")  # FIX: Use non-interactive backend to avoid display errors
import matplotlib.pyplot as plt

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split  # FIX: Removed unused StratifiedKFold, cross_val_score
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score,
    f1_score, classification_report  # FIX: Removed unused confusion_matrix import
)
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
# FIX: Removed unused ImbPipeline import

from src.pipeline.feature_engineering import preprocess_dataframe, FEATURE_COLUMNS
from src.utils.config import settings
from src.utils.logger import logger


def load_data(path: str = "data/transactions.csv") -> pd.DataFrame:
    logger.info(f"Loading data from {path}")
    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df):,} rows | Fraud rate: {df['is_fraud'].mean()*100:.3f}%")
    return df


def prepare_features(df: pd.DataFrame):
    df = preprocess_dataframe(df)
    X = df[FEATURE_COLUMNS]
    y = df["is_fraud"]
    logger.info(f"Feature shape: {X.shape} | Fraud samples: {y.sum():,}")
    return X, y


def train_model(X_train, y_train):
    """
    XGBoost with class_weight + SMOTE.

    Why XGBoost over Neural Net?
    - Tabular data: tree-based models consistently outperform NNs
    - Faster inference (~5ms vs ~25ms for small NNs)
    - Native feature importance + SHAP support
    - Handles missing values natively
    """
    fraud_ratio = (y_train == 0).sum() / (y_train == 1).sum()
    logger.info(f"Scale pos weight (class imbalance ratio): {fraud_ratio:.1f}")

    model = XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=fraud_ratio,
        eval_metric="aucpr",
        # FIX: Removed deprecated use_label_encoder=False (removed in XGBoost 2.0)
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )

    smote = SMOTE(sampling_strategy=0.1, random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    logger.info(f"After SMOTE — Fraud: {y_resampled.sum():,} | Legit: {(y_resampled==0).sum():,}")

    model.fit(
        X_resampled, y_resampled,
        eval_set=[(X_train, y_train)],
        verbose=100,
    )
    return model


def evaluate_model(model, X_test, y_test, threshold: float = 0.5) -> dict:
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    metrics = {
        "auc_roc": round(roc_auc_score(y_test, y_proba), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),  # FIX: Added zero_division to avoid UndefinedMetricWarning
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),        # FIX: Added zero_division
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),                # FIX: Added zero_division
        "threshold": threshold,
    }

    logger.info("=" * 50)
    logger.info("MODEL EVALUATION RESULTS")
    for k, v in metrics.items():
        logger.info(f"  {k}: {v}")
    logger.info("\n" + classification_report(y_test, y_pred, target_names=["Legit", "Fraud"], zero_division=0))
    logger.info("=" * 50)

    return metrics


def compute_shap_values(model, X_sample: pd.DataFrame):
    """
    Compute SHAP values for explainability.
    SHAP answers: "WHY did this transaction get flagged?"
    Required for regulatory compliance (RBI guidelines on explainable AI).
    """
    logger.info("Computing SHAP values...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    os.makedirs("models", exist_ok=True)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, feature_names=FEATURE_COLUMNS, show=False)
    plt.tight_layout()
    plt.savefig("models/shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("SHAP summary plot saved to models/shap_summary.png")

    return explainer


def save_artifacts(model, scaler, explainer, metrics: dict):
    os.makedirs("models", exist_ok=True)

    joblib.dump(model, "models/fraud_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(explainer, "models/shap_explainer.pkl")

    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    with open("models/feature_columns.json", "w") as f:
        json.dump(FEATURE_COLUMNS, f)

    logger.info("All artifacts saved to models/")


def run_training():
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(run_name="xgboost-fraud-v1"):
        df = load_data()
        X, y = prepare_features(df)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        scaler = StandardScaler()
        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(X_train), columns=FEATURE_COLUMNS
        )
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test), columns=FEATURE_COLUMNS
        )

        model = train_model(X_train_scaled, y_train)
        metrics = evaluate_model(model, X_test_scaled, y_test)

        # FIX: Guard against test set being smaller than 500 rows
        sample_size = min(500, len(X_test_scaled))
        explainer = compute_shap_values(model, X_test_scaled.sample(sample_size, random_state=42))

        # FIX: mlflow.log_metrics does not accept non-numeric values;
        # 'threshold' is a float so it's fine, but filter out any accidental strings
        numeric_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
        mlflow.log_params({
            "n_estimators": 500,
            "max_depth": 6,
            "learning_rate": 0.05,
            "smote_sampling_strategy": 0.1,
        })
        mlflow.log_metrics(numeric_metrics)
        mlflow.xgboost.log_model(model, "model")

        save_artifacts(model, scaler, explainer, metrics)

    logger.info("Training complete.")


if __name__ == "__main__":
    run_training()
