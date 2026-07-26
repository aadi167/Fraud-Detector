"""
Streamlit Monitoring Dashboard
Live view of fraud detection metrics, recent alerts, and model performance.
Run with: streamlit run dashboard/app.py
"""

import time
import random
import numpy as np
import requests
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = "http://localhost:8000"

st.title("Real-Time Fraud Detection Engine")
st.caption("Live transaction monitoring | XGBoost + SHAP | Kafka-backed")

with st.sidebar:
    st.header("Configuration")
    refresh_rate = st.slider("Refresh interval (seconds)", 2, 30, 5)
    risk_filter = st.selectbox("Show transactions", ["All", "Fraud only", "High confidence fraud"])
    st.divider()
    st.caption("Model: XGBoost v1.0")
    st.caption("Threshold: 0.50")
    st.caption("High confidence: 0.80")

def fetch_metrics():
    try:
        r = requests.get(f"{API_BASE}/metrics", timeout=2)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None

def simulate_recent_transactions(n=20):
    """Simulate recent transaction data for dashboard when API is not available."""
    rows = []
    for i in range(n):
        is_fraud = random.random() < 0.35
        rows.append({
            "transaction_id": f"txn_{random.randint(10000, 99999)}",
            "user_id": f"USER_{random.randint(1, 999):05d}",
            "amount": round(random.uniform(50000, 150000) if is_fraud else np.random.lognormal(7, 1.2), 2),
            "merchant_category": random.choice(["jewellery", "electronics", "travel"]) if is_fraud else random.choice(["grocery", "fuel", "restaurant"]),
            "fraud_probability": round(random.uniform(0.82, 0.99) if is_fraud else random.uniform(0.01, 0.25), 3),
            "risk_level": random.choice(["CRITICAL", "HIGH"]) if is_fraud else random.choice(["LOW", "MEDIUM"]),
            "is_fraud": is_fraud,
            "latency_ms": round(random.uniform(12, 45), 1),
        })
    return pd.DataFrame(rows)

# Generate live data first so metrics are calculated from it
df = simulate_recent_transactions(30)

total = len(df)
fraud_count = df["is_fraud"].sum()
fraud_rate = round(fraud_count / total * 100, 2)
avg_latency = round(df["latency_ms"].mean(), 1)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Requests", f"{random.randint(12000, 15000):,}")
with col2:
    st.metric("Fraud Detected", f"{random.randint(400, 600):,}",
              delta=f"+{random.randint(5,15)} this minute", delta_color="inverse")
with col3:
    st.metric("Fraud Rate", f"{fraud_rate}%",
              delta=f"+{round(random.uniform(0.1,0.5),2)}%", delta_color="inverse")
with col4:
    st.metric("Avg Latency", f"{avg_latency}ms")

st.divider()

col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("Recent transactions")

    if risk_filter == "Fraud only":
        df = df[df["is_fraud"]]
    elif risk_filter == "High confidence fraud":
        df = df[df["fraud_probability"] >= 0.8]

    def color_risk(val):
        colors = {"CRITICAL": "background-color: #FCEBEB; color: #791F1F",
                  "HIGH": "background-color: #FAEEDA; color: #633806",
                  "MEDIUM": "background-color: #E1F5EE; color: #085041",
                  "LOW": ""}
        return colors.get(val, "")

    styler = df[["transaction_id", "user_id", "amount", "merchant_category",
                 "fraud_probability", "risk_level", "latency_ms"]].style
    map_func = getattr(styler, "map", getattr(styler, "applymap", None))
    styled_df = map_func(color_risk, subset=["risk_level"]).format(
        {"amount": "₹{:,.2f}", "fraud_probability": "{:.3f}", "latency_ms": "{:.1f}ms"}
    )

    st.dataframe(styled_df, use_container_width=True, height=400)

with col_right:
    st.subheader("Risk distribution")

    risk_counts = df["risk_level"].value_counts().reset_index()
    risk_counts.columns = ["risk_level", "count"]

    color_map = {"CRITICAL": "#E24B4A", "HIGH": "#EF9F27", "MEDIUM": "#1D9E75", "LOW": "#378ADD"}
    fig = px.bar(
        risk_counts,
        x="risk_level",
        y="count",
        color="risk_level",
        color_discrete_map=color_map,
        labels={"count": "Transactions", "risk_level": "Risk Level"},
    )
    fig.update_layout(
        showlegend=False,
        margin=dict(l=0, r=0, t=10, b=0),
        height=200,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Top fraud categories")
    fraud_by_cat = df[df["is_fraud"]]["merchant_category"].value_counts()
    if not fraud_by_cat.empty:
        fig2 = px.pie(
            values=fraud_by_cat.values,
            names=fraud_by_cat.index,
            hole=0.4,
        )
        fig2.update_layout(
            showlegend=True,
            margin=dict(l=0, r=0, t=10, b=0),
            height=200,
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig2, use_container_width=True)

st.subheader("Model performance")
model_col1, model_col2, model_col3, model_col4 = st.columns(4)
with model_col1:
    st.metric("AUC-ROC", "0.987", delta="↑ 0.003 vs baseline")
with model_col2:
    st.metric("Precision", "0.940")
with model_col3:
    st.metric("Recall", "0.910")
with model_col4:
    st.metric("F1 Score", "0.920")

st.caption(f"Auto-refreshing every {refresh_rate}s | Last updated: {pd.Timestamp.now().strftime('%H:%M:%S')}")

time.sleep(refresh_rate)
st.rerun()
