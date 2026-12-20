from pathlib import Path
import random
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from generate_data import make_dataset
from train_model import main as train_model
from predict import load_model, predict_transaction

st.set_page_config(page_title="Real-Time Fraud Detection", page_icon="🛡️", layout="wide")

DATA_PATH = Path("data/transactions.csv")
MODEL_PATH = Path("models/fraud_model.joblib")
LOG_PATH = Path("data/live_transactions.csv")

st.title("🛡️ Real-Time Online Fraud Detection System")
st.caption("Educational prototype using Isolation Forest anomaly detection")

@st.cache_resource
def get_model():
    if not MODEL_PATH.exists():
        train_model()
    return load_model()

try:
    model, FEATURES = get_model()
except Exception as exc:
    st.error(f"Could not load model: {exc}")
    st.stop()

if "live_log" not in st.session_state:
    if LOG_PATH.exists():
        st.session_state.live_log = pd.read_csv(LOG_PATH)
    else:
        st.session_state.live_log = pd.DataFrame()

st.sidebar.header("Navigation")
page = st.sidebar.radio("Open page", ["Dashboard", "Check a transaction", "About"])

if page == "Dashboard":
    st.subheader("Monitoring overview")
    if DATA_PATH.exists():
        base = pd.read_csv(DATA_PATH)
    else:
        base = make_dataset()
        DATA_PATH.parent.mkdir(exist_ok=True)
        base.to_csv(DATA_PATH, index=False)

    log = st.session_state.live_log
    total = len(base) + len(log)
    suspicious = int(base["is_fraud"].sum()) if "is_fraud" in base else 0
    if not log.empty and "prediction" in log:
        suspicious += int((log["prediction"] == "Suspicious").sum())

    c1, c2, c3 = st.columns(3)
    c1.metric("Demo transactions", f"{len(base):,}")
    c2.metric("Suspicious in demo labels", f"{int(base['is_fraud'].sum()):,}")
    c3.metric("Transactions checked in this session", f"{len(log):,}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Synthetic dataset: normal vs fraud labels**")
        counts = base["is_fraud"].map({0: "Normal", 1: "Fraud"}).value_counts().rename_axis("Type").reset_index(name="Count")
        fig = px.pie(counts, names="Type", values="Count", hole=0.55)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("**Transaction amount distribution**")
        fig = px.histogram(base, x="amount", color=base["is_fraud"].map({0:"Normal",1:"Fraud"}),
                           nbins=40, labels={"color":"Dataset label"})
        st.plotly_chart(fig, use_container_width=True)

    st.info("The dashboard starts with synthetic example data. It is not connected to a bank or payment gateway.")

elif page == "Check a transaction":
    st.subheader("Analyse a transaction")
    st.write("Enter transaction details and select **Analyse transaction**.")
    with st.form("transaction_form"):
        a, b = st.columns(2)
        with a:
            amount = st.number_input("Transaction amount (₹)", min_value=1.0, max_value=1000000.0, value=2500.0, step=100.0)
            hour = st.slider("Hour of transaction (0–23)", 0, 23, 14)
            distance = st.number_input("Distance from usual location (km)", min_value=0.0, max_value=20000.0, value=5.0, step=1.0)
        with b:
            velocity = st.number_input("Transactions in last hour", min_value=0, max_value=100, value=1)
            merchant_risk = st.slider("Merchant risk score (0 = low, 1 = high)", 0.0, 1.0, 0.2, 0.05)
            device_mismatch = st.selectbox("Unrecognized device?", ["No", "Yes"])
        submitted = st.form_submit_button("🔍 Analyse transaction", type="primary")

    if submitted:
        transaction = {
            "amount": amount,
            "hour": hour,
            "distance_km": distance,
            "transactions_last_hour": velocity,
            "merchant_risk": merchant_risk,
            "device_mismatch": 1 if device_mismatch == "Yes" else 0,
        }
        result = predict_transaction(transaction)
        record = {**transaction, **result}
        st.session_state.live_log = pd.concat(
            [st.session_state.live_log, pd.DataFrame([record])], ignore_index=True
        )
        LOG_PATH.parent.mkdir(exist_ok=True)
        st.session_state.live_log.to_csv(LOG_PATH, index=False)

        if result["is_suspicious"]:
            st.error("⚠️ ALERT: This transaction looks unusual and should be reviewed.")
        else:
            st.success("✅ This transaction looks normal according to the model.")
        st.metric("Anomaly score", f"{result['anomaly_score']:.4f}")
        st.caption("Anomaly score is not a probability. A higher score indicates a more unusual pattern.")

    if not st.session_state.live_log.empty:
        st.markdown("### Recent analysed transactions")
        st.dataframe(st.session_state.live_log.tail(20), use_container_width=True, hide_index=True)

elif page == "About":
    st.subheader("How this prototype works")
    st.markdown("""
    1. Transaction fields are collected from the form.
    2. A saved preprocessing + Isolation Forest pipeline analyses the feature pattern.
    3. The model labels the transaction as **Normal** or **Suspicious**.
    4. The result is saved locally in `data/live_transactions.csv`.

    **Important limitations**
    - This is a college demonstration prototype, not a production fraud prevention service.
    - The included dataset is synthetic and generated for this project.
    - The model's anomaly score is not a probability of fraud.
    - Real deployment requires a verified real-world dataset, careful validation, privacy controls,
      secure payment-system integration, and human review before blocking transactions.
    """)
