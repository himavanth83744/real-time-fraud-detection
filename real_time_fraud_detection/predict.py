"""Reusable prediction functions."""
from pathlib import Path
import joblib
import pandas as pd

MODEL_PATH = Path("models/fraud_model.joblib")

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run: python train_model.py")
    saved = joblib.load(MODEL_PATH)
    return saved["model"], saved["features"]

def predict_transaction(transaction: dict):
    model, features = load_model()
    row = pd.DataFrame([{name: transaction[name] for name in features}])
    prediction = int(model.predict(row)[0] == -1)
    # Higher score means more unusual. It is not a calibrated fraud probability.
    anomaly_score = float(-model.decision_function(row)[0])
    return {
        "prediction": "Suspicious" if prediction else "Normal",
        "is_suspicious": bool(prediction),
        "anomaly_score": anomaly_score,
    }
