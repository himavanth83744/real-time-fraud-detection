"""Train an Isolation Forest anomaly detector on the synthetic demo dataset."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from generate_data import make_dataset

FEATURES = [
    "amount", "hour", "distance_km", "transactions_last_hour",
    "merchant_risk", "device_mismatch"
]

def main():
    data_dir = Path("data")
    model_dir = Path("models")
    data_dir.mkdir(exist_ok=True)
    model_dir.mkdir(exist_ok=True)

    data_path = data_dir / "transactions.csv"
    if data_path.exists():
        df = pd.read_csv(data_path)
    else:
        df = make_dataset()
        df.to_csv(data_path, index=False)

    X = df[FEATURES].copy()
    y = df["is_fraud"].astype(int)

    # Isolation Forest is unsupervised: it learns the shape of normal transactions.
    # For this demo, fit on the normal-labelled subset to teach the intended workflow.
    normal_X = X.loc[y == 0]
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("detector", IsolationForest(
            n_estimators=250,
            contamination=0.035,
            random_state=42,
            n_jobs=-1
        ))
    ])
    model.fit(normal_X)

    # IsolationForest returns -1 for outliers and 1 for inliers.
    predictions = (model.predict(X) == -1).astype(int)
    report = classification_report(y, predictions, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y, predictions).tolist()

    joblib.dump({"model": model, "features": FEATURES}, model_dir / "fraud_model.joblib")
    with open(model_dir / "training_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"classification_report": report, "confusion_matrix": matrix}, f, indent=2)

    print("Model saved to models/fraud_model.joblib")
    print(classification_report(y, predictions, zero_division=0))
    print("Confusion matrix [[TN, FP], [FN, TP]]:", matrix)

if __name__ == "__main__":
    main()
