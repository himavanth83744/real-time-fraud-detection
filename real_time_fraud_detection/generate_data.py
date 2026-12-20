"""Create a clearly labelled synthetic transaction dataset for learning/demo use."""
from pathlib import Path
import numpy as np
import pandas as pd

RANDOM_STATE = 42
N = 12000

def make_dataset(n=N, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    is_fraud = rng.random(n) < 0.035
    amount = np.where(
        is_fraud,
        rng.lognormal(mean=6.0, sigma=0.9, size=n),
        rng.lognormal(mean=3.7, sigma=0.8, size=n),
    )
    hour = rng.integers(0, 24, size=n)
    # Fraud examples are more likely to occur at unusual hours.
    unusual_hour = np.where(is_fraud, rng.random(n) < 0.62, rng.random(n) < 0.18)
    hour = np.where(unusual_hour, rng.choice([0, 1, 2, 3, 4], size=n), hour)
    distance_km = np.where(is_fraud, rng.gamma(4.0, 45.0, n), rng.gamma(1.5, 8.0, n))
    transactions_last_hour = np.where(
        is_fraud, rng.poisson(7, n) + 1, rng.poisson(1.2, n)
    )
    merchant_risk = np.where(is_fraud, rng.beta(5, 2, n), rng.beta(2, 5, n))
    device_mismatch = np.where(is_fraud, rng.binomial(1, 0.68, n), rng.binomial(1, 0.08, n))
    df = pd.DataFrame({
        "amount": np.round(amount, 2),
        "hour": hour,
        "distance_km": np.round(distance_km, 2),
        "transactions_last_hour": transactions_last_hour,
        "merchant_risk": np.round(merchant_risk, 3),
        "device_mismatch": device_mismatch,
        "is_fraud": is_fraud.astype(int),
    })
    return df

if __name__ == "__main__":
    out = Path("data")
    out.mkdir(exist_ok=True)
    df = make_dataset()
    df.to_csv(out / "transactions.csv", index=False)
    print(f"Created {len(df):,} synthetic transactions at data/transactions.csv")
    print("Fraud labels:", int(df["is_fraud"].sum()))
    print("Educational demo data only; not real banking data.")
