"""
Generates realistic synthetic transaction data with fraud patterns.
Fraud rate is deliberately set at ~0.17% to mirror real-world class imbalance.
"""

import numpy as np
import pandas as pd
from faker import Faker
from datetime import datetime, timedelta
import random
import os

fake = Faker("en_IN")
np.random.seed(42)
random.seed(42)


MERCHANT_CATEGORIES = [
    "grocery", "electronics", "fuel", "restaurant", "travel",
    "healthcare", "utilities", "entertainment", "fashion", "jewellery"
]

HIGH_RISK_CATEGORIES = ["jewellery", "electronics", "travel"]


def generate_user_profiles(n_users: int = 1000) -> dict:
    """Generate baseline spending profiles per user."""
    profiles = {}
    for i in range(n_users):
        uid = f"USER_{i:05d}"
        profiles[uid] = {
            "avg_txn_amount": np.random.lognormal(mean=7, sigma=1.2),
            "home_city": fake.city(),
            "usual_merchant_cats": random.sample(MERCHANT_CATEGORIES, k=3),
            "usual_txn_hour_mean": random.randint(9, 21),
            "usual_txn_hour_std": 3,
            "monthly_txn_count": random.randint(10, 60),
        }
    return profiles


def generate_transaction(user_id: str, profile: dict, is_fraud: bool = False) -> dict:
    """Generate a single transaction, optionally fraudulent."""
    now = datetime.now() - timedelta(minutes=random.randint(0, 43200))
    hour = now.hour

    if is_fraud:
        amount = np.random.uniform(
            profile["avg_txn_amount"] * 5,
            profile["avg_txn_amount"] * 50
        )
        merchant_cat = random.choice(HIGH_RISK_CATEGORIES)
        city = fake.city()
        hour = random.randint(0, 5)
        is_international = random.choice([True, False])
        device_mismatch = True
        velocity_1hr = random.randint(5, 20)
        velocity_24hr = random.randint(20, 60)
    else:
        amount = np.random.lognormal(
            mean=np.log(profile["avg_txn_amount"]),
            sigma=0.5
        )
        merchant_cat = random.choice(profile["usual_merchant_cats"])
        city = profile["home_city"] if random.random() > 0.1 else fake.city()
        is_international = random.random() < 0.02
        device_mismatch = random.random() < 0.03
        velocity_1hr = random.randint(0, 3)
        velocity_24hr = random.randint(1, 10)

    txn_hour_deviation = abs(hour - profile["usual_txn_hour_mean"])
    amount_deviation = amount / (profile["avg_txn_amount"] + 1e-9)

    return {
        "transaction_id": fake.uuid4(),
        "user_id": user_id,
        "timestamp": now.isoformat(),
        "amount": round(amount, 2),
        "merchant_category": merchant_cat,
        "merchant_id": fake.uuid4()[:8],
        "city": city,
        "is_international": int(is_international),
        "device_mismatch": int(device_mismatch),
        "payment_method": random.choice(["upi", "credit_card", "debit_card", "netbanking"]),

        # Engineered features
        "txn_hour": hour,
        "txn_day_of_week": now.weekday(),
        "txn_hour_deviation": txn_hour_deviation,
        "amount_deviation_from_avg": round(amount_deviation, 4),
        "velocity_1hr": velocity_1hr,
        "velocity_24hr": velocity_24hr,
        "is_high_risk_category": int(merchant_cat in HIGH_RISK_CATEGORIES),
        "is_odd_hour": int(0 <= hour <= 5),

        "is_fraud": int(is_fraud),
    }


def generate_dataset(n_samples: int = 100_000, fraud_rate: float = 0.0017) -> pd.DataFrame:
    """
    Generate full dataset.
    Default fraud_rate=0.17% mirrors real UPI fraud statistics (NPCI 2023 report).
    """
    print(f"Generating {n_samples:,} transactions (fraud rate: {fraud_rate*100:.2f}%)...")

    profiles = generate_user_profiles(n_users=2000)
    user_ids = list(profiles.keys())

    transactions = []
    n_fraud = int(n_samples * fraud_rate)
    n_legit = n_samples - n_fraud

    for _ in range(n_legit):
        uid = random.choice(user_ids)
        transactions.append(generate_transaction(uid, profiles[uid], is_fraud=False))

    for _ in range(n_fraud):
        uid = random.choice(user_ids)
        transactions.append(generate_transaction(uid, profiles[uid], is_fraud=True))

    df = pd.DataFrame(transactions)
    df = df.sample(frac=1).reset_index(drop=True)

    print(f"Dataset shape: {df.shape}")
    print(f"Fraud cases: {df['is_fraud'].sum():,} ({df['is_fraud'].mean()*100:.3f}%)")
    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_dataset(n_samples=100_000)
    df.to_csv("data/transactions.csv", index=False)
    print("Saved to data/transactions.csv")
