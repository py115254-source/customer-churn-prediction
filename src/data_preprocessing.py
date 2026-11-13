"""
Data preprocessing module for Customer Churn Prediction.
"""

import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_data():
    """Load the customer churn dataset."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    return df


if __name__ == "__main__":
    data = load_data()
    print("Dataset loaded successfully!")
    print("Dataset Shape:", data.shape)
    print(data.head())