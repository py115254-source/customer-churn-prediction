
"""
Feature engineering module for Customer Churn Prediction.
"""

import pandas as pd


def engineer_features(df):
    """
    Clean the dataset and create useful customer features.
    """

    df = df.copy()

    # Convert TotalCharges into numeric format
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    # Handle missing TotalCharges
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Create tenure groups
    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 60, float("inf")],
        labels=[
            "0-12 Months",
            "13-24 Months",
            "25-48 Months",
            "49-60 Months",
            "60+ Months"
        ]
    )

    # Count additional services used by customers
    service_columns = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    df["TotalServices"] = (
        df[service_columns] == "Yes"
    ).sum(axis=1)

    # Identify customers using paperless billing
    df["IsPaperlessBilling"] = (
        df["PaperlessBilling"] == "Yes"
    ).astype(int)

    # Calculate average monthly spending
    df["AverageMonthlySpend"] = (
        df["TotalCharges"] / df["tenure"].replace(0, 1)
    )

    return df


if __name__ == "__main__":

    from data_preprocessing import load_data

    data = load_data()
    engineered_data = engineer_features(data)

    print("Feature Engineering Completed!")
    print("New Dataset Shape:", engineered_data.shape)
    print("\nNew Features:")
    print([
        "TenureGroup",
        "TotalServices",
        "IsPaperlessBilling",
        "AverageMonthlySpend"
    ])

    print("\nFirst 5 Rows:")
    print(engineered_data.head())
