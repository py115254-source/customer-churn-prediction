
"""
Model training module for Customer Churn Prediction.
"""

import joblib
import pandas as pd

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)


def prepare_data(df):
    """Prepare features and target variable."""

    df = df.copy()

    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    numeric_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return X, y, preprocessor


def train_model(X_train, y_train, preprocessor):
    """Train the Logistic Regression pipeline."""

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=2000,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    return model


if __name__ == "__main__":

    from data_preprocessing import load_data
    from feature_engineering import engineer_features

    print("Loading dataset...")

    data = load_data()
    data = engineer_features(data)

    X, y, preprocessor = prepare_data(data)

    # 70% training, 15% validation, 15% testing
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    print("\nDataset Split Completed!")
    print("Training Samples:", len(X_train))
    print("Validation Samples:", len(X_val))
    print("Testing Samples:", len(X_test))

    print("\nTraining Logistic Regression...")

    model = train_model(X_train, y_train, preprocessor)

    model_path = MODEL_DIR / "logistic_regression_pipeline.pkl"
    joblib.dump(model, model_path)

    print("\nModel Training Completed!")
    print("Model saved at:", model_path)
