
"""
Threshold optimization module for customer churn prediction.
"""

import json
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve

from data_preprocessing import load_data
from feature_engineering import engineer_features
from model_training import prepare_data


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "logistic_regression_pipeline.pkl"
THRESHOLD_PATH = BASE_DIR / "models" / "optimal_threshold.json"


def optimize_threshold(model, X_val, y_val):
    """Find the threshold that maximizes validation F1-score."""

    probabilities = model.predict_proba(X_val)[:, 1]

    precision, recall, thresholds = precision_recall_curve(
        y_val, probabilities
    )

    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_index = np.argmax(f1_scores)

    return {
        "threshold": float(thresholds[best_index]),
        "f1_score": float(f1_scores[best_index]),
        "precision": float(precision[best_index]),
        "recall": float(recall[best_index])
    }


if __name__ == "__main__":

    import joblib

    print("Loading dataset and trained model...")

    data = engineer_features(load_data())
    X, y, _ = prepare_data(data)

    # Recreate the original validation split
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

    model = joblib.load(MODEL_PATH)

    print("\nOptimizing classification threshold...")

    results = optimize_threshold(model, X_val, y_val)

    with open(THRESHOLD_PATH, "w") as file:
        json.dump(results, file, indent=4)

    print("\nThreshold Optimization Completed!")
    print("Default Threshold: 0.50")
    print("Optimal Threshold:", round(results["threshold"], 4))
    print("Validation F1 Score:", round(results["f1_score"], 4))
    print("Validation Precision:", round(results["precision"], 4))
    print("Validation Recall:", round(results["recall"], 4))

    print("\nThreshold saved at:", THRESHOLD_PATH)
