
"""
Model evaluation module for Customer Churn Prediction.
"""

import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

from data_preprocessing import load_data
from feature_engineering import engineer_features
from model_training import prepare_data


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "logistic_regression_pipeline.pkl"
THRESHOLD_PATH = BASE_DIR / "models" / "optimal_threshold.json"
OUTPUT_DIR = BASE_DIR / "outputs"
GRAPH_DIR = OUTPUT_DIR / "graphs"
REPORT_DIR = OUTPUT_DIR / "reports"

GRAPH_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_model(model, X_test, y_test, threshold):
    """Evaluate model using the selected threshold."""

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    results = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "F1 Score": f1_score(y_test, predictions),
        "ROC AUC": roc_auc_score(y_test, probabilities)
    }

    return results, predictions, probabilities


def create_confusion_matrix(y_test, predictions):
    """Generate confusion matrix graph."""

    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"]
    )

    plt.title("Customer Churn - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    plt.savefig(GRAPH_DIR / "confusion_matrix.png")
    plt.close()


def create_roc_curve(y_test, probabilities):
    """Generate ROC curve graph."""

    fpr, tpr, _ = roc_curve(y_test, probabilities)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label="Logistic Regression")
    plt.plot([0, 1], [0, 1], linestyle="--")

    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()

    plt.savefig(GRAPH_DIR / "roc_curve.png")
    plt.close()


if __name__ == "__main__":

    print("Loading test dataset...")

    data = engineer_features(load_data())
    X, y, _ = prepare_data(data)

    _, X_temp, _, y_temp = train_test_split(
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

    with open(THRESHOLD_PATH, "r") as file:
        threshold_data = json.load(file)

    threshold = threshold_data["threshold"]

    print("\nEvaluating model on unseen test data...")

    results, predictions, probabilities = evaluate_model(
        model, X_test, y_test, threshold
    )

    print("\nFINAL TEST PERFORMANCE")
    print("=" * 40)

    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["No Churn", "Churn"]
    ))

    create_confusion_matrix(y_test, predictions)
    create_roc_curve(y_test, probabilities)

    pd.DataFrame([results]).to_csv(
        REPORT_DIR / "evaluation_metrics.csv",
        index=False
    )

    print("\nGraphs and evaluation metrics saved successfully!")
    print("Graph folder:", GRAPH_DIR)
    print("Report folder:", REPORT_DIR)
