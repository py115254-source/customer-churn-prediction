
import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request

from src.feature_engineering import engineer_features


# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "logistic_regression_pipeline.pkl"
THRESHOLD_PATH = BASE_DIR / "models" / "optimal_threshold.json"

# Required customer input features
REQUIRED_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges"
]

# Load trained model and threshold
model = joblib.load(MODEL_PATH)

with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
    threshold = json.load(file)["threshold"]

app = Flask(__name__)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Customer Churn Prediction API",
        "endpoints": ["/health", "/predict"]
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "model_loaded": True
    })


@app.route("/predict", methods=["POST"])
def predict():

    customer = request.get_json(silent=True)

    if not isinstance(customer, dict):
        return jsonify({
            "error": "Please provide customer data as a JSON object."
        }), 400

    missing_features = [
        feature for feature in REQUIRED_FEATURES
        if feature not in customer
    ]

    if missing_features:
        return jsonify({
            "error": "Missing required features",
            "missing_features": missing_features
        }), 400

    try:
        # Prepare customer data
        customer_data = pd.DataFrame([
            {
                feature: customer[feature]
                for feature in REQUIRED_FEATURES
            }
        ])

        # Apply existing feature engineering
        customer_data = engineer_features(customer_data)

        # Predict churn probability
        probability = float(
            model.predict_proba(customer_data)[0][1]
        )

        # Apply optimized threshold
        prediction = int(probability >= threshold)

        return jsonify({
            "prediction": "Churn" if prediction == 1 else "No Churn",
            "churn_probability": round(probability, 4),
            "threshold": round(threshold, 4)
        })

    except (ValueError, TypeError, KeyError) as error:
        return jsonify({
            "error": "Invalid customer data",
            "details": str(error)
        }), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
