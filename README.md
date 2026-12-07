# Customer Churn Prediction

## Project Overview

Customer Churn Prediction is a machine learning project that predicts whether a telecom customer is likely to discontinue their subscription.

The project uses Logistic Regression, feature engineering, and threshold optimization to identify potential customer churn.

## Objectives

- Analyze customer churn data.
- Perform data cleaning and preprocessing.
- Create meaningful customer features.
- Train a Logistic Regression classifier.
- Optimize the classification threshold.
- Evaluate model performance.
- Generate graphs and a PDF performance report.
- Serve predictions through a Flask API.

## Dataset

**IBM Telco Customer Churn Dataset**

| Item | Value |
|---|---:|
| Total records | 7,043 |
| Original columns | 21 |
| Engineered features | 4 |
| Target variable | Churn |

**Dataset source:** [IBM Telco Customer Churn Dataset on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

The dataset file used in the project is:

```text
data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- ReportLab
- Flask
- Docker

## Machine Learning Workflow

1. Dataset loading
2. Data cleaning
3. Feature engineering
4. Data preprocessing
5. Logistic Regression training
6. Threshold optimization
7. Model evaluation
8. PDF report generation

## Engineered Features

- `TenureGroup`
- `TotalServices`
- `IsPaperlessBilling`
- `AverageMonthlySpend`

## Model Performance

| Metric | Test Result |
|---|---:|
| Accuracy | 77.77% |
| Precision | 56.42% |
| Recall | 71.89% |
| F1 Score | 63.22% |
| ROC AUC | 84.27% |

## Threshold Optimization

| Item | Value |
|---|---:|
| Default threshold | 0.50 |
| Optimized threshold | 0.3255 |
| Validation F1 score | 0.6325 |

The API loads the trained model and optimized threshold from the `models/` directory. A probability greater than or equal to the threshold is classified as churn.

## Project Structure

```text
customer-churn-prediction/
|
|-- .dockerignore
|-- .gitignore
|-- Dockerfile
|-- README.md
|-- app.py
|-- requirements.txt
|
|-- data/
|   `-- WA_Fn-UseC_-Telco-Customer-Churn.csv
|
|-- models/
|   |-- logistic_regression_pipeline.pkl
|   `-- optimal_threshold.json
|
|-- outputs/
|   |-- graphs/
|   |   |-- confusion_matrix.png
|   |   `-- roc_curve.png
|   `-- reports/
|       |-- customer_churn_performance_report.pdf
|       `-- evaluation_metrics.csv
|
`-- src/
    |-- data_preprocessing.py
    |-- feature_engineering.py
    |-- model_training.py
    |-- threshold_optimization.py
    |-- evaluation.py
    `-- report_generator.py
```

## Installation

Clone the repository:

```bash
git clone https://github.com/py115254-source/customer-churn-prediction.git
```

Navigate to the project:

```bash
cd customer-churn-prediction
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Execution

Run the workflow commands from the project root:

```bash
python src/data_preprocessing.py
python src/feature_engineering.py
python src/model_training.py
python src/threshold_optimization.py
python src/evaluation.py
python src/report_generator.py
```

Start the Flask API locally:

```bash
python app.py
```

The API is available at `http://localhost:5000`.

## Flask API

### Endpoint Summary

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Returns API information and available endpoints |
| `GET` | `/health` | Confirms API and model status |
| `POST` | `/predict` | Returns a churn prediction and probability |

### `GET /`

```bash
curl http://localhost:5000/
```

Response:

```json
{
  "message": "Customer Churn Prediction API",
  "endpoints": [
    "/health",
    "/predict"
  ]
}
```

### `GET /health`

```bash
curl http://localhost:5000/health
```

Response:

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### `POST /predict`

The request body must be a JSON object containing all required customer fields:

- `gender`
- `SeniorCitizen`
- `Partner`
- `Dependents`
- `tenure`
- `PhoneService`
- `MultipleLines`
- `InternetService`
- `OnlineSecurity`
- `OnlineBackup`
- `DeviceProtection`
- `TechSupport`
- `StreamingTV`
- `StreamingMovies`
- `Contract`
- `PaperlessBilling`
- `PaymentMethod`
- `MonthlyCharges`
- `TotalCharges`

Example request:

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 70.35,
  "TotalCharges": 845.75
}
```

Example prediction response:

```json
{
  "prediction": "Churn",
  "churn_probability": 0.7821,
  "threshold": 0.3255
}
```

Send a prediction request with `curl`:

```bash
curl -X POST http://localhost:5000/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"gender\":\"Female\",\"SeniorCitizen\":0,\"Partner\":\"Yes\",\"Dependents\":\"No\",\"tenure\":12,\"PhoneService\":\"Yes\",\"MultipleLines\":\"No\",\"InternetService\":\"Fiber optic\",\"OnlineSecurity\":\"No\",\"OnlineBackup\":\"Yes\",\"DeviceProtection\":\"No\",\"TechSupport\":\"No\",\"StreamingTV\":\"Yes\",\"StreamingMovies\":\"No\",\"Contract\":\"Month-to-month\",\"PaperlessBilling\":\"Yes\",\"PaymentMethod\":\"Electronic check\",\"MonthlyCharges\":70.35,\"TotalCharges\":845.75}"
```

The API returns HTTP `400` when the request body is not a JSON object, required fields are missing, or customer values are invalid.

## Docker

Build the Docker image from the project root:

```bash
docker build -t customer-churn-api .
```

Run the container:

```bash
docker run -d --name customer-churn-api -p 5000:5000 customer-churn-api
```

Check container status:

```bash
docker ps --filter "name=customer-churn-api"
```

Check the application health endpoint:

```bash
curl http://localhost:5000/health
```

For container-level status details:

```bash
docker inspect --format="{{.State.Status}}" customer-churn-api
```

View container logs:

```bash
docker logs customer-churn-api
```

Stop the container:

```bash
docker stop customer-churn-api
```

Restart the container:

```bash
docker restart customer-churn-api
```

To remove a stopped container:

```bash
docker rm customer-churn-api
```

## Generated Outputs

- Trained Logistic Regression model
- Optimized classification threshold
- Confusion matrix
- ROC curve
- Evaluation metrics CSV
- PDF performance report

## Conclusion

This project demonstrates an end-to-end machine learning workflow for telecom customer churn prediction.

It combines feature engineering, classification, threshold optimization, performance reporting, and API deployment to support data-driven customer retention decisions.

## Author

Piyush Yadav
