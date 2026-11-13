
# Customer Churn Prediction

## Project Overview

Customer Churn Prediction is a Machine Learning project that predicts whether a telecom customer is likely to discontinue their subscription.

The project uses Logistic Regression, Feature Engineering, and Threshold Optimization to identify potential customer churn.

## Objectives

- Analyze customer churn data.
- Perform data cleaning and preprocessing.
- Create meaningful customer features.
- Train a Logistic Regression classifier.
- Optimize the classification threshold.
- Evaluate model performance.
- Generate graphs and a PDF performance report.

## Dataset

IBM Telco Customer Churn Dataset

- Total Records: 7,043
- Original Columns: 21
- Engineered Features: 4
- Target Variable: Churn

Dataset Source:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- ReportLab

## Machine Learning Workflow

1. Dataset Loading
2. Data Cleaning
3. Feature Engineering
4. Data Preprocessing
5. Logistic Regression Training
6. Threshold Optimization
7. Model Evaluation
8. PDF Report Generation

## Engineered Features

- TenureGroup
- TotalServices
- IsPaperlessBilling
- AverageMonthlySpend

## Model Performance

| Metric | Test Result |
|---|---:|
| Accuracy | 77.77% |
| Precision | 56.42% |
| Recall | 71.89% |
| F1 Score | 63.22% |
| ROC AUC | 84.27% |

## Threshold Optimization

- Default Threshold: 0.50
- Optimized Threshold: 0.3255
- Validation F1 Score: 0.6325

## Project Structure

```text
customer-churn-prediction/
│
├── data/
├── models/
├── outputs/
│   ├── graphs/
│   └── reports/
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── threshold_optimization.py
│   ├── evaluation.py
│   └── report_generator.py
│
├── README.md
└── requirements.txt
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

Create virtual environment:

```bash
python -m venv .venv
```

Activate environment on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Execution

Run the following commands from the project root:

```bash
python src/data_preprocessing.py
python src/feature_engineering.py
python src/model_training.py
python src/threshold_optimization.py
python src/evaluation.py
python src/report_generator.py
```

## Generated Outputs

- Trained Logistic Regression model
- Optimized classification threshold
- Confusion Matrix
- ROC Curve
- Evaluation Metrics CSV
- PDF Performance Report

## Conclusion

This project demonstrates an end-to-end Machine Learning workflow for telecom customer churn prediction.

It combines feature engineering, classification, threshold optimization, and performance reporting to support data-driven customer retention decisions.

## Author

Piyush Yadav
