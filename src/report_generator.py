
"""
Professional PDF report generator for Customer Churn Prediction.
"""

import json
import pandas as pd

from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak
)


BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_DIR = BASE_DIR / "outputs" / "reports"
GRAPH_DIR = BASE_DIR / "outputs" / "graphs"

METRICS_PATH = REPORT_DIR / "evaluation_metrics.csv"
THRESHOLD_PATH = BASE_DIR / "models" / "optimal_threshold.json"

PDF_PATH = REPORT_DIR / "customer_churn_performance_report.pdf"


def generate_report():
    """Generate a professional customer churn PDF report."""

    if not METRICS_PATH.exists():
        raise FileNotFoundError("Evaluation metrics not found.")

    if not THRESHOLD_PATH.exists():
        raise FileNotFoundError("Threshold results not found.")

    metrics = pd.read_csv(METRICS_PATH).iloc[0].to_dict()

    with open(THRESHOLD_PATH, "r") as file:
        threshold = json.load(file)

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        fontSize=22,
        textColor=colors.HexColor("#17365D"),
        spaceAfter=18
    )

    heading_style = ParagraphStyle(
        "CustomHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#17365D"),
        spaceBefore=12,
        spaceAfter=8
    )

    story = []

    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        rightMargin=45,
        leftMargin=45,
        topMargin=45,
        bottomMargin=45
    )

    # Title
    story.append(Paragraph(
        "CUSTOMER CHURN PREDICTION",
        title_style
    ))

    story.append(Paragraph(
        "Machine Learning Model Performance Report",
        styles["Heading2"]
    ))

    story.append(Spacer(1, 15))

    story.append(Paragraph(
        "1. Project Overview",
        heading_style
    ))

    story.append(Paragraph(
        "This project predicts whether a telecom customer "
        "is likely to discontinue their subscription. "
        "A Logistic Regression classification model is "
        "used to identify potential customer churn.",
        styles["BodyText"]
    ))

    story.append(Spacer(1, 12))

    story.append(Paragraph(
        "2. Dataset Information",
        heading_style
    ))

    dataset_data = [
        ["Parameter", "Value"],
        ["Dataset", "IBM Telco Customer Churn"],
        ["Total Records", "7043"],
        ["Original Features", "21"],
        ["Engineered Features", "4"],
        ["Training Samples", "4930"],
        ["Validation Samples", "1056"],
        ["Testing Samples", "1057"]
    ]

    table = Table(dataset_data, colWidths=[200, 260])

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))

    story.append(table)

    story.append(Spacer(1, 15))

    story.append(Paragraph(
        "3. Feature Engineering",
        heading_style
    ))

    features = [
        "TenureGroup",
        "TotalServices",
        "IsPaperlessBilling",
        "AverageMonthlySpend"
    ]

    for feature in features:
        story.append(Paragraph(
            "- " + feature,
            styles["BodyText"]
        ))

    story.append(Spacer(1, 12))

    story.append(Paragraph(
        "4. Model and Threshold Optimization",
        heading_style
    ))

    story.append(Paragraph(
        "The project uses Logistic Regression with "
        "StandardScaler and OneHotEncoder preprocessing. "
        "The classification threshold was optimized "
        "using validation data to maximize the F1 score.",
        styles["BodyText"]
    ))

    threshold_data = [
        ["Parameter", "Value"],
        ["Default Threshold", "0.5000"],
        ["Optimal Threshold", f"{threshold['threshold']:.4f}"],
        ["Validation F1 Score", f"{threshold['f1_score']:.4f}"],
        ["Validation Precision", f"{threshold['precision']:.4f}"],
        ["Validation Recall", f"{threshold['recall']:.4f}"]
    ]

    threshold_table = Table(
        threshold_data,
        colWidths=[200, 260]
    )

    threshold_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8)
    ]))

    story.append(threshold_table)

    story.append(PageBreak())

    story.append(Paragraph(
        "5. Final Model Performance",
        heading_style
    ))

    metric_data = [["Evaluation Metric", "Test Result"]]

    for name, value in metrics.items():
        metric_data.append([name, f"{value:.4f}"])

    metric_table = Table(
        metric_data,
        colWidths=[200, 260]
    )

    metric_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8)
    ]))

    story.append(metric_table)

    story.append(Spacer(1, 18))

    # Confusion matrix
    confusion_path = GRAPH_DIR / "confusion_matrix.png"

    if confusion_path.exists():
        story.append(Paragraph(
            "6. Confusion Matrix",
            heading_style
        ))

        story.append(Image(
            str(confusion_path),
            width=5.5 * inch,
            height=3.8 * inch
        ))

    # ROC curve
    roc_path = GRAPH_DIR / "roc_curve.png"

    if roc_path.exists():
        story.append(Paragraph(
            "7. ROC Curve",
            heading_style
        ))

        story.append(Image(
            str(roc_path),
            width=5.5 * inch,
            height=3.8 * inch
        ))

    story.append(Spacer(1, 15))

    story.append(Paragraph(
        "8. Conclusion",
        heading_style
    ))

    story.append(Paragraph(
        f"The Logistic Regression model achieved an "
        f"accuracy of {metrics['Accuracy']:.2%}, "
        f"F1 score of {metrics['F1 Score']:.2%}, "
        f"recall of {metrics['Recall']:.2%}, and "
        f"ROC AUC of {metrics['ROC AUC']:.2%} "
        "on the unseen test dataset. Threshold "
        "optimization helped improve churn detection "
        "sensitivity. The model can support telecom "
        "businesses in identifying customers who may "
        "need retention attention.",
        styles["BodyText"]
    ))

    doc.build(story)

    print("\nPDF REPORT GENERATED SUCCESSFULLY!")
    print("Report Location:", PDF_PATH)


if __name__ == "__main__":
    generate_report()
