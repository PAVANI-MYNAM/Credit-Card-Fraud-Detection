
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    precision_recall_curve
)


BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "reports"


def evaluate_model(model, X_test, y_test, threshold):

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Generate prediction probabilities
    probabilities = model.predict_proba(X_test)[:, 1]

    # 2. Apply selected threshold
    predictions = (probabilities >= threshold).astype(int)

    # 3. Calculate final model metrics
    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    pr_auc = average_precision_score(y_test, probabilities)
    roc_auc = roc_auc_score(y_test, probabilities)

    cm = confusion_matrix(y_test, predictions, labels=[0, 1])

    tn, fp, fn, tp = cm.ravel()

    # 4. Save final evaluation metrics
    metrics = pd.DataFrame([{
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "PR_AUC": pr_auc,
        "ROC_AUC": roc_auc,
        "Threshold": threshold,
        "True_Negatives": tn,
        "False_Positives": fp,
        "False_Negatives": fn,
        "True_Positives": tp
    }])

    metrics.to_csv(
        REPORT_DIR / "final_model_evaluation.csv",
        index=False
    )

    # 5. Save confusion matrix
    pd.DataFrame(
        cm,
        index=["Actual_Non_Fraud", "Actual_Fraud"],
        columns=["Predicted_Non_Fraud", "Predicted_Fraud"]
    ).to_csv(REPORT_DIR / "final_confusion_matrix.csv")

    # 6. Generate Precision-Recall curve
    pr_precision, pr_recall, pr_thresholds = (
        precision_recall_curve(y_test, probabilities)
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        pr_recall,
        pr_precision,
        label=f"Precision-Recall Curve (AP = {pr_auc:.4f})"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve - Fraud Detection")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "precision_recall_curve.png",
        dpi=300
    )

    plt.close()

    # 7. Compare different classification thresholds
    threshold_values = sorted(set([
        0.30, 0.40, 0.50, 0.60,
        0.70, 0.80, 0.90,
        float(threshold)
    ]))

    threshold_results = []

    for current_threshold in threshold_values:

        current_predictions = (
            probabilities >= current_threshold
        ).astype(int)

        current_cm = confusion_matrix(
            y_test,
            current_predictions,
            labels=[0, 1]
        )

        current_tn, current_fp, current_fn, current_tp = (
            current_cm.ravel()
        )

        threshold_results.append({
            "Threshold": current_threshold,

            "Precision": precision_score(
                y_test,
                current_predictions,
                zero_division=0
            ),

            "Recall": recall_score(
                y_test,
                current_predictions,
                zero_division=0
            ),

            "F1_Score": f1_score(
                y_test,
                current_predictions,
                zero_division=0
            ),

            "True_Negatives": current_tn,
            "False_Positives": current_fp,
            "False_Negatives": current_fn,
            "True_Positives": current_tp
        })

    threshold_df = pd.DataFrame(threshold_results)

    threshold_df.to_csv(
        REPORT_DIR / "threshold_comparison.csv",
        index=False
    )

    # 8. Plot threshold comparison
    plt.figure(figsize=(10, 6))

    plt.plot(
        threshold_df["Threshold"],
        threshold_df["Precision"],
        marker="o",
        label="Precision"
    )

    plt.plot(
        threshold_df["Threshold"],
        threshold_df["Recall"],
        marker="o",
        label="Recall"
    )

    plt.plot(
        threshold_df["Threshold"],
        threshold_df["F1_Score"],
        marker="o",
        label="F1 Score"
    )

    plt.axvline(
        x=threshold,
        linestyle="--",
        label=f"Selected Threshold ({threshold:.4f})"
    )

    plt.xlabel("Classification Threshold")
    plt.ylabel("Score")
    plt.title("Performance Comparison Across Thresholds")

    plt.xticks(threshold_values, rotation=45)
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "threshold_analysis.png",
        dpi=300
    )

    plt.close()

    # 9. Display results
    print("\n========== FINAL MODEL EVALUATION ==========")

    print(metrics.round(4).to_string(index=False))

    print("\nConfusion Matrix:")
    print(cm)

    print("\n========== THRESHOLD COMPARISON ==========")

    print(threshold_df.round(4).to_string(index=False))

    print("\nReports saved successfully in reports/")

    return metrics, cm
