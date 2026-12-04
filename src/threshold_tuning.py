
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)


BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "reports"


def tune_threshold(
    y_true,
    probabilities,
    min_precision=0.80
):

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Thresholds to compare
    thresholds = np.arange(0.10, 1.00, 0.01)

    results = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y_true,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_true,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        results.append({
            "Threshold": threshold,
            "Precision": precision,
            "Recall": recall,
            "F1_Score": f1
        })

    results_df = pd.DataFrame(results)

    # Save threshold comparison
    results_df.to_csv(
        REPORT_DIR / "threshold_tuning_results.csv",
        index=False
    )

    # Select threshold with maximum recall
    # while satisfying minimum precision
    eligible = results_df[
        results_df["Precision"] >= min_precision
    ]

    if not eligible.empty:

        best_row = eligible.sort_values(
            ["Recall", "F1_Score"],
            ascending=False
        ).iloc[0]

        selection_method = (
            f"Maximum recall with precision >= {min_precision:.2f}"
        )

    else:

        # Fallback: maximize F1 if no threshold
        # satisfies the minimum precision
        best_row = results_df.loc[
            results_df["F1_Score"].idxmax()
        ]

        selection_method = "Maximum F1 (precision constraint not met)"

    best_threshold = float(best_row["Threshold"])

    # Plot threshold comparison
    plt.figure(figsize=(10, 6))

    plt.plot(
        results_df["Threshold"],
        results_df["Precision"],
        label="Precision"
    )

    plt.plot(
        results_df["Threshold"],
        results_df["Recall"],
        label="Recall"
    )

    plt.plot(
        results_df["Threshold"],
        results_df["F1_Score"],
        label="F1 Score"
    )

    plt.axvline(
        best_threshold,
        linestyle="--",
        label=f"Selected Threshold: {best_threshold:.2f}"
    )

    plt.xlabel("Classification Threshold")
    plt.ylabel("Score")
    plt.title("Threshold Tuning - Precision vs Recall")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "threshold_tuning_curve.png",
        dpi=300
    )

    plt.close()

    print("\n========== THRESHOLD TUNING ==========")
    print(f"Selection Method: {selection_method}")
    print(f"Minimum Precision: {min_precision:.2f}")
    print(f"Best Threshold: {best_threshold:.4f}")
    print(f"Precision: {best_row['Precision']:.4f}")
    print(f"Recall: {best_row['Recall']:.4f}")
    print(f"F1 Score: {best_row['F1_Score']:.4f}")

    return best_threshold
