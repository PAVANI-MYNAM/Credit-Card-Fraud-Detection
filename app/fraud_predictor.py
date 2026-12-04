
from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
from functools import lru_cache


# ---------------- PROJECT PATHS ----------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "experimental_fraud_pipeline.pkl"
CONFIG_PATH = BASE_DIR / "models" / "experimental_model_config.json"


# ---------------- MODEL CONFIGURATION ----------------

FEATURE_COLUMNS = (
    ["Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["Amount"]
)


# ---------------- LOAD MODEL AND CONFIGURATION ----------------

@lru_cache(maxsize=1)
def load_model_and_config():
    """Load the trained ML pipeline and its configuration."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained pipeline not found: {MODEL_PATH}"
        )

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Model configuration not found: {CONFIG_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    with open(CONFIG_PATH, "r") as file:
        config = json.load(file)

    threshold = float(config["fraud_threshold"])

    if not 0 <= threshold <= 1:
        raise ValueError("Invalid fraud threshold in model_config.json")

    return model, threshold


# ---------------- FRAUD PREDICTION ----------------

def predict_transactions(data):
    """
    Predict fraud for one or more transactions.

    Required input:
    Time, V1-V28 and Amount.
    """

    model, fraud_threshold = load_model_and_config()

    if data.empty:
        raise ValueError("Uploaded transaction data is empty.")

    transactions = data.copy()

    # Check required columns
    missing_columns = [
        col for col in FEATURE_COLUMNS
        if col not in transactions.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Keep features in training order
    X = transactions[FEATURE_COLUMNS].copy()

    # Convert features to numeric
    for col in FEATURE_COLUMNS:
        original = X[col]
        converted = pd.to_numeric(original, errors="coerce")

        # Reject non-numeric values, but allow genuinely missing values
        invalid = original.notna() & converted.isna()

        if invalid.any():
            raise ValueError(
                f"Column '{col}' contains non-numeric values."
            )

        X[col] = converted

    # Reject infinite values
    if np.isinf(X.to_numpy(dtype=float)).any():
        raise ValueError(
            "Transaction data contains infinite values."
        )

    # Predict probabilities.
    # The saved pipeline performs its own preprocessing.
    fraud_probabilities = model.predict_proba(X)[:, 1]

    # Apply the threshold selected using training OOF predictions
    predictions = (
        fraud_probabilities >= fraud_threshold
    ).astype(int)

    # Prepare results
    results = transactions.copy()

    results["Fraud_Probability"] = fraud_probabilities
    results["Prediction"] = predictions

    results["Risk_Level"] = [
        "High Risk" if prediction == 1 else "Low Risk"
        for prediction in predictions
    ]

    return results
