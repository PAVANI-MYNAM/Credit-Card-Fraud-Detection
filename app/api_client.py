
import requests
import pandas as pd


# ==========================================================
# FASTAPI CONFIGURATION
# ==========================================================

API_URL = "http://127.0.0.1:8000/predict/batch"

FEATURE_COLUMNS = (
    ["Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["Amount"]
)


# ==========================================================
# BATCH PREDICTION THROUGH REST API
# ==========================================================

def predict_transactions_api(data):

    if data.empty:
        raise ValueError("Transaction data is empty.")

    missing_columns = [
        col for col in FEATURE_COLUMNS
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Prepare transaction data in training feature order
    transactions = data[FEATURE_COLUMNS].copy()

    # Convert values to numeric
    for col in FEATURE_COLUMNS:

        original = transactions[col]
        converted = pd.to_numeric(
            original,
            errors="coerce"
        )

        invalid = original.notna() & converted.isna()

        if invalid.any():
            raise ValueError(
                f"Column '{col}' contains non-numeric values."
            )

        transactions[col] = converted

    # Convert missing values to JSON null
    transactions = transactions.astype(object).where(
        pd.notna(transactions),
        None
    )

    payload = {
        "transactions": transactions.to_dict(
            orient="records"
        )
    }

    try:

        response = requests.post(
            API_URL,
            json=payload,
            timeout=120
        )

        response.raise_for_status()

        api_response = response.json()

        predictions = pd.DataFrame(
            api_response["results"]
        )

        if len(predictions) != len(data):
            raise ValueError(
                "API returned an unexpected number of predictions."
            )

        # Preserve original transaction information
        results = data.copy()

        results["Fraud_Probability"] = (
            predictions["fraud_probability"].values
        )

        results["Prediction"] = (
            predictions["prediction"].values
        )

        results["Risk_Level"] = (
            predictions["risk_level"].values
        )

        return results

    except requests.exceptions.RequestException as error:

        raise RuntimeError(
            f"Unable to communicate with FraudGuard AI API: {error}"
        )
