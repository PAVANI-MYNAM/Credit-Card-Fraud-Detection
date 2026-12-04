
import pandas as pd

from app.fraud_predictor import predict_transactions


# ==========================================================
# SINGLE TRANSACTION PREDICTION
# ==========================================================

def predict_single_transaction(transaction):

    data = pd.DataFrame([transaction])

    results = predict_transactions(data)

    result = results.iloc[0]

    return {
        "fraud_probability": float(result["Fraud_Probability"]),
        "prediction": int(result["Prediction"]),
        "risk_level": str(result["Risk_Level"])
    }


# ==========================================================
# BATCH TRANSACTION PREDICTION
# ==========================================================

def predict_batch_transactions(transactions):

    data = pd.DataFrame(transactions)

    results = predict_transactions(data)

    predictions = []

    for _, row in results.iterrows():

        predictions.append({
            "fraud_probability": float(row["Fraud_Probability"]),
            "prediction": int(row["Prediction"]),
            "risk_level": str(row["Risk_Level"])
        })

    return {
        "total_transactions": len(results),
        "fraud_count": int((results["Prediction"] == 1).sum()),
        "legitimate_count": int((results["Prediction"] == 0).sum()),
        "results": predictions
    }
