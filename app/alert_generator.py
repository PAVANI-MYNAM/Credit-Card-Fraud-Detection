
# ---------------- AUTOMATED FRAUD ALERT GENERATOR ----------------

def generate_fraud_alert(fraud_probability, explanation):

    """
    Generate a readable fraud alert using prediction
    probability and SHAP feature contributions.
    """

    # Identify features pushing the prediction toward fraud
    contributing_features = explanation[
        explanation["SHAP_Value"] > 0
    ].sort_values(
        by="SHAP_Value",
        ascending=False
    ).head(3)

    # Generate alert details
    alert = {
        "fraud_probability": float(fraud_probability),
        "risk_level": "High Risk",
        "top_reasons": contributing_features["Feature"].tolist(),
        "recommendation": (
            "Review this transaction before approval. "
            "Verify the transaction details before taking action."
        )
    }

    return alert
