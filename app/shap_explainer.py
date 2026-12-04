
from pathlib import Path

import joblib
import shap
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt


# ---------------- PATH CONFIGURATION ----------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "experimental_fraud_pipeline.pkl"


# ---------------- LOAD MODEL AND EXPLAINER ----------------

@st.cache_resource
def load_explainer():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    pipeline = joblib.load(MODEL_PATH)

    # Extract XGBoost estimator from the pipeline
    xgb_model = pipeline.steps[-1][1]

    explainer = shap.TreeExplainer(xgb_model)

    return pipeline, explainer


# ---------------- GENERATE SHAP EXPLANATION ----------------

def get_transaction_explanation(transaction):

    pipeline, explainer = load_explainer()

    # Apply the same preprocessing used during training
    processed_transaction = pipeline[:-1].transform(transaction)

    # Calculate SHAP values
    shap_output = explainer.shap_values(processed_transaction)

    # Handle different SHAP output formats
    if isinstance(shap_output, list):
        shap_values = np.asarray(shap_output[1])[0]

    else:
        shap_values = np.asarray(shap_output)

        if shap_values.ndim == 3:
            shap_values = shap_values[0, :, 1]

        elif shap_values.ndim == 2:
            shap_values = shap_values[0]

        else:
            shap_values = shap_values.reshape(-1)

    # Get expected value
    base_value = explainer.expected_value

    if isinstance(base_value, (list, np.ndarray)):
        base_value = np.asarray(base_value).reshape(-1)

        if len(base_value) > 1:
            base_value = base_value[1]
        else:
            base_value = base_value[0]

    base_value = float(base_value)

    # Create SHAP explanation object
    shap_explanation = shap.Explanation(
        values=shap_values,
        base_values=base_value,
        data=processed_transaction[0],
        feature_names=list(transaction.columns)
    )

    return shap_explanation


# ---------------- INDIVIDUAL SHAP FEATURE ANALYSIS ----------------

def explain_transaction(transaction):

    shap_explanation = get_transaction_explanation(transaction)

    explanation = pd.DataFrame({
        "Feature": shap_explanation.feature_names,
        "SHAP_Value": shap_explanation.values
    })

    explanation["Contribution"] = explanation["SHAP_Value"].apply(
        lambda value:
        "Increases fraud prediction"
        if value > 0
        else "Decreases fraud prediction"
    )

    explanation["Importance"] = explanation["SHAP_Value"].abs()

    explanation = explanation.sort_values(
        by="Importance",
        ascending=False
    ).reset_index(drop=True)

    return explanation


# ---------------- SHAP WATERFALL PLOT ----------------


def create_waterfall_plot(transaction):

    shap_explanation = get_transaction_explanation(transaction)

    plt.close("all")

    shap.plots.waterfall(
        shap_explanation,
        max_display=12,
        show=False
    )

    fig = plt.gcf()

    # Resize the waterfall plot
    fig.set_size_inches(10, 5)

    fig.tight_layout()

    return fig

