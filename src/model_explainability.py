
import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt

from pathlib import Path


# ---------------- PROJECT PATHS ----------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "experimental_fraud_pipeline.pkl"


# ---------------- LOAD FINAL MODEL ----------------

pipeline = joblib.load(MODEL_PATH)

# Extract trained XGBoost estimator
model = pipeline.steps[-1][1]


# ---------------- LOAD TRAINING DATA ----------------

X_train = pd.read_csv(DATA_DIR / "X_train.csv")

# Apply the exact preprocessing used by the pipeline
X_processed = pipeline[:-1].transform(X_train)

# Use reproducible sample
X_sample = X_processed[:1000]

feature_names = X_train.columns


# ---------------- SHAP ANALYSIS ----------------

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_sample)

# Handle binary classification output formats
if isinstance(shap_values, list):
    shap_values = shap_values[1]

elif np.asarray(shap_values).ndim == 3:
    shap_values = np.asarray(shap_values)[:, :, 1]


# ---------------- SHAP SUMMARY PLOT ----------------

plt.figure(figsize=(10, 7))

shap.summary_plot(
    shap_values,
    X_sample,
    feature_names=feature_names,
    show=False,
    max_display=20
)

plt.tight_layout()

fig = plt.gcf()
fig.set_size_inches(9, 4)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "shap_summary.png",
    bbox_inches="tight",
    dpi=200
)

plt.close(fig)


# ---------------- FEATURE IMPORTANCE ----------------

importance = pd.DataFrame({
    "Feature": feature_names,
    "Mean_Absolute_SHAP": abs(shap_values).mean(axis=0)
})

importance = importance.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
)

print("\n--- TOP 10 IMPORTANT FEATURES ---")

print(importance.head(10).to_string(index=False))

importance.to_csv(
    REPORT_DIR / "shap_feature_importance.csv",
    index=False
)

print("\nSHAP analysis completed successfully!")
