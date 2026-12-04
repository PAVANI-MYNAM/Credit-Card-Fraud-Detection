
import json
import joblib

from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.threshold_tuning import tune_threshold
from src.final_evaluation import evaluate_model
from src.data_preprocessing import preprocess_data
from src.feature_preparation import prepare_data
from src.cross_validation import run_cross_validation, build_models


# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

RANDOM_STATE = 42
N_SPLITS = 5


def main():

    print("\n========== STEP 1: DATA PREPROCESSING ==========")

    df = preprocess_data()

    print("\n========== STEP 2: FEATURE PREPARATION ==========")

    X_train, X_test, y_train, y_test = prepare_data(df)

    print("\n========== STEP 3: CROSS-VALIDATION ==========")

    cv_results = run_cross_validation(X_train, y_train)

    # Select the model with the highest mean PR-AUC
    best_model_name = (
        cv_results.sort_values(
            by="PR_AUC_Mean",
            ascending=False
        ).iloc[0]["Model"]
    )

    print("\nSelected experimental model:", best_model_name)

    models = build_models(y_train)
    final_model = models[best_model_name]

    print("\n========== STEP 4: THRESHOLD TUNING ==========")

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Generate out-of-fold probabilities using training data only
    oof_probabilities = cross_val_predict(
        final_model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1
    )[:, 1]

    best_threshold = tune_threshold(
        y_train,
        oof_probabilities
    )

    print("\nSelected threshold:", best_threshold)

    print("\n========== STEP 5: FINAL EXPERIMENTAL MODEL TRAINING ==========")

    # Train selected model on the complete original training set.
    # SMOTE, if selected, runs inside its pipeline.
    final_model.fit(X_train, y_train)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Save separately to protect the existing production model
    joblib.dump(
        final_model,
        MODEL_DIR / "experimental_fraud_pipeline.pkl"
    )

    # Save experimental model configuration separately
    with open(
        MODEL_DIR / "experimental_model_config.json",
        "w"
    ) as file:

        json.dump(
            {
                "model_name": best_model_name,
                "fraud_threshold": float(best_threshold),
                "cross_validation": "Stratified 5-Fold",
                "imbalance_handling": (
                    "SMOTE"
                    if "SMOTE" in best_model_name
                    else "Existing class-weight or scale_pos_weight strategy"
                )
            },
            file,
            indent=4
        )

    print("\nExperimental model and configuration saved.")

    print("\n========== STEP 6: FINAL TEST EVALUATION ==========")

    # Evaluate using the original, untouched test dataset
    evaluate_model(
        final_model,
        X_test,
        y_test,
        best_threshold
    )

    print("\n========== EXPERIMENT COMPLETED SUCCESSFULLY ==========")


if __name__ == "__main__":
    main()
