import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "reports"

RANDOM_STATE = 42


def build_models(y_train):
    """Create preprocessing and model pipelines."""

    negative = int((y_train == 0).sum())
    positive = int((y_train == 1).sum())

    scale_pos_weight = negative / positive

    models = {
        "Logistic Regression": SklearnPipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": SklearnPipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "XGBoost": SklearnPipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=300,
                        max_depth=5,
                        learning_rate=0.05,
                        scale_pos_weight=scale_pos_weight,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        eval_metric="aucpr",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "XGBoost + SMOTE": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=300,
                        max_depth=5,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        eval_metric="aucpr",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "LightGBM + SMOTE": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                (
                    "model",
                    LGBMClassifier(
                        n_estimators=300,
                        learning_rate=0.05,
                        num_leaves=31,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                        verbosity=-1,
                    ),
                ),
            ]
        ),
        "CatBoost + SMOTE": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                (
                    "model",
                    CatBoostClassifier(
                        iterations=300,
                        depth=6,
                        learning_rate=0.05,
                        random_seed=RANDOM_STATE,
                        verbose=0,
                        thread_count=-1,
                        allow_writing_files=False,
                    ),
                ),
            ]
        ),
    }

    return models


def run_cross_validation(X_train, y_train):
    """Evaluate all models using Stratified 5-Fold CV."""

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    scoring = {
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
    }

    models = build_models(y_train)
    results = []

    for name, model in models.items():
        print(f"\nRunning Cross-Validation: {name}")

        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )

        row = {"Model": name}

        for metric in scoring:
            values = scores[f"test_{metric}"]

            row[f"{metric.upper()}_Mean"] = values.mean()
            row[f"{metric.upper()}_Std"] = values.std()

        results.append(row)

        print("PR-AUC:", row["PR_AUC_Mean"])
        print("Precision:", row["PRECISION_Mean"])
        print("Recall:", row["RECALL_Mean"])
        print("F1-score:", row["F1_Mean"])

    results_df = pd.DataFrame(results)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(REPORT_DIR / "cross_validation_results.csv", index=False)

    print("\nCross-validation results:")
    print(results_df.to_string(index=False))

    print("\nResults saved successfully!")

    return results_df


if __name__ == "__main__":
    X_train = pd.read_csv(BASE_DIR / "data" / "processed" / "X_train.csv")

    y_train = pd.read_csv(BASE_DIR / "data" / "processed" / "y_train.csv").squeeze(
        "columns"
    )

    run_cross_validation(X_train, y_train)
