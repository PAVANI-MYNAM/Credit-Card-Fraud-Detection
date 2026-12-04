
from fastapi import FastAPI, HTTPException
from api.schemas import TransactionInput, BatchTransactionInput
from api.api_predictor import (
    predict_single_transaction,
    predict_batch_transactions
)

app = FastAPI(
    title="FraudGuard AI API",
    description="REST API for credit card fraud detection using XGBoost and Machine Learning.",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Welcome to FraudGuard AI REST API",
        "status": "Active",
        "model": "XGBoost"
    }


@app.get("/health")
def health_check():
    return {
        "status": "Healthy",
        "message": "FraudGuard AI API is running successfully"
    }


@app.get("/model-info")
def model_info():
    return {
        "model_name": "XGBoost",
        "project": "FraudGuard AI",
        "task": "Credit Card Fraud Detection",
        "features_required": 30,
        "explainability": "SHAP",
        "model_version": "1.0"
    }


@app.post("/predict")
def predict(transaction: TransactionInput):

    try:
        result = predict_single_transaction(transaction.dict())

        return {
            "message": "Transaction prediction completed",
            **result
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Model or configuration file is unavailable."
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during prediction."
        )


@app.post("/predict/batch")
def predict_batch(request: BatchTransactionInput):

    try:
        transactions = [
            transaction.dict()
            for transaction in request.transactions
        ]

        result = predict_batch_transactions(transactions)

        return {
            "message": "Batch prediction completed",
            **result
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Model or configuration file is unavailable."
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during batch prediction."
        )
