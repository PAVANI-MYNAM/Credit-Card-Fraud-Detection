# 💳 FraudGuard AI — Credit Card Fraud Detection System

An end-to-end credit card fraud detection system built using **Machine Learning, XGBoost, SMOTE, and Explainable AI**. It identifies potentially fraudulent transactions, estimates fraud probability, and supports risk-based decision-making through an interactive Streamlit dashboard and FastAPI backend.

The project includes model comparison, imbalanced data handling, threshold optimization, SHAP explanations, and transaction analysis.

## ✨ Key Features

- **Fraud Detection:** Predicts whether a transaction is legitimate or potentially fraudulent.
- **Model Comparison:** Evaluates Logistic Regression, Random Forest, XGBoost, LightGBM, and CatBoost.
- **Imbalanced Data Handling:** Applies SMOTE to address the low proportion of fraudulent transactions.
- **Threshold Optimization:** Selects a classification threshold using out-of-fold predictions.
- **Explainable AI:** Uses SHAP to explain influential transaction features.
- **Risk Classification:** Displays transaction predictions, fraud probabilities, and risk levels.
- **Interactive Dashboard:** Streamlit interface for single and batch transaction analysis.
- **REST API:** FastAPI endpoints for single and batch predictions.

## 🧠 Model Development

Six model configurations were evaluated using **Stratified 5-Fold Cross-Validation**:

1. Logistic Regression
2. Random Forest
3. XGBoost
4. XGBoost + SMOTE
5. LightGBM + SMOTE
6. CatBoost + SMOTE

SMOTE was applied within the training folds to address class imbalance without modifying validation or test data.

### Cross-Validation Results

| Model | Precision | Recall | F1-Score | PR-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.0606 | 0.9179 | 0.1135 | 0.7537 |
| Random Forest | 0.9423 | 0.7513 | 0.8332 | 0.8325 |
| XGBoost | 0.8568 | 0.8386 | 0.8468 | 0.8449 |
| XGBoost + SMOTE | 0.6670 | 0.8465 | 0.7451 | **0.8489** |
| LightGBM + SMOTE | 0.8301 | 0.8412 | 0.8344 | 0.8294 |
| CatBoost + SMOTE | 0.6370 | 0.8465 | 0.7248 | 0.8380 |

**Selected model: XGBoost + SMOTE**

It achieved the highest mean cross-validation PR-AUC of **0.8489** among the evaluated configurations.

## 📊 Final Model Performance

The selected model was evaluated on an independent test dataset using the optimized probability threshold of **0.85**.

| Metric | Test Result |
|---|---:|
| Precision | **90.36%** |
| Recall | **78.95%** |
| F1-Score | **84.27%** |
| PR-AUC | **0.8060** |
| ROC-AUC | **0.9675** |
| Classification Threshold | **0.85** |

### Test Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,643 | 8 |
| Actual Fraud | 20 | 75 |

The threshold was selected using out-of-fold predictions by maximizing recall while maintaining precision of at least 0.80.

## 📂 Dataset Details

- **Dataset:** Credit Card Fraud Detection (European cardholders)
- Original records: 284,807
- Records after duplicate removal: 283,726
- Features: 30 transaction features
- Target: `Class` (0 = Legitimate, 1 = Fraud)
- Training samples: 226,980
- Testing samples: 56,746
- Fraud proportion: Approximately 0.17%

The dataset is highly imbalanced, making precision, recall, F1-score, and PR-AUC important evaluation metrics.

*The dataset is not included in this repository.*

## 💡 Explainable AI — SHAP

SHAP (SHapley Additive exPlanations) is integrated to interpret model predictions and identify influential transaction features.

The explanation module provides:
- Feature contribution analysis.
- Identification of features that increase or decrease fraud predictions.
- SHAP feature importance.
- Individual transaction waterfall explanations.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost, LightGBM, CatBoost |
| Imbalance Handling | Imbalanced-learn (SMOTE) |
| Explainable AI | SHAP |
| Visualization | Matplotlib |
| Frontend | Streamlit |
| Backend API | FastAPI |
| Model Persistence | Joblib |
| Development | VS Code |

## 🔄 System Workflow

1. Load and inspect the credit card transaction dataset.
2. Remove duplicate records and prepare features.
3. Split data using stratified sampling.
4. Train and compare six model configurations.
5. Apply SMOTE within training folds for selected experiments.
6. Select the model using cross-validation PR-AUC.
7. Optimize the classification threshold using out-of-fold predictions.
8. Evaluate the selected model on untouched test data.
9. Generate SHAP explanations.
10. Display predictions and transaction analysis through Streamlit and FastAPI.

## 🏗️ System Architecture

![FraudGuard AI Architecture](assets/fraudgaurd_architecture.png)

## 📸 Application Screenshots

### Dashboard
![Dashboard](assets/dashboard.png)

### Fraud Prediction
![Prediction Result](assets/prediction.png)

### SHAP Explainability
![SHAP Explanation](assets/shap_explanation.png)

### Transaction History
![Transaction History](assets/transaction_history.png)

## 📁 Project Structure

```text
credit_card_fraud_detection/
│
├── api/
│   ├── main.py
│   ├── schemas.py
│   └── api_predictor.py
│
├── app/
│   ├── streamlit_app.py
│   ├── fraud_predictor.py
│   ├── shap_explainer.py
│   ├── alert_generator.py
│   └── api_client.py
│
├── assets/
│   └── application screenshots and architecture
│
├── models/
│   ├── experimental_fraud_pipeline.pkl
│   ├── experimental_model_config.json
│   ├── final_fraud_pipeline.pkl
│   └── model_config.json
│
├── reports/
│   └── evaluation results, charts and SHAP reports
│
├── src/
│   ├── EDA.py
│   ├── data_preprocessing.py
│   ├── feature_preparation.py
│   ├── cross_validation.py
│   ├── threshold_tuning.py
│   ├── final_evaluation.py
│   └── model_explainability.py
│
├── pipeline.py
├── visualize_class_distribution.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/PAVANI-MYNAM/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app/streamlit_app.py
```

### 5. Run the FastAPI backend

```bash
uvicorn api.main:app --reload
```

Open the API documentation at:

`http://127.0.0.1:8000/docs`

**Note:** The original dataset is required to rerun the training pipeline. Pre-trained model files are included in the repository.

## 📌 Project Highlights

- Developed an end-to-end fraud detection workflow for highly imbalanced transaction data.
- Compared six machine learning configurations, including SMOTE-based boosting models.
- Selected XGBoost + SMOTE based on cross-validation PR-AUC.
- Optimized the fraud classification threshold using out-of-fold predictions.
- Integrated SHAP for model interpretability.
- Developed an interactive Streamlit dashboard and FastAPI prediction endpoints.

---

**Built with Python, Machine Learning, XGBoost, SMOTE, SHAP, Streamlit, and FastAPI.**
