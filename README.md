# 💳 FraudGuard AI — Credit Card Fraud Detection System

An intelligent credit card fraud detection system built using **Machine Learning, XGBoost, and Explainable AI** to identify potentially fraudulent transactions and support risk-based decision-making.

The application combines imbalanced data handling, model comparison, threshold optimization, SHAP-based explanations, and an interactive Streamlit dashboard.

## ✨ Key Features

- **Fraud Detection:** Identifies potentially fraudulent credit card transactions using machine learning.
- **Model Comparison:** Evaluates Logistic Regression, Random Forest, and XGBoost.
- **Imbalanced Dataset Handling:** Uses stratified splitting, class weights, and evaluation metrics suitable for highly imbalanced data.
- **Threshold Optimization:** Selects a probability threshold to balance fraud detection and false alarms.
- **Explainable AI:** Uses SHAP to identify influential transaction features.
- **Risk Classification:** Categorizes transactions into risk levels based on predicted fraud probability.
- **Interactive Dashboard:** Streamlit interface for individual transaction predictions and transaction history.

## 🧠 Model Performance

The final XGBoost model was evaluated on an independent test dataset using the selected probability threshold of **0.9228**.

| Metric | Test Result |
|---|---:|
| Precision | **97.22%** |
| Recall | **73.68%** |
| F1-Score | **83.83%** |
| PR-AUC | **0.8147** |
| ROC-AUC | **0.9713** |

### Test Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,649 | 2 |
| Actual Fraud | 25 | 70 |

The selected threshold prioritizes high precision while detecting a substantial proportion of fraudulent transactions.

## 📊 Dataset Details

- Dataset: Credit Card Fraud Detection (European cardholders)
- Original records: 284,807
- Records after duplicate removal: 283,726
- Features: 30 transaction features
- Target: `Class` (0 = Legitimate, 1 = Fraud)
- Training samples: 226,980
- Test samples: 56,746

The dataset is highly imbalanced, with fraudulent transactions representing approximately 0.17% of the cleaned records.

## 🔍 Model Comparison

Three machine learning algorithms were evaluated:

- Logistic Regression
- Random Forest
- XGBoost

XGBoost achieved the strongest cross-validation PR-AUC among the compared models in the reported experiment.

| Model | Cross-validation PR-AUC |
|---|---:|
| Logistic Regression | 0.7537 |
| Random Forest | 0.8325 |
| XGBoost | **0.8449** |

## 💡 Explainable AI — SHAP

SHAP (SHapley Additive exPlanations) is integrated to help interpret model predictions by identifying influential transaction features.

### Top Influential Features

| Feature | Mean Absolute SHAP Value |
|---|---:|
| V14 | 2.3319 |
| V4 | 1.7935 |
| V12 | 0.9803 |
| V10 | 0.7490 |
| V3 | 0.6878 |
| V11 | 0.6851 |
| V8 | 0.5913 |
| V26 | 0.3581 |
| V15 | 0.3298 |
| V19 | 0.2914 |

These values represent feature importance based on mean absolute SHAP values.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Data Visualization | Matplotlib |
| Explainable AI | SHAP |
| Frontend / Dashboard | Streamlit |
| Model Persistence | Pickle |
| Development | VS Code, Jupyter Notebook |

## 🔄 How It Works

1. Transaction data is cleaned and duplicate records are removed.
2. Features and target labels are separated.
3. Data is divided into stratified training and testing sets.
4. Features are scaled using the fitted scaler.
5. Multiple machine learning models are trained and compared.
6. The selected XGBoost model predicts fraud probability.
7. An optimized threshold determines the transaction classification.
8. SHAP explains influential features behind predictions.
9. The Streamlit dashboard displays fraud probability, prediction, risk level, and transaction history.

## System Architecture


![FraudGuard AI Architecture](assets/fraudgaurd_architecture.png)
## Application Screenshots

### Dashboard
![Dashboard](assets/dashboard.png)

### Fraud Prediction
![Prediction Result](assets/prediction.png)

### SHAP Explainability
![SHAP Explanation](assets/shap_explanation.png)

### Transaction History
![Transaction History](assets/transaction_history.png)

## 📂 Project Structure

```text
credit_card_fraud_detection/
│
├── app/
│   ├── app.py
│   ├── fraud_predictor.py
│   ├── shap_explainer.py
│   └── alert_generator.py
│
├── models/
│   ├── xgboost_comparison.pkl
│   └── scaler.pkl
│
├── reports/
│
├── data/
│
├── notebooks/
│
├── requirements.txt
└── README.md
```

*Adjust the example file names above to match the final structure of your GitHub repository.*

## ⚙️ Installation & Setup

**1. Clone the repository**

```bash
git clone https://github.com/PAVANI-MYNAM/Credit-Card-Fraud-Detection
cd credit_card_fraud_detection
```

**2. Create and activate a virtual environment**

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app/app.py
```

Open the local Streamlit URL displayed in your terminal.

## 📌 Project Highlights

- Built an end-to-end machine learning workflow for highly imbalanced transaction data.
- Compared multiple classification algorithms using fraud-focused evaluation metrics.
- Applied probability threshold optimization to improve fraud classification precision.
- Integrated SHAP for model interpretability.
- Developed an interactive dashboard for transaction analysis and risk classification.
- Combined predictive modeling, explainability, and visualization in a single application.

---

**Built with Python, Machine Learning, XGBoost, SHAP, and Streamlit.**
