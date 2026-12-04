
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from api_client import predict_transactions_api



from shap_explainer import (
    explain_transaction,
    create_waterfall_plot
)

from alert_generator import generate_fraud_alert


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="FraudGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: linear-gradient(135deg, #0b1220, #111c2e);
        color: #f1f5f9;
    }

    [data-testid="stSidebar"] {
        background: #101a2b;
        border-right: 1px solid #26364d;
    }

    [data-testid="stSidebar"] * {
        color: #e2e8f0;
    }

    .main-title {
        font-size: 32px;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 5px;
    }

    .subtitle {
        color: #9eafc5;
        font-size: 14px;
        margin-bottom: 22px;
    }

    .hero {
        background: linear-gradient(120deg, #173c55, #18304a, #26345b);
        padding: 28px;
        border-radius: 18px;
        border: 1px solid #35516e;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        font-size: 29px;
        margin-bottom: 8px;
    }

    .hero p {
        color: #c3d4e5;
        font-size: 14px;
    }

    .metric-card {
        background: #172438;
        border: 1px solid #293c55;
        padding: 20px;
        border-radius: 15px;
        min-height: 125px;
    }

    .metric-label {
        color: #9eafc5;
        font-size: 13px;
    }

    .metric-value {
        color: #ffffff;
        font-size: 27px;
        font-weight: 800;
        margin-top: 10px;
    }

    .section-heading {
        color: #ffffff;
        font-size: 20px;
        font-weight: 700;
        margin-top: 25px;
        margin-bottom: 15px;
    }

    .info-card {
        background: #172438;
        border: 1px solid #293c55;
        border-radius: 14px;
        padding: 20px;
        min-height: 130px;
    }

    .info-card h3 {
        color: #ffffff;
        font-size: 16px;
    }

    .info-card p {
        color: #a9b8cb;
        font-size: 13px;
        line-height: 1.6;
    }

    .status {
        color: #5ee0b5;
        font-size: 12px;
        font-weight: 700;
    }

    .stButton > button {
        background: linear-gradient(90deg, #168b83, #20ad98);
        color: white;
        border: none;
        border-radius: 9px;
        padding: 10px 20px;
        font-weight: 600;
    }

    .stButton > button:hover {
        background: #159b8c;
        color: white;
        border: none;
    }

    div[data-testid="stFileUploader"] {
        background: #172438;
        border: 1px dashed #45617e;
        border-radius: 12px;
        padding: 15px;
    }

    hr {
        border-color: #293c55;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================================
# SESSION STATE
# ==========================================================

if "prediction_results" not in st.session_state:
    st.session_state.prediction_results = None

if "transaction_history" not in st.session_state:
    st.session_state.transaction_history = []


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.markdown("## 🛡️ FraudGuard AI")
    st.caption("INTELLIGENT FRAUD MONITORING")

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        ["Dashboard", "Transaction History"]
    )

    st.markdown("---")

    st.markdown("### ⚙️ System Information")

    st.markdown(
        '<p class="status">● Application Active</p>',
        unsafe_allow_html=True
    )

    st.caption("Model: XGBoost")
    st.caption("Explainability: SHAP")
    st.caption("Version: 1.0")


# ==========================================================
# DASHBOARD
# ==========================================================

if page == "Dashboard":

    # ------------------------------------------------------
    # 1. WELCOME SECTION
    # ------------------------------------------------------

    st.markdown(
        """
        <div class="hero">
            <h1>Welcome to FraudGuard AI 🛡️</h1>
            <p>Intelligent credit card fraud detection with explainable
            machine learning alerts.</p>
            <p>Analyze transactions, identify suspicious activity,
            and monitor fraud risks in one place.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="main-title">Fraud Monitoring Dashboard</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="subtitle">Transaction intelligence and risk overview</div>',
        unsafe_allow_html=True,
    )


    # ------------------------------------------------------
    # 2. TRANSACTION UPLOAD
    # ------------------------------------------------------

    st.markdown(
        '<div class="section-heading">🔍 Analyze Transactions</div>',
        unsafe_allow_html=True,
    )

    st.write(
        "Upload transaction data to identify potentially fraudulent activities."
    )

    st.info(
        "Required columns: Time, V1–V28 and Amount. "
        "Do not include the Class column."
    )

    uploaded_file = st.file_uploader(
        "Upload transaction CSV",
        type=["csv"],
        key="dashboard_upload"
    )

    if uploaded_file is not None:

        try:

            data = pd.read_csv(uploaded_file)

            st.markdown("### Uploaded Data Preview")

            st.dataframe(
                data.head(),
                use_container_width=True
            )

            if st.button(
                "🚀 Analyze Transactions",
                type="primary",
                use_container_width=True
            ):

                with st.spinner("Analyzing transactions through FastAPI..."):
                    results = predict_transactions_api(data)
                    st.session_state.prediction_results = results

                    st.session_state.transaction_history.append(
                        results.copy()
                    )

                st.success("Transaction analysis completed!")

                st.rerun()

        except Exception as error:

            st.error(f"Analysis failed: {error}")


    # ------------------------------------------------------
    # 3. KPI METRICS
    # ------------------------------------------------------

    results = st.session_state.prediction_results

    st.markdown("---")

    st.markdown("## 📊 Fraud Monitoring Overview")

    if results is not None:

        total_transactions = len(results)

        fraud_count = int(
            (results["Prediction"] == 1).sum()
        )

        legitimate_count = int(
            (results["Prediction"] == 0).sum()
        )

        fraud_rate = (
            fraud_count / total_transactions * 100
            if total_transactions > 0 else 0
        )

    else:

        total_transactions = 0
        fraud_count = 0
        legitimate_count = 0
        fraud_rate = 0


    col1, col2, col3, col4 = st.columns(4)

    metrics = [
        ("📊", "Transactions Analyzed", total_transactions),
        ("🚨", "Fraud Alerts", fraud_count),
        ("✅", "Legitimate Transactions", legitimate_count),
        ("📈", "Fraud Rate", f"{fraud_rate:.2f}%"),
    ]

    for col, metric in zip(
        [col1, col2, col3, col4],
        metrics
    ):

        icon, label, value = metric

        with col:

            st.markdown(
                f"""
                <div class="metric-card">
                    <div>{icon}</div>
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


    # ------------------------------------------------------
    # 4. FRAUD RISK ANALYTICS
    # ------------------------------------------------------

    if results is not None:

        st.markdown("---")

        st.markdown("## 📈 Fraud Risk Analytics")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("### Transaction Distribution")

            distribution = pd.DataFrame(
                {
                    "Transaction Type": [
                        "Legitimate",
                        "Fraud"
                    ],
                    "Count": [
                        legitimate_count,
                        fraud_count
                    ],
                }
            )

            st.bar_chart(
                distribution.set_index("Transaction Type")
            )

        with col2:

            st.markdown("### Fraud Probability Distribution")

            probability_bins = pd.cut(
                results["Fraud_Probability"],
                bins=[0, 0.25, 0.50, 0.75, 1.0],
                labels=[
                    "0–25%",
                    "25–50%",
                    "50–75%",
                    "75–100%"
                ],
                include_lowest=True
            )

            probability_distribution = (
                probability_bins.value_counts()
                .sort_index()
                .rename("Transactions")
            )

            st.bar_chart(probability_distribution)

        total = len(results)

        if total > 0:

            fraud_percentage = (
                fraud_count / total
            ) * 100

            st.info(
                f"Out of {total:,} analyzed transactions, "
                f"{fraud_count:,} were flagged as potentially fraudulent "
                f"({fraud_percentage:.2f}%)."
            )


    # ------------------------------------------------------
    # 5. HIGHEST AND LOWEST RISK TRANSACTIONS
    # ------------------------------------------------------

    if results is not None:

        st.markdown("---")

        st.markdown("## 🚨 Transaction Risk Monitoring")

        high_col, low_col = st.columns(2)

        with high_col:

            st.markdown("### 🔴 Highest-Risk Transactions")

            highest_risk = results.sort_values(
                by="Fraud_Probability",
                ascending=False
            ).head(5)

            st.dataframe(
                highest_risk[
                    [
                        "Fraud_Probability",
                        "Risk_Level"
                    ]
                ].style.format(
                    {
                        "Fraud_Probability": "{:.2%}"
                    }
                ),
                use_container_width=True
            )

        with low_col:

            st.markdown("### 🟢 Lowest-Risk Transactions")

            lowest_risk = results.sort_values(
                by="Fraud_Probability",
                ascending=True
            ).head(5)

            st.dataframe(
                lowest_risk[
                    [
                        "Fraud_Probability",
                        "Risk_Level"
                    ]
                ].style.format(
                    {
                        "Fraud_Probability": "{:.2%}"
                    }
                ),
                use_container_width=True
            )


    # ------------------------------------------------------
    # 6. INDIVIDUAL TRANSACTION EXPLAINABILITY
    # ------------------------------------------------------

    if results is not None:

        fraud_results = results[
            results["Prediction"] == 1
        ]

        st.markdown("---")

        st.markdown("## 🧠 Individual Transaction Explanation")

        if not fraud_results.empty:

            st.write(
                "Select a suspicious transaction to understand "
                "why the model classified it as potentially fraudulent."
            )

            suspicious_indices = fraud_results.index.tolist()

            selected_index = st.selectbox(
                "Select a suspicious transaction",
                suspicious_indices
            )

            feature_columns = (
                ["Time"] +
                [f"V{i}" for i in range(1, 29)] +
                ["Amount"]
            )

            transaction_input = results.loc[
                [selected_index],
                feature_columns
            ].copy()

            if st.button(
                "🧠 Explain This Transaction",
                use_container_width=True
            ):

                try:

                    with st.spinner("Generating SHAP explanation..."):

                        explanation = explain_transaction(
                            transaction_input
                        )

                    selected_probability = float(
                        results.loc[
                            selected_index,
                            "Fraud_Probability"
                        ]
                    )

                    alert = generate_fraud_alert(
                        selected_probability,
                        explanation
                    )

                    st.markdown("---")

                    st.markdown("### 🚨 Explainable Fraud Alert")

                    st.error(
                        f"⚠️ {alert['risk_level']} Transaction Detected"
                    )

                    st.metric(
                        "Fraud Probability",
                        f"{alert['fraud_probability'] * 100:.2f}%"
                    )

                    st.markdown("#### Why was this transaction flagged?")

                    if alert["top_reasons"]:

                        for feature in alert["top_reasons"]:

                            st.markdown(
                                f"- **{feature}** contributed toward "
                                "the fraud prediction."
                            )

                    else:

                        st.write(
                            "No positive SHAP feature contributions "
                            "were identified."
                        )

                    st.markdown("#### Recommended Action")

                    st.info(alert["recommendation"])

                    # Individual SHAP Waterfall Plot

                    st.markdown("### SHAP Waterfall Explanation")

                    with st.spinner(
                        "Generating SHAP waterfall plot..."
                    ):

                        waterfall_fig = create_waterfall_plot(
                            transaction_input
                        )

                        st.pyplot(
                            waterfall_fig,
                            use_container_width=False
                        )

                        plt.close(waterfall_fig)

                    st.caption(
                        "Positive SHAP values push the model output "
                        "toward fraud, while negative values push it "
                        "away from fraud."
                    )

                except Exception as error:

                    st.error(
                        f"Unable to generate transaction explanation: {error}"
                    )

        else:

            st.success(
                "No transactions crossed the selected fraud detection threshold."
            )


    # ------------------------------------------------------
    # 7. GLOBAL MODEL EXPLAINABILITY
    # ------------------------------------------------------

    st.markdown("---")

    st.markdown("## 🌍 Global Model Explainability")

    SHAP_SUMMARY_PATH = (
        Path(__file__).resolve().parent.parent
        / "reports"
        / "shap_summary.png"
    )

    if SHAP_SUMMARY_PATH.exists():

        st.markdown("### SHAP Feature Impact Summary")

        # Display a compact, centered Global SHAP Summary

        col1, col2, col3 = st.columns([1, 2, 1])

        with col2:

            st.image(
                str(SHAP_SUMMARY_PATH),
                use_container_width=True
            )

        st.caption(
            "This plot shows how different features influence "
            "the model's predictions across the sampled dataset."
        )

    else:

        st.info(
            "SHAP summary plot is not available. "
            "Run python src/model_explainability.py first."
        )


    # ------------------------------------------------------
    # 8. PLATFORM CAPABILITIES
    # ------------------------------------------------------

    st.markdown("---")

    st.markdown(
        '<div class="section-heading">Platform Capabilities</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown(
            """
            <div class="info-card">
                <h3>🔍 Fraud Detection</h3>
                <p>Identify potentially fraudulent transactions
                using your trained XGBoost model.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:

        st.markdown(
            """
            <div class="info-card">
                <h3>🧠 Explainable AI</h3>
                <p>Understand the features contributing to
                fraud predictions through SHAP.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:

        st.markdown(
            """
            <div class="info-card">
                <h3>🚨 Fraud Alerts</h3>
                <p>Highlight suspicious transactions and
                display their risk classifications.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    st.caption(
        "FraudGuard AI | Machine Learning + Explainable AI | Academic Project Prototype"
    )


# ==========================================================
# TRANSACTION HISTORY
# ==========================================================

elif page == "Transaction History":

    st.markdown(
        '<div class="main-title">📋 Transaction History</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Previously analyzed transaction batches</div>',
        unsafe_allow_html=True
    )

    history = st.session_state.transaction_history

    if history:

        for index, batch in enumerate(
            reversed(history),
            start=1
        ):

            fraud_count = int(
                (batch["Prediction"] == 1).sum()
            )

            with st.expander(
                f"Analysis Batch {len(history) - index + 1} "
                f"| {len(batch)} transactions "
                f"| {fraud_count} fraud alerts"
            ):

                st.dataframe(
                    batch[
                        [
                            "Fraud_Probability",
                            "Prediction",
                            "Risk_Level"
                        ]
                    ],
                    use_container_width=True
                )

    else:

        st.info(
            "No transaction history available. "
            "Analyze a CSV from the Dashboard first."
        )
