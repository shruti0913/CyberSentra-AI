
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="CyberSentra AI | Security Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "cybersentra_model.joblib"
TEST_DATA_PATH = BASE_DIR / "data" / "raw" / "UNSW_NB15_testing-set.csv"

REPORTS_DIR = BASE_DIR / "reports"
SHAP_IMAGE_PATH = REPORTS_DIR / "shap_summary.png"
CONFUSION_IMAGE_PATH = REPORTS_DIR / "confusion_matrix.png"
FEATURE_IMPORTANCE_PATH = REPORTS_DIR / "shap_feature_importance.csv"

# ---------------------------------------------------------
# 2. PREMIUM BLACK + RED + NEON GREEN THEME
# ---------------------------------------------------------

st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

:root {
    --background: #070809;
    --surface: #101214;
    --surface2: #15191b;
    --red: #ef4052;
    --green: #70e99b;
    --text: #f4f5f6;
    --muted: #92999d;
}

.stApp {
    background:
        radial-gradient(circle at 80% 5%, rgba(239,64,82,0.10), transparent 28%),
        radial-gradient(circle at 10% 70%, rgba(112,233,155,0.05), transparent 25%),
        var(--background);
    color: var(--text);
    font-family: 'Inter', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

section[data-testid="stSidebar"] {
    background: #0c0e10;
    border-right: 1px solid #25292c;
}

section[data-testid="stSidebar"] * {
    color: #e8e9ea;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

h1, h2, h3 {
    color: #f5f5f5 !important;
    font-family: 'Inter', sans-serif !important;
}

p, label, span {
    font-family: 'Inter', sans-serif;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #15191b, #0d1012);
    border: 1px solid #292e31;
    padding: 22px;
    border-radius: 15px;
    box-shadow: 0 8px 30px rgba(0,0,0,0.20);
}

div[data-testid="stMetricLabel"] {
    color: #a6afb2;
}

div[data-testid="stMetricValue"] {
    color: #70e99b;
    font-weight: 800;
}

.stButton > button {
    background: linear-gradient(100deg, #ef4052, #a91f35);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 0.65rem 1.2rem;
    font-weight: 700;
}

.stButton > button:hover {
    background: #ff5366;
    color: white;
    border: none;
}

div[data-baseweb="select"] > div {
    background: #15191b;
    border-color: #33393d;
    color: white;
}

.stDownloadButton > button {
    background: #15191b;
    color: #70e99b;
    border: 1px solid #70e99b;
    border-radius: 8px;
}

hr {
    border-color: #292e31;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #292e31;
    border-radius: 12px;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(120deg, #17191c, #0d1012 65%, #211014);
    border: 1px solid #343034;
    border-radius: 22px;
    padding: 38px;
    margin-bottom: 25px;
    min-height: 235px;
}

.hero:after {
    content: "";
    position: absolute;
    width: 210px;
    height: 210px;
    right: 8%;
    top: 10px;
    border: 1px solid rgba(239,64,82,0.55);
    border-radius: 50%;
    box-shadow:
        0 0 25px rgba(239,64,82,0.15),
        inset 0 0 25px rgba(239,64,82,0.12);
    animation: rotate-globe 12s linear infinite;
}

.hero:before {
    content: "";
    position: absolute;
    width: 150px;
    height: 210px;
    right: calc(8% + 30px);
    top: 10px;
    border: 1px solid rgba(112,233,155,0.35);
    border-radius: 50%;
    transform: rotate(45deg);
    animation: pulse-globe 4s ease-in-out infinite;
}

@keyframes rotate-globe {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
}

@keyframes pulse-globe {
    0%, 100% { opacity: 0.35; }
    50% { opacity: 1; }
}

.eyebrow {
    color: #70e99b;
    letter-spacing: 3px;
    font-size: 11px;
    font-weight: 800;
    margin-bottom: 15px;
}

.hero-title {
    font-size: clamp(30px, 4vw, 48px);
    line-height: 1.1;
    font-weight: 900;
    color: #ffffff;
    margin: 0;
}

.hero-title span {
    color: #ef4052;
}

.hero-subtitle {
    color: #aab0b3;
    font-size: 14px;
    margin-top: 15px;
    max-width: 560px;
}

.section-label {
    color: #70e99b;
    font-size: 11px;
    letter-spacing: 2px;
    font-weight: 800;
    margin-bottom: 8px;
}

.panel {
    background: #111517;
    border: 1px solid #292e31;
    border-radius: 15px;
    padding: 22px;
    margin-bottom: 15px;
}

.status-dot {
    display: inline-block;
    height: 8px;
    width: 8px;
    border-radius: 50%;
    background: #70e99b;
    box-shadow: 0 0 10px #70e99b;
    margin-right: 8px;
}

.small-muted {
    color: #92999d;
    font-size: 12px;
}

</style>
""")

# ---------------------------------------------------------
# 3. LOAD MODEL AND TEST DATA
# ---------------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_test_data():
    if not TEST_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {TEST_DATA_PATH}"
        )
    return pd.read_csv(TEST_DATA_PATH)


try:
    model = load_model()
    test_df = load_test_data()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.info(
        "Check that the model is inside models/ and the test CSV "
        "is inside data/raw/."
    )
    st.stop()


# ---------------------------------------------------------
# 4. PREPARE FEATURES AND TARGET
# ---------------------------------------------------------

TARGET_COLUMN = "label"

if TARGET_COLUMN not in test_df.columns:
    st.error("The test dataset does not contain the 'label' column.")
    st.stop()

DROP_COLUMNS = [
    "label",
    "attack_cat",
    "id"
]

X_test = test_df.drop(
    columns=DROP_COLUMNS,
    errors="ignore"
)

y_test = test_df[TARGET_COLUMN].astype(int)


# Match the input columns expected by the saved model pipeline.
expected_columns = getattr(model, "feature_names_in_", None)

if expected_columns is not None:
    expected_columns = list(expected_columns)

    missing_columns = [
        col for col in expected_columns
        if col not in X_test.columns
    ]

    if missing_columns:
        st.error(
            "Some model input columns are missing from the test dataset: "
            + ", ".join(missing_columns[:15])
        )
        st.stop()

    X_test = X_test[expected_columns]


# ---------------------------------------------------------
# 5. MODEL PREDICTIONS AND METRICS
# ---------------------------------------------------------

@st.cache_data
def get_predictions(_model, X, y):
    predictions = _model.predict(X)
    return np.asarray(predictions).astype(int)


try:
    y_pred = get_predictions(model, X_test, y_test)

except Exception as error:
    st.error(f"Model prediction failed: {error}")
    st.info(
        "The saved model must accept the raw test features used during training."
    )
    st.stop()


accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

total_records = len(test_df)
attack_records = int((y_test == 1).sum())
normal_records = int((y_test == 0).sum())

# ---------------------------------------------------------
# 6. SIDEBAR
# ---------------------------------------------------------

with st.sidebar:
    st.html("""
    <div style="padding: 15px 5px 25px 5px;">
        <div style="font-size:25px;font-weight:900;color:white;">
            CYBER<span style="color:#ef4052;">SENTRA</span>
        </div>
        <div style="font-size:10px;letter-spacing:3px;color:#70e99b;">
            AI SECURITY INTELLIGENCE
        </div>
    </div>
    """)

    st.markdown("---")

    st.markdown(
        "<p style='font-size:11px;letter-spacing:2px;color:#70e99b;font-weight:800;'>"
        "MAIN MENU</p>",
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Traffic Prediction",
            "Model Explainability",
            "Model Evaluation"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown(
        """
        <div style="font-size:12px;color:#92999d;line-height:2;">
            <span style="color:#70e99b;">●</span> System Status: Active<br>
            <span style="color:#70e99b;">●</span> ML Engine: Loaded<br>
            <span style="color:#70e99b;">●</span> Dataset: UNSW-NB15
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.caption("CYBERSENTRA AI • PROJECT")

# ---------------------------------------------------------
# 7. DASHBOARD
# ---------------------------------------------------------

if page == "Dashboard":

    st.html("""
    <div class="hero">
        <div class="eyebrow">AI-POWERED NETWORK DEFENSE</div>
        <h1 class="hero-title">
            CYBER<span>SENTRA</span> AI
        </h1>
        <div class="hero-subtitle">
            Intelligent Network Intrusion Detection System.
            Detect suspicious traffic, analyze attack patterns,
            and understand model decisions.
        </div>
    </div>
    """)

    st.html("""
    <div class="section-label">SYSTEM OVERVIEW</div>
    """)

    st.subheader("Security Analytics")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Model Accuracy",
            f"{accuracy * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Test Records",
            f"{total_records:,}"
        )

    with col3:
        st.metric(
            "Attack Recall",
            f"{recall * 100:.2f}%"
        )

    with col4:
        st.metric(
            "F1 Score",
            f"{f1 * 100:.2f}%"
        )

    st.markdown("---")

    left, right = st.columns([1.15, 0.85])

    with left:
        st.subheader("Traffic Distribution")

        distribution = pd.DataFrame({
            "Traffic Type": ["Normal Traffic", "Attack Traffic"],
            "Records": [normal_records, attack_records]
        })

        fig, ax = plt.subplots(figsize=(7, 4))
        fig.patch.set_facecolor("#111517")
        ax.set_facecolor("#111517")

        bars = ax.bar(
            distribution["Traffic Type"],
            distribution["Records"],
            color=["#70e99b", "#ef4052"],
            width=0.55
        )

        ax.set_ylabel("Number of Records", color="white")
        ax.tick_params(colors="white")
        ax.spines["bottom"].set_color("#555555")
        ax.spines["left"].set_color("#555555")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{int(bar.get_height()):,}",
                ha="center",
                va="bottom",
                color="white",
                fontsize=10
            )

        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Project Information")

        st.html("""
        <div class="panel">
            <p class="section-label">MACHINE LEARNING MODEL</p>
            <h3 style="margin:0;color:#fff;">Random Forest</h3>
            <p class="small-muted">Binary classification</p>
            <hr style="border-color:#292e31;">
            <p class="section-label">DATASET</p>
            <h3 style="margin:0;color:#fff;">UNSW-NB15</h3>
            <p class="small-muted">Network traffic dataset</p>
            <hr style="border-color:#292e31;">
            <p class="section-label">EXPLAINABLE AI</p>
            <h3 style="margin:0;color:#70e99b;">SHAP</h3>
            <p class="small-muted">Feature contribution analysis</p>
        </div>
        """)

    st.markdown("---")
    st.subheader("Detection Summary")

    summary_col1, summary_col2 = st.columns(2)

    with summary_col1:
        st.metric("Normal Records", f"{normal_records:,}")

    with summary_col2:
        st.metric("Attack Records", f"{attack_records:,}")

# ---------------------------------------------------------
# 8. TRAFFIC PREDICTION
# ---------------------------------------------------------

elif page == "Traffic Prediction":

    st.html("""
    <div class="section-label">LIVE MODEL ANALYSIS</div>
    """)

    st.title("Traffic Prediction")
    st.write(
        "Select a network traffic record to view the model's prediction."
    )

    record_number = st.number_input(
        "Select Test Record Number",
        min_value=1,
        max_value=len(X_test),
        value=1,
        step=1
    )

    record_index = int(record_number) - 1
    selected_record = X_test.iloc[[record_index]]

    st.markdown("---")

    prediction = int(y_pred[record_index])

    if hasattr(model, "predict_proba"):
        try:
            probabilities = model.predict_proba(selected_record)[0]
            classes = list(model.classes_)

            if 1 in classes:
                attack_probability = float(
                    probabilities[classes.index(1)]
                )
            else:
                attack_probability = 0.0

        except Exception:
            attack_probability = None
    else:
        attack_probability = None

    result_col1, result_col2 = st.columns([1, 1])

    with result_col1:
        if prediction == 1:
            st.error("⚠️ ATTACK TRAFFIC DETECTED")
            st.markdown(
                "The model has classified this network record as suspicious."
            )
        else:
            st.success("✓ NORMAL TRAFFIC")
            st.markdown(
                "The model has classified this network record as normal."
            )

    with result_col2:
        if attack_probability is not None:
            st.metric(
                "Attack Probability",
                f"{attack_probability * 100:.2f}%"
            )
            st.progress(attack_probability)
        else:
            st.info("Probability output is not available for this model.")

    st.markdown("---")
    st.subheader("Selected Traffic Features")
    st.dataframe(
        selected_record.T.rename(columns={record_index: "Value"}),
        use_container_width=True
    )

    st.caption(
        f"Actual dataset label: {'Attack' if int(y_test.iloc[record_index]) == 1 else 'Normal'}"
    )

# ---------------------------------------------------------
# 9. MODEL EXPLAINABILITY
# ---------------------------------------------------------

elif page == "Model Explainability":

    st.html("""
    <div class="section-label">TRANSPARENT AI</div>
    """)

    st.title("Model Explainability")

    st.write(
        "Understand which network traffic features influence "
        "the model's predictions using SHAP-based analysis."
    )

    st.markdown("---")

    if SHAP_IMAGE_PATH.exists():
        st.subheader("SHAP Summary Plot")
        st.image(
            str(SHAP_IMAGE_PATH),
            use_container_width=True
        )
    else:
        st.warning(
            "SHAP summary image not found in the reports folder."
        )

    st.markdown("---")

    if FEATURE_IMPORTANCE_PATH.exists():
        st.subheader("Feature Importance")

        importance_df = pd.read_csv(FEATURE_IMPORTANCE_PATH)

        st.dataframe(
            importance_df,
            use_container_width=True
        )

        st.download_button(
            "Download Feature Importance CSV",
            data=importance_df.to_csv(index=False).encode("utf-8"),
            file_name="shap_feature_importance.csv",
            mime="text/csv"
        )
    else:
        st.warning(
            "Feature importance CSV not found in the reports folder."
        )

# ---------------------------------------------------------
# 10. MODEL EVALUATION
# ---------------------------------------------------------

elif page == "Model Evaluation":

    st.html("""
    <div class="section-label">PERFORMANCE MONITORING</div>
    """)

    st.title("Model Evaluation")

    st.write(
        "Evaluate the Random Forest model using standard classification metrics."
    )

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    metric2.metric("Precision", f"{precision * 100:.2f}%")
    metric3.metric("Recall", f"{recall * 100:.2f}%")
    metric4.metric("F1 Score", f"{f1 * 100:.2f}%")

    st.markdown("---")

    left, right = st.columns(2)

    with left:
        st.subheader("Confusion Matrix")

        if CONFUSION_IMAGE_PATH.exists():
            st.image(
                str(CONFUSION_IMAGE_PATH),
                use_container_width=True
            )
        else:
            cm = confusion_matrix(y_test, y_pred)

            fig, ax = plt.subplots(figsize=(5, 4))
            fig.patch.set_facecolor("#111517")
            ax.set_facecolor("#111517")

            image = ax.imshow(cm, cmap="Reds")

            ax.set_title(
                "Confusion Matrix",
                color="white"
            )
            ax.set_xlabel("Predicted Label", color="white")
            ax.set_ylabel("Actual Label", color="white")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Normal", "Attack"], color="white")
            ax.set_yticklabels(["Normal", "Attack"], color="white")

            for i in range(2):
                for j in range(2):
                    ax.text(
                        j,
                        i,
                        str(cm[i, j]),
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=12
                    )

            st.pyplot(fig)
            plt.close(fig)

    with right:
        st.subheader("Classification Report")

        report = classification_report(
            y_test,
            y_pred,
            target_names=["Normal", "Attack"],
            output_dict=True,
            zero_division=0
        )

        report_df = pd.DataFrame(report).transpose()

        st.dataframe(
            report_df.round(4),
            use_container_width=True
        )

    st.markdown("---")

    st.subheader("Download Evaluation Report")

    report_csv = report_df.to_csv().encode("utf-8")

    st.download_button(
        "Download Classification Report",
        data=report_csv,
        file_name="cybersentra_evaluation_report.csv",
        mime="text/csv"
    )

    prediction_df = pd.DataFrame({
        "Actual": y_test,
        "Predicted": y_pred
    })

    st.download_button(
        "Download Prediction Results",
        data=prediction_df.to_csv(index=False).encode("utf-8"),
        file_name="cybersentra_predictions.csv",
        mime="text/csv"
    )

# ---------------------------------------------------------
# 11. FOOTER
# ---------------------------------------------------------

st.markdown("---")

st.html("""
<div style="
    text-align:center;
    padding:15px;
    color:#92999d;
    font-size:11px;
    letter-spacing:1px;
">
    <span style="color:#ef4052;font-weight:800;">CYBERSENTRA AI</span>
    &nbsp; | &nbsp; AI-POWERED NETWORK INTRUSION DETECTION
    <br><br>
    <span style="color:#70e99b;">SECURE NETWORKS. SMARTER DEFENSE.</span>
</div>
""")
