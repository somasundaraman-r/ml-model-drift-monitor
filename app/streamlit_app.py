
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from src.drift_detector import compare_features, summarize_drift


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

TARGET_COLUMN = "target"


st.set_page_config(
    page_title="ML Model Drift Monitor",
    page_icon="📊",
    layout="wide"
)

st.title("ML Model Drift Monitor")
st.caption(
    "Monitor feature drift, prediction drift and model performance"
)


# Load saved artifacts
@st.cache_resource
def load_model():
    return joblib.load(MODEL_DIR / "baseline_model.joblib")


@st.cache_data
def load_datasets():
    reference = pd.read_csv(DATA_DIR / "reference_data.csv")
    incoming = pd.read_csv(DATA_DIR / "incoming_data.csv")
    return reference, incoming


model = load_model()
reference, original_incoming = load_datasets()


# Sidebar controls
st.sidebar.header("Monitoring Configuration")

psi_threshold = st.sidebar.slider(
    "PSI alert threshold",
    min_value=0.05,
    max_value=0.50,
    value=0.20,
    step=0.05
)

ks_alpha = st.sidebar.slider(
    "KS significance level",
    min_value=0.01,
    max_value=0.10,
    value=0.05,
    step=0.01
)

scenario = st.sidebar.selectbox(
    "Incoming data scenario",
    [
        "Original holdout",
        "Simulated feature drift"
    ]
)


# Select incoming dataset scenario
incoming = original_incoming.copy()

if scenario == "Simulated feature drift":
    shifted_features = [
        "mean radius",
        "mean texture",
        "worst concave points"
    ]

    for feature in shifted_features:
        if feature in incoming.columns:
            reference_std = reference[feature].std()
            incoming[feature] = (
                incoming[feature] + 2 * reference_std
            )


X_reference = reference.copy()
X_incoming = incoming.drop(columns=[TARGET_COLUMN])
y_incoming = incoming[TARGET_COLUMN]


# Feature drift monitoring
drift_results = compare_features(
    X_reference,
    X_incoming,
    psi_threshold=psi_threshold,
    alpha=ks_alpha
)

drift_summary = summarize_drift(drift_results)


# Prediction monitoring
reference_predictions = model.predict(X_reference)
incoming_predictions = model.predict(X_incoming)

labels = model.classes_
epsilon = 1e-6

reference_distribution = np.array([
    np.mean(reference_predictions == label)
    for label in labels
])

incoming_distribution = np.array([
    np.mean(incoming_predictions == label)
    for label in labels
])

reference_safe = np.clip(reference_distribution, epsilon, None)
incoming_safe = np.clip(incoming_distribution, epsilon, None)

prediction_psi = float(np.sum(
    (incoming_safe - reference_safe)
    * np.log(incoming_safe / reference_safe)
))

prediction_drift = prediction_psi >= psi_threshold


# Model performance monitoring
probabilities = model.predict_proba(X_incoming)[:, 0]

performance = {
    "Accuracy": accuracy_score(y_incoming, incoming_predictions),
    "Precision": precision_score(
        y_incoming, incoming_predictions, pos_label=0
    ),
    "Recall": recall_score(
        y_incoming, incoming_predictions, pos_label=0
    ),
    "F1-score": f1_score(
        y_incoming, incoming_predictions, pos_label=0
    ),
    "ROC-AUC": roc_auc_score(
        (y_incoming == 0).astype(int),
        probabilities
    )
}


# Dashboard overview
st.subheader("Monitoring Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Features monitored",
    drift_summary["total_features"]
)

col2.metric(
    "Drifted features",
    drift_summary["drifted_features"]
)

col3.metric(
    "Feature drift",
    f'{drift_summary["drift_percentage"]}%'
)

col4.metric(
    "Prediction PSI",
    f"{prediction_psi:.4f}"
)


# Alerts
st.subheader("Monitoring Alerts")

if drift_summary["overall_drift_detected"]:
    st.warning(
        f'{drift_summary["drifted_features"]} feature(s) '
        "triggered a drift alert."
    )
else:
    st.success("No feature drift alerts detected.")

if prediction_drift:
    st.warning("Prediction distribution drift detected.")
else:
    st.success("No prediction distribution drift detected.")


# Feature drift results
st.subheader("Feature Drift Analysis")

st.caption(
    "A feature is flagged when PSI reaches the configured threshold "
    "or the KS p-value falls below the configured significance level."
)

display_results = drift_results.copy()

display_results["drift_detected"] = display_results[
    "drift_detected"
].map({
    True: "Drift detected",
    False: "Stable"
})

st.dataframe(
    display_results,
    use_container_width=True,
    hide_index=True
)

st.download_button(
    "Download feature drift report",
    data=drift_results.to_csv(index=False).encode("utf-8"),
    file_name="feature_drift_report.csv",
    mime="text/csv"
)


# Feature PSI chart
st.subheader("Feature PSI Comparison")

chart_data = drift_results.set_index("feature")[["psi"]]
st.bar_chart(chart_data)


# Prediction distributions
st.subheader("Prediction Distribution")

prediction_comparison = pd.DataFrame({
    "Reference": reference_distribution * 100,
    "Incoming": incoming_distribution * 100
}, index=[str(int(label)) for label in labels])

prediction_comparison.index.name = "Predicted class"

st.bar_chart(prediction_comparison)

st.metric(
    "Prediction PSI",
    f"{prediction_psi:.6f}",
    help="PSI compares the reference and incoming prediction proportions."
)


# Model performance
st.subheader("Incoming Model Performance")

metric_columns = st.columns(5)

for column, (metric_name, metric_value) in zip(
    metric_columns,
    performance.items()
):
    column.metric(metric_name, f"{metric_value:.4f}")


# Dataset information
with st.expander("Dataset and model information"):
    st.write(f"Reference rows: {len(reference)}")
    st.write(f"Incoming rows: {len(incoming)}")
    st.write(f"Features: {len(X_reference.columns)}")
    st.write(f"Scenario: {scenario}")

    st.write(
        "Dataset: Breast Cancer Wisconsin dataset "
        "from scikit-learn."
    )

    st.caption(
        "Educational monitoring demonstration only. "
        "Not intended for clinical diagnosis or medical decisions."
    )
