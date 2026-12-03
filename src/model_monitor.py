import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.drift_detector import compare_features, summarize_drift


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
TARGET_COLUMN = "target"


def train_baseline():
    """Train a baseline classifier and save reference/holdout datasets."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_breast_cancer()
    X = pd.DataFrame(dataset.data, columns=dataset.feature_names)
    y = pd.Series(dataset.target, name=TARGET_COLUMN)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, list(model.classes_).index(0)]
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions, pos_label=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, pos_label=0)), 4),
        "f1_score": round(float(f1_score(y_test, predictions, pos_label=0)), 4),
        "roc_auc": round(float(roc_auc_score((y_test == 0).astype(int), probabilities)), 4),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "feature_count": int(X.shape[1]),
        "positive_class": "malignant",
    }

    joblib.dump(model, MODEL_DIR / "baseline_model.joblib")
    X_train.to_csv(DATA_DIR / "reference_data.csv", index=False)

    incoming = X_test.copy()
    incoming[TARGET_COLUMN] = y_test.to_numpy()
    incoming.to_csv(DATA_DIR / "incoming_data.csv", index=False)

    (DATA_DIR / "baseline_metrics.json").write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8",
    )
    return metrics


def monitor_model(psi_threshold=0.20, alpha=0.05):
    """Compare feature and prediction distributions and score holdout performance."""
    model_path = MODEL_DIR / "baseline_model.joblib"
    reference_path = DATA_DIR / "reference_data.csv"
    incoming_path = DATA_DIR / "incoming_data.csv"

    for path in (model_path, reference_path, incoming_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Required artifact not found: {path}. Run train_baseline() first."
            )

    model = joblib.load(model_path)
    reference = pd.read_csv(reference_path)
    incoming = pd.read_csv(incoming_path)

    if TARGET_COLUMN not in incoming.columns:
        raise ValueError(f"Incoming data must contain '{TARGET_COLUMN}'.")

    X_incoming = incoming.drop(columns=[TARGET_COLUMN])
    y_incoming = incoming[TARGET_COLUMN]

    feature_results = compare_features(
        reference,
        X_incoming,
        psi_threshold=psi_threshold,
        alpha=alpha,
        target_column=TARGET_COLUMN,
    )
    feature_summary = summarize_drift(feature_results)

    reference_predictions = model.predict(reference)
    incoming_predictions = model.predict(X_incoming)
    labels = model.classes_

    reference_distribution = np.array([
        np.mean(reference_predictions == label) for label in labels
    ])
    incoming_distribution = np.array([
        np.mean(incoming_predictions == label) for label in labels
    ])

    epsilon = 1e-6
    reference_safe = np.clip(reference_distribution, epsilon, None)
    incoming_safe = np.clip(incoming_distribution, epsilon, None)
    prediction_psi = float(np.sum(
        (incoming_safe - reference_safe)
        * np.log(incoming_safe / reference_safe)
    ))

    positive_index = list(model.classes_).index(0)
    probabilities = model.predict_proba(X_incoming)[:, positive_index]
    performance = {
        "accuracy": round(float(accuracy_score(y_incoming, incoming_predictions)), 4),
        "precision": round(float(precision_score(y_incoming, incoming_predictions, pos_label=0)), 4),
        "recall": round(float(recall_score(y_incoming, incoming_predictions, pos_label=0)), 4),
        "f1_score": round(float(f1_score(y_incoming, incoming_predictions, pos_label=0)), 4),
        "roc_auc": round(float(roc_auc_score((y_incoming == 0).astype(int), probabilities)), 4),
    }

    results = {
        "psi_threshold": psi_threshold,
        "ks_alpha": alpha,
        "feature_drift_summary": feature_summary,
        "feature_drift": feature_results.to_dict(orient="records"),
        "prediction_psi": round(prediction_psi, 6),
        "prediction_drift_detected": bool(prediction_psi >= psi_threshold),
        "reference_prediction_distribution": {
            str(int(label)): round(float(value * 100), 2)
            for label, value in zip(labels, reference_distribution)
        },
        "incoming_prediction_distribution": {
            str(int(label)): round(float(value * 100), 2)
            for label, value in zip(labels, incoming_distribution)
        },
        "incoming_performance": performance,
    }

    (DATA_DIR / "monitoring_metrics.json").write_text(
        json.dumps(results, indent=4),
        encoding="utf-8",
    )
    return results


if __name__ == "__main__":
    metrics = train_baseline()
    print("\nBASELINE MODEL TRAINED")
    for metric, value in metrics.items():
        print(f"{metric}: {value}")
    print("\nRun monitoring with:")
    print('python -c "from src.model_monitor import monitor_model; print(monitor_model())"')
