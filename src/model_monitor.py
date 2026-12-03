
import json
from pathlib import Path

import joblib
import pandas as pd
import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

TARGET_COLUMN = "target"


def train_baseline():
    DATA_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    dataset = load_breast_cancer()

    X = pd.DataFrame(
        dataset.data,
        columns=dataset.feature_names
    )

    y = pd.Series(dataset.target, name=TARGET_COLUMN)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 0]

    metrics = {
        "accuracy": round(accuracy_score(y_test, predictions), 4),
        "precision": round(
            precision_score(y_test, predictions, pos_label=0), 4
        ),
        "recall": round(
            recall_score(y_test, predictions, pos_label=0), 4
        ),
        "f1_score": round(
            f1_score(y_test, predictions, pos_label=0), 4
        ),
        "roc_auc": round(
            roc_auc_score(
                (y_test == 0).astype(int),
                probabilities
            ), 4
        ),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "feature_count": int(X.shape[1]),
        "positive_class": "malignant"
    }

    joblib.dump(model, MODEL_DIR / "baseline_model.joblib")

    X_train.to_csv(DATA_DIR / "reference_data.csv", index=False)

    incoming_data = X_test.copy()
    incoming_data[TARGET_COLUMN] = y_test.values
    incoming_data.to_csv(DATA_DIR / "incoming_data.csv", index=False)

    with open(DATA_DIR / "baseline_metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    return metrics


if __name__ == "__main__":
    results = train_baseline()

    print("\nBASELINE MODEL TRAINED")
    print("-" * 35)

    for metric, value in results.items():
        print(f"{metric}: {value}")

    print("\nModel saved in models/")
    print("Datasets and metrics saved in data/")


def monitor_model():
    model = joblib.load(MODEL_DIR / "baseline_model.joblib")

    reference = pd.read_csv(DATA_DIR / "reference_data.csv")
    incoming = pd.read_csv(DATA_DIR / "incoming_data.csv")

    X_reference = reference
    X_incoming = incoming.drop(columns=[TARGET_COLUMN])
    y_incoming = incoming[TARGET_COLUMN]

    # Generate predictions
    reference_predictions = model.predict(X_reference)
    incoming_predictions = model.predict(X_incoming)

    # Compare prediction distributions using categorical PSI
    labels = model.classes_
    epsilon = 1e-6

    reference_distribution = np.array([
        np.mean(reference_predictions == label) for label in labels
    ])

    incoming_distribution = np.array([
        np.mean(incoming_predictions == label) for label in labels
    ])

    ref_dist = np.clip(reference_distribution, epsilon, None)
    cur_dist = np.clip(incoming_distribution, epsilon, None)

    prediction_psi = float(np.sum(
        (cur_dist - ref_dist) * np.log(cur_dist / ref_dist)
    ))

    reference_distribution = {
        str(int(label)): round(float(value * 100), 2)
        for label, value in zip(labels, reference_distribution)
    }

    incoming_distribution = {
        str(int(label)): round(float(value * 100), 2)
        for label, value in zip(labels, incoming_distribution)
    }

    # Evaluate model performance on incoming labelled data
    probabilities = model.predict_proba(X_incoming)[:, 0]

    performance = {
        "accuracy": round(
            accuracy_score(y_incoming, incoming_predictions), 4
        ),
        "precision": round(
            precision_score(y_incoming, incoming_predictions, pos_label=0), 4
        ),
        "recall": round(
            recall_score(y_incoming, incoming_predictions, pos_label=0), 4
        ),
        "f1_score": round(
            f1_score(y_incoming, incoming_predictions, pos_label=0), 4
        ),
        "roc_auc": round(
            roc_auc_score(
                (y_incoming == 0).astype(int), probabilities
            ), 4
        )
    }

    results = {
        "prediction_psi": round(prediction_psi, 6),
        "prediction_drift_detected": bool(prediction_psi >= 0.2),
        "reference_prediction_distribution": reference_distribution,
        "incoming_prediction_distribution": incoming_distribution,
        "incoming_performance": performance
    }

    with open(DATA_DIR / "monitoring_metrics.json", "w") as file:
        json.dump(results, file, indent=4)

    return results


