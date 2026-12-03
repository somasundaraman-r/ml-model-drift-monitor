
import numpy as np
import pandas as pd

from scipy.stats import ks_2samp


def calculate_psi(reference, current, bins=10):
    """
    Calculate Population Stability Index (PSI)
    using reference-based quantile bins.
    """

    reference = pd.Series(reference).dropna().astype(float).to_numpy()
    current = pd.Series(current).dropna().astype(float).to_numpy()

    if len(reference) == 0 or len(current) == 0:
        raise ValueError("Reference and current data must not be empty.")

    if bins < 2:
        raise ValueError("bins must be at least 2.")

    # Handle constant reference features
    if np.unique(reference).size < 2:
        value = reference[0]

        ref_dist = np.array([1.0, 0.0])
        current_dist = np.array([
            np.mean(current == value),
            np.mean(current != value)
        ])

    else:
        quantiles = np.linspace(0, 1, bins + 1)
        edges = np.unique(np.quantile(reference, quantiles))

        edges[0] = -np.inf
        edges[-1] = np.inf

        ref_counts, _ = np.histogram(reference, bins=edges)
        current_counts, _ = np.histogram(current, bins=edges)

        ref_dist = ref_counts / len(reference)
        current_dist = current_counts / len(current)

    epsilon = 1e-6

    ref_dist = np.clip(ref_dist, epsilon, None)
    current_dist = np.clip(current_dist, epsilon, None)

    psi = np.sum(
        (current_dist - ref_dist)
        * np.log(current_dist / ref_dist)
    )

    return float(psi)


def compare_features(
    reference_df,
    current_df,
    psi_threshold=0.2,
    alpha=0.05,
    target_column="target"
):
    """
    Compare numeric feature distributions using PSI and KS tests.

    A feature is flagged if:
    PSI >= psi_threshold OR KS p-value < alpha.
    """

    common_columns = [
        column
        for column in reference_df.columns
        if column in current_df.columns
        and column != target_column
        and pd.api.types.is_numeric_dtype(reference_df[column])
        and pd.api.types.is_numeric_dtype(current_df[column])
    ]

    if not common_columns:
        raise ValueError("No common numeric features available.")

    results = []

    for feature in common_columns:
        reference = reference_df[feature].dropna().astype(float)
        current = current_df[feature].dropna().astype(float)

        if len(reference) == 0 or len(current) == 0:
            continue

        psi = calculate_psi(reference, current)

        ks_result = ks_2samp(reference, current)

        drift_detected = (
            psi >= psi_threshold
            or ks_result.pvalue < alpha
        )

        results.append({
            "feature": feature,
            "psi": round(psi, 6),
            "ks_statistic": round(float(ks_result.statistic), 6),
            "ks_p_value": round(float(ks_result.pvalue), 6),
            "drift_detected": bool(drift_detected)
        })

    if not results:
        raise ValueError("No valid numeric feature data to compare.")

    return (
        pd.DataFrame(results)
        .sort_values("psi", ascending=False)
        .reset_index(drop=True)
    )


def summarize_drift(results):
    """
    Return overall feature drift summary.
    """

    total_features = len(results)
    drifted_features = int(results["drift_detected"].sum())

    return {
        "total_features": total_features,
        "drifted_features": drifted_features,
        "stable_features": total_features - drifted_features,
        "drift_percentage": round(
            drifted_features / total_features * 100, 2
        ) if total_features else 0.0,
        "overall_drift_detected": drifted_features > 0
    }


def monitor_model():
    from src.drift_detector import calculate_psi

    model = joblib.load(MODEL_DIR / "baseline_model.joblib")

    reference = pd.read_csv(DATA_DIR / "reference_data.csv")
    incoming = pd.read_csv(DATA_DIR / "incoming_data.csv")

    X_reference = reference
    X_incoming = incoming.drop(columns=[TARGET_COLUMN])
    y_incoming = incoming[TARGET_COLUMN]

    # Generate predictions for reference and incoming data
    reference_predictions = model.predict(X_reference)
    incoming_predictions = model.predict(X_incoming)

    # Compare prediction distributions
    prediction_psi = calculate_psi(
        reference_predictions,
        incoming_predictions,
        bins=2
    )

    reference_distribution = {
        str(int(label)): round(
            float((reference_predictions == label).mean() * 100), 2
        )
        for label in model.classes_
    }

    incoming_distribution = {
        str(int(label)): round(
            float((incoming_predictions == label).mean() * 100), 2
        )
        for label in model.classes_
    }

    # Evaluate performance using incoming actual labels
    probabilities = model.predict_proba(X_incoming)[:, 0]

    performance = {
        "accuracy": round(
            accuracy_score(y_incoming, incoming_predictions), 4
        ),
        "precision": round(
            precision_score(
                y_incoming, incoming_predictions, pos_label=0
            ), 4
        ),
        "recall": round(
            recall_score(
                y_incoming, incoming_predictions, pos_label=0
            ), 4
        ),
        "f1_score": round(
            f1_score(
                y_incoming, incoming_predictions, pos_label=0
            ), 4
        ),
        "roc_auc": round(
            roc_auc_score(
                (y_incoming == 0).astype(int),
                probabilities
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

