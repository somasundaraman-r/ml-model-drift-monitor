import numpy as np
import pandas as pd

from scipy.stats import ks_2samp


def calculate_psi(reference, current, bins=10):
    """Calculate PSI using quantile bins derived from the reference sample."""
    reference = pd.Series(reference).dropna().astype(float).to_numpy()
    current = pd.Series(current).dropna().astype(float).to_numpy()

    if len(reference) == 0 or len(current) == 0:
        raise ValueError("Reference and current data must not be empty.")
    if bins < 2:
        raise ValueError("bins must be at least 2.")

    # A constant reference sample needs an explicit two-bin comparison.
    if np.unique(reference).size < 2:
        value = reference[0]
        ref_dist = np.array([1.0, 0.0])
        current_dist = np.array([
            np.mean(current == value),
            np.mean(current != value),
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

    return float(
        np.sum(
            (current_dist - ref_dist)
            * np.log(current_dist / ref_dist)
        )
    )


def compare_features(
    reference_df,
    current_df,
    psi_threshold=0.2,
    alpha=0.05,
    target_column="target",
):
    """
    Compare common numeric feature distributions using PSI and two-sample KS.

    A feature is flagged when PSI >= psi_threshold or KS p-value < alpha.
    KS p-values are unadjusted; treat them as screening signals when many
    features are tested.
    """
    if psi_threshold < 0:
        raise ValueError("psi_threshold must be non-negative.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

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
        if reference.empty or current.empty:
            continue

        psi = calculate_psi(reference, current)
        ks_result = ks_2samp(reference, current)
        results.append(
            {
                "feature": feature,
                "psi": round(psi, 6),
                "ks_statistic": round(float(ks_result.statistic), 6),
                "ks_p_value": round(float(ks_result.pvalue), 6),
                "drift_detected": bool(
                    psi >= psi_threshold or ks_result.pvalue < alpha
                ),
            }
        )

    if not results:
        raise ValueError("No valid numeric feature data to compare.")

    return (
        pd.DataFrame(results)
        .sort_values("psi", ascending=False)
        .reset_index(drop=True)
    )


def summarize_drift(results):
    """Return a summary of feature-level drift flags."""
    total_features = len(results)
    drifted_features = int(results["drift_detected"].sum())
    return {
        "total_features": total_features,
        "drifted_features": drifted_features,
        "stable_features": total_features - drifted_features,
        "drift_percentage": round(
            drifted_features / total_features * 100, 2
        ) if total_features else 0.0,
        "overall_drift_detected": drifted_features > 0,
    }
