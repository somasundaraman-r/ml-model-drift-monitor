
import numpy as np
import pandas as pd
import pytest

from src.drift_detector import (
    calculate_psi,
    compare_features,
    summarize_drift
)


def test_identical_distributions():
    data = np.array([1, 2, 3, 4, 5] * 100)

    psi = calculate_psi(data, data)

    assert psi < 0.001


def test_shifted_distribution():
    rng = np.random.default_rng(42)

    reference = rng.normal(0, 1, 1000)
    current = rng.normal(3, 1, 1000)

    psi = calculate_psi(reference, current)

    assert psi > 0.2


def test_constant_feature():
    reference = np.array([5] * 100)
    current = np.array([5] * 100)

    psi = calculate_psi(reference, current)

    assert psi < 0.001


def test_constant_feature_with_shift():
    reference = np.array([5] * 100)
    current = np.array([6] * 100)

    psi = calculate_psi(reference, current)

    assert psi > 0.2


def test_feature_comparison():
    rng = np.random.default_rng(42)

    reference = pd.DataFrame({
        "feature_a": rng.normal(0, 1, 500),
        "feature_b": rng.normal(0, 1, 500)
    })

    current = pd.DataFrame({
        "feature_a": rng.normal(3, 1, 500),
        "feature_b": rng.normal(0, 1, 500)
    })

    result = compare_features(reference, current)

    assert len(result) == 2
    assert "drift_detected" in result.columns
    assert result["drift_detected"].any()


def test_target_column_is_excluded():
    reference = pd.DataFrame({
        "feature": np.arange(100),
        "target": np.zeros(100)
    })

    current = pd.DataFrame({
        "feature": np.arange(100),
        "target": np.ones(100)
    })

    result = compare_features(reference, current)

    assert "target" not in result["feature"].values


def test_drift_summary():
    results = pd.DataFrame({
        "feature": ["a", "b", "c"],
        "drift_detected": [True, False, True]
    })

    summary = summarize_drift(results)

    assert summary["total_features"] == 3
    assert summary["drifted_features"] == 2
    assert summary["stable_features"] == 1
    assert summary["drift_percentage"] == 66.67


def test_empty_data_raises_error():
    with pytest.raises(ValueError):
        calculate_psi([], [1, 2, 3])
