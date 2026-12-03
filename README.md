
# ML Model Drift Monitor

An interactive machine learning monitoring application that detects changes in incoming data distributions, tracks prediction drift, and evaluates model performance.

Built using Python, Scikit-learn, Pandas, SciPy and Streamlit.

## Project Overview

Machine learning models can experience changes in incoming data after deployment. These changes may affect model predictions and eventually impact performance.

This project demonstrates a monitoring workflow that compares reference data against incoming data using statistical drift detection techniques.

## Key Features

- Baseline Random Forest classification model
- Feature distribution monitoring using Population Stability Index (PSI)
- Statistical comparison using Kolmogorov-Smirnov (KS) tests
- Prediction distribution monitoring
- Model performance evaluation
- Configurable PSI and KS alert thresholds
- Simulated feature drift scenarios
- Interactive Streamlit dashboard
- Automated tests using Pytest
- CSV export of feature drift results

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- SciPy
- Streamlit
- Matplotlib
- Seaborn
- Joblib
- Pytest

## Dataset

The project uses the Breast Cancer Wisconsin dataset available through Scikit-learn.

Dataset characteristics:

- 569 observations
- 30 numerical features
- 2 classification classes: malignant and benign

The dataset is used strictly for machine learning experimentation and monitoring demonstrations. This project is not intended for clinical diagnosis or medical decision-making.

## Model Training

A Random Forest classifier is trained using a stratified 80:20 train-test split.

The reference dataset contains 455 training observations, while the incoming holdout dataset contains 114 observations.

Baseline evaluation results:

| Metric | Result |
|---|---:|
| Accuracy | 93.86% |
| Precision | 90.70% |
| Recall | 92.86% |
| F1-score | 91.76% |
| ROC-AUC | 99.40% |

Precision, recall and F1-score use malignant as the positive class.

## Drift Detection Methods

### 1. Population Stability Index (PSI)

PSI measures changes in feature distributions between reference and incoming datasets.

The implementation uses quantile-based bins derived from reference data.

Default interpretation:

- PSI below 0.10: generally considered low change
- PSI from 0.10 to below 0.20: moderate change
- PSI of 0.20 or higher: alert threshold

These are configurable monitoring heuristics, not universal statistical rules.

### 2. Kolmogorov-Smirnov Test

The two-sample KS test compares the empirical distributions of reference and incoming numerical features.

The default significance level is 0.05.

A feature is flagged when:

- PSI reaches the configured threshold, OR
- KS p-value falls below the configured significance level.

KS p-values are unadjusted across features. Multiple comparisons can increase false-positive alerts, so results should be interpreted as screening signals.

## Prediction and Performance Monitoring

The application compares prediction distributions between reference and incoming datasets using PSI.

When actual incoming labels are available, it also calculates:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

Feature drift, prediction drift and model performance degradation are monitored separately. Feature drift does not necessarily imply prediction drift or reduced model performance.

## Simulated Drift

The dashboard provides two scenarios:

1. Original holdout: monitors the original incoming dataset.
2. Simulated feature drift: artificially shifts selected feature values to demonstrate how the monitoring system responds.

The simulation is intended to validate alert behaviour, not represent a real production data incident.

## Project Structure

```text
ml-model-drift-monitor/
|
|-- app/
|   |-- streamlit_app.py
|
|-- data/
|   |-- reference_data.csv
|   |-- incoming_data.csv
|   |-- baseline_metrics.json
|   |-- monitoring_metrics.json
|
|-- models/
|   |-- baseline_model.joblib
|
|-- reports/
|
|-- src/
|   |-- __init__.py
|   |-- model_monitor.py
|   |-- drift_detector.py
|
|-- tests/
|   |-- test_drift_detector.py
|
|-- requirements.txt
|-- README.md
|-- .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/somasundaraman-r/ml-model-drift-monitor.git

cd ml-model-drift-monitor
```

Create and activate a virtual environment:

Windows:

```powershell
python -m venv venv
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

Start the Streamlit dashboard from the project root:

```bash
python -m streamlit run app/streamlit_app.py
```

## Train the Baseline Model

To regenerate the model and datasets:

```bash
python -m src.model_monitor
```

## Run Prediction Monitoring

```bash
python -c "from src.model_monitor import monitor_model; print(monitor_model())"
```

## Run Automated Tests

```bash
python -m pytest tests/ -v
```

## Testing Results

The current automated test suite contains 8 tests covering:

- Identical distributions
- Shifted distributions
- Constant features
- Constant features with distribution changes
- Feature comparison
- Target column exclusion
- Drift summary calculations
- Empty input validation

All 8 tests passed during local validation.

## Limitations

- Demonstration uses a static benchmark dataset rather than a live production data stream.
- Monitoring is performed on manually supplied incoming batches.
- Prediction performance evaluation requires actual labels.
- KS p-values are not adjusted for multiple comparisons.
- Simulated drift does not represent every real-world distribution change.
- No automated model retraining or production deployment is implemented.

## Author

Somasundaraman R

GitHub: https://github.com/somasundaraman-r