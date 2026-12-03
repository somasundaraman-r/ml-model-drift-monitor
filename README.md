# ML Model Drift Monitor

A Python and Streamlit project that compares reference and incoming datasets, flags changes in numerical feature distributions, and reports prediction-distribution and holdout-performance metrics.

The repository uses a Random Forest classifier trained on the Breast Cancer Wisconsin dataset supplied by scikit-learn. It is a monitoring demonstration using static batches, not a live production monitoring service.

## Features

- Random Forest baseline classifier
- Feature-level Population Stability Index (PSI)
- Two-sample Kolmogorov-Smirnov (KS) tests
- Prediction-distribution comparison
- Performance metrics when incoming labels are available
- Streamlit dashboard with an illustrative drift scenario
- Pytest coverage for PSI and feature comparison behaviour

## Dataset and model

The project uses 569 observations and 30 numerical predictors from scikit-learn's Breast Cancer Wisconsin dataset. The baseline model uses a stratified 80/20 train-test split. The training script saves the training partition as reference data and the labelled holdout partition as incoming data.

The positive class for precision, recall and F1 reporting is malignant (class 0). The data is used for software and statistical experimentation only. It must not be used for clinical diagnosis or medical decisions.

## Detection approach

### Population Stability Index

PSI compares the proportion of observations in bins derived from reference-data quantiles. The default alert threshold is 0.20. Thresholds are practical heuristics and should be calibrated for the application and data volume.

### Kolmogorov-Smirnov test

The two-sample KS test compares the empirical distributions of each common numerical feature. The default significance level is 0.05.

A feature is flagged when PSI reaches its configured threshold or the KS p-value is below its configured significance level. KS p-values are not adjusted for multiple comparisons; when many features are tested, false-positive alerts may increase.

### Prediction and performance monitoring

Prediction-distribution PSI is calculated separately from feature-level drift. Accuracy, precision, recall, F1-score and ROC-AUC are calculated only when incoming ground-truth labels are available. Feature drift alone does not establish that model performance has degraded.

## Project structure

```text
app/       Streamlit dashboard
data/      Reference data, incoming data and metric outputs
models/    Saved baseline model
src/       Model training, monitoring and drift calculations
tests/     Automated tests
```

## Setup

Python 3.10 or later is recommended.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train the baseline model

Run from the repository root:

```powershell
python -m src.model_monitor
```

This creates the model and the reference and incoming CSV files under `models/` and `data/`.

## Run monitoring

```powershell
python -c "from src.model_monitor import monitor_model; print(monitor_model())"
```

## Launch the dashboard

```powershell
streamlit run app/streamlit_app.py
```

## Run tests

```powershell
python -m pytest -q
```

The test suite covers identical and shifted distributions, constant-valued features, feature comparison, target-column exclusion, drift summaries and empty-input handling. Run the command above in the target environment to confirm the current result; test status should not be inferred from the presence of test files.

## Limitations

- Incoming data is a static labelled holdout, not a continuously arriving production stream.
- The holdout originates from the same dataset and split process as the reference data.
- KS p-values are unadjusted for multiple comparisons.
- PSI and KS are distribution-change indicators, not proof of model failure.
- Simulated drift is illustrative and does not represent every real-world shift.
- Automated retraining, deployment and alert delivery are outside the current scope.
