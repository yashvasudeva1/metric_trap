# Model Robustness Checker: Accuracy Trap & R² Comfort Check

A practical evaluation utility for classification and regression predictions, focused on detecting misleading model performance signals.

This project provides a single script, `robustness_checker.py`, that computes core metrics and raises explicit warnings for:

- **Accuracy Trap** in imbalanced binary classification
- **R² Comfort Check** in regression with hidden large-error behavior

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Robustness Checks Explained](#robustness-checks-explained)
- [Metrics Reported](#metrics-reported)
- [Dataset Information](#dataset-information)
- [Troubleshooting](#troubleshooting)
- [References](#references)

## Overview

Many models look “good” on headline metrics while failing in critical ways:

- A classifier can show high **Accuracy** but miss minority positives (poor **Recall/F1**).
- A regressor can show acceptable **R²** while making occasional large mistakes masked by aggregate fit.

The script `robustness_checker.py` addresses this by combining metric reporting with concrete warning rules and readable output tables.

## Project Structure

```
.
├── README.md
├── requirements.txt
├── robustness_checker.py
├── data/
│   ├── adult_preprocessed.csv
│   └── california_housing_preprocessed.csv
├── notebook/
│   └── Accuracy_The_Misleading_Metric.ipynb
└── results/
```

## Installation

### Prerequisites

- Python 3.8+
- pip

### 1) (Optional) Create a virtual environment

**Windows (PowerShell):**

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

## Usage

### Run the script directly

```bash
python robustness_checker.py
```

This runs built-in demo examples for:

- Binary classification (trap-prone imbalance scenario)
- Regression (with occasional large residuals)

### Use as an import in your own project

```python
from robustness_checker import (
	check_classification_robustness,
	check_regression_robustness,
)

# Classification
y_true_cls = [0, 0, 0, 1, 1, 1]
y_pred_cls = [0, 0, 0, 0, 1, 0]
classification_results = check_classification_robustness(
	y_true_cls,
	y_pred_cls,
	model_name="My Binary Classifier",
)

# Regression
y_true_reg = [100, 110, 120, 130, 140]
y_pred_reg = [101, 108, 121, 160, 138]
regression_results = check_regression_robustness(
	y_true_reg,
	y_pred_reg,
	model_name="My Regressor",
)
```

## Robustness Checks Explained

### 1) Classification: Accuracy Trap

The classification checker computes:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

It then applies two warning rules:

1. **Accuracy Trap Alert**
   - Rule: `abs(Accuracy - F1) > 0.15`
   - Interpretation: Accuracy may be inflated by class imbalance while minority performance degrades.

2. **Minority Class Failure**
   - Rule: `Recall < 0.65`
   - Interpretation: Too many actual positives are missed.

The script also prints the confusion matrix so you can manually inspect **False Negatives (FN)**.

### 2) Regression: R² Comfort Check

The regression checker computes:

- R² Score
- MAE
- RMSE

It applies one warning rule:

1. **Outlier Sensitivity Alert**
   - Rule: `(RMSE / MAE) > 1.2`
   - Interpretation: Large occasional errors likely exist; RMSE is disproportionately elevated.

Recommendation: plot residuals when this warning is triggered.

## Metrics Reported

### Classification

| Metric | Why it matters |
|--------|----------------|
| Accuracy | Overall correctness |
| Precision | Reliability of positive predictions |
| Recall | Coverage of actual positives |
| F1-Score | Balance between Precision and Recall |
| Confusion Matrix | Direct count of TP/TN/FP/FN |

> For imbalanced data, **Recall** and **F1-Score** are usually more informative than Accuracy alone.

### Regression

| Metric | Why it matters |
|--------|----------------|
| R² Score | Proportion of variance explained |
| MAE | Typical absolute error magnitude |
| RMSE | Error metric that penalizes large misses |

## Dataset Information

Current workspace data files:

- `data/adult_preprocessed.csv` (classification-oriented)
- `data/california_housing_preprocessed.csv` (regression-oriented)

You can load these datasets in your own driver script/notebook and pass the final `y_true` and `y_pred` vectors into:

- `check_classification_robustness(...)`
- `check_regression_robustness(...)`

## Troubleshooting

### 1) `ModuleNotFoundError: No module named 'imblearn'`

```bash
pip install imbalanced-learn
```

The checker already has a fallback to `sklearn.metrics.classification_report` if `imblearn` is unavailable.

### 2) `ModuleNotFoundError: No module named 'tabulate'`

```bash
pip install tabulate
```

### 3) Shape mismatch errors for `y_true` / `y_pred`

Ensure both arrays have the same length and represent one prediction per target label.

### 4) Binary classification label issues

The classification checker expects **exactly two classes** for the trap thresholds.

## References

- scikit-learn documentation: https://scikit-learn.org/
- imbalanced-learn documentation: https://imbalanced-learn.org/
