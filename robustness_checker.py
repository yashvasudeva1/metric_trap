import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from tabulate import tabulate

try:
    from imblearn.metrics import classification_report_imbalanced

    IMBLEARN_AVAILABLE = True
except Exception:
    IMBLEARN_AVAILABLE = False


def _to_1d_array(values, name="array"):
    if isinstance(values, (pd.Series, pd.Index)):
        arr = values.to_numpy()
    elif isinstance(values, pd.DataFrame):
        if values.shape[1] != 1:
            raise ValueError(f"{name} must be 1D, but DataFrame has shape {values.shape}.")
        arr = values.iloc[:, 0].to_numpy()
    else:
        arr = np.asarray(values)

    if arr.ndim != 1:
        arr = np.ravel(arr)

    if arr.size == 0:
        raise ValueError(f"{name} cannot be empty.")

    return arr


def _validate_pair(y_true, y_pred):
    y_true_arr = _to_1d_array(y_true, name="y_true")
    y_pred_arr = _to_1d_array(y_pred, name="y_pred")

    if y_true_arr.shape[0] != y_pred_arr.shape[0]:
        raise ValueError(
            f"y_true and y_pred must have same length. Got {len(y_true_arr)} and {len(y_pred_arr)}."
        )

    return y_true_arr, y_pred_arr


def _pick_positive_label(y_true, y_pred):
    labels = np.unique(np.concatenate([y_true, y_pred]))
    if len(labels) != 2:
        raise ValueError(
            f"Binary classification expected for this checker. Found labels: {labels.tolist()}"
        )

    if 1 in labels:
        return 1
    return labels[-1]


def check_classification_robustness(y_true, y_pred, model_name="Model"):
    y_true_arr, y_pred_arr = _validate_pair(y_true, y_pred)
    pos_label = _pick_positive_label(y_true_arr, y_pred_arr)

    accuracy = accuracy_score(y_true_arr, y_pred_arr)
    precision = precision_score(y_true_arr, y_pred_arr, pos_label=pos_label, zero_division=0)
    recall = recall_score(y_true_arr, y_pred_arr, pos_label=pos_label, zero_division=0)
    f1 = f1_score(y_true_arr, y_pred_arr, pos_label=pos_label, zero_division=0)
    cm = confusion_matrix(y_true_arr, y_pred_arr)

    print(f"\n=== Classification Robustness Report: {model_name} ===")

    metric_table = [
        ["Accuracy", f"{accuracy:.4f}"],
        ["Precision", f"{precision:.4f}"],
        ["Recall", f"{recall:.4f}"],
        ["F1-Score", f"{f1:.4f}"],
    ]
    print(tabulate(metric_table, headers=["Metric", "Value"], tablefmt="github"))

    if IMBLEARN_AVAILABLE:
        print("\nImbalanced Classification Report:")
        print(classification_report_imbalanced(y_true_arr, y_pred_arr))
    else:
        print("\nStandard Classification Report (imblearn not available):")
        print(classification_report(y_true_arr, y_pred_arr, zero_division=0))

    print("Confusion Matrix:")
    print(cm)
    print("Manual check reminder: verify False Negatives (FN) carefully; the confusion matrix does not lie.")

    accuracy_f1_gap = abs(accuracy - f1)
    if accuracy_f1_gap > 0.15:
        msg = (
            f"HIGH WARNING: ACCURACY TRAP DETECTED for {model_name}. "
            f"Accuracy is {accuracy:.4f} while F1-Score is {f1:.4f}. "
            "This massive gap indicates the model is exploiting class imbalance "
            "and providing systematically deceptive results by failing the minority class."
        )
        warnings.warn(msg)
        print(msg)

    if recall < 0.65:
        recall_pct = recall * 100
        msg = (
            "CRITICAL WARNING: The model only identified "
            f"{recall_pct:.2f}% of the actual positive cases. "
            "This is a severe failure on the minority class, consistent with missing "
            "critical events (e.g., 4 in 10 high-earners were missed in the Census experiment)."
        )
        warnings.warn(msg)
        print(msg)

    return {
        "model_name": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": cm,
        "accuracy_f1_gap": accuracy_f1_gap,
    }


def check_regression_robustness(y_true, y_pred, model_name="Model"):
    y_true_arr, y_pred_arr = _validate_pair(y_true, y_pred)

    r2 = r2_score(y_true_arr, y_pred_arr)
    mae = mean_absolute_error(y_true_arr, y_pred_arr)
    rmse = np.sqrt(mean_squared_error(y_true_arr, y_pred_arr))

    print(f"\n=== Regression Robustness Report: {model_name} ===")

    metric_table = [
        ["R² Score", f"{r2:.4f}"],
        ["MAE", f"{mae:.4f}"],
        ["RMSE", f"{rmse:.4f}"],
    ]
    print(tabulate(metric_table, headers=["Metric", "Value"], tablefmt="github"))

    ratio = np.inf if mae == 0 else rmse / mae
    if ratio > 1.2:
        msg = (
            f"WARNING: R² COMFORT CHECK for {model_name}. R² looks acceptable, "
            f"but the RMSE/MAE ratio ({ratio:.4f}) suggests high sensitivity to large errors/outliers. "
            f"RMSE ({rmse:.4f}) is significantly higher than MAE, meaning the model makes occasional, "
            "large mistakes that R² conceals. Recommend plotting residuals."
        )
        warnings.warn(msg)
        print(msg)

    return {
        "model_name": model_name,
        "r2_score": r2,
        "mae": mae,
        "rmse": rmse,
        "rmse_mae_ratio": ratio,
    }


if __name__ == "__main__":
    y_true_cls = [0] * 92 + [1] * 8
    y_pred_cls = [0] * 98 + [1] * 2

    y_true_reg = np.array([100, 120, 130, 150, 170, 190, 210, 230, 250, 270])
    y_pred_reg = np.array([102, 118, 128, 148, 172, 188, 209, 290, 180, 320])

    check_classification_robustness(y_true_cls, y_pred_cls, model_name="Dummy Classifier")
    check_regression_robustness(y_true_reg, y_pred_reg, model_name="Dummy Regressor")
