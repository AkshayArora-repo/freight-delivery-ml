"""
Evaluation metrics for freight delivery prediction.

Includes both ML metrics (AUC, precision, recall, F1, calibration) and
business metrics (on-time improvement, cost-sensitive evaluation).
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score, f1_score,
    confusion_matrix, mean_absolute_error, mean_squared_error,
)
from sklearn.calibration import calibration_curve


def evaluate_classification(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """
    Comprehensive classification evaluation.

    Returns ML metrics and business-framed metrics.
    The 'late' class (is_ontime=0) is the class we care most about catching.
    """
    y_pred = (y_proba >= threshold).astype(int)

    # Invert for "late" class metrics — we want recall on late deliveries
    y_true_late = 1 - y_true
    y_pred_late = 1 - y_pred
    y_proba_late = 1 - y_proba

    metrics = {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "auc_roc": round(roc_auc_score(y_true, y_proba), 4),
        "precision_ontime": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall_ontime": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1_ontime": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "precision_late": round(precision_score(y_true_late, y_pred_late, zero_division=0), 4),
        "recall_late": round(recall_score(y_true_late, y_pred_late, zero_division=0), 4),
        "f1_late": round(f1_score(y_true_late, y_pred_late, zero_division=0), 4),
    }

    # Calibration error (Expected Calibration Error)
    try:
        prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=10, strategy="uniform")
        ece = np.mean(np.abs(prob_true - prob_pred))
        metrics["calibration_error"] = round(ece, 4)
    except ValueError:
        metrics["calibration_error"] = None

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics["true_positives"] = int(tp)
    metrics["true_negatives"] = int(tn)
    metrics["false_positives"] = int(fp)  # predicted on-time, actually late
    metrics["false_negatives"] = int(fn)  # predicted late, actually on-time

    # Business framing
    # FP (predict on-time, actually late) = expensive error — store not prepared
    # FN (predict late, actually on-time) = mild inconvenience — unnecessary reschedule
    metrics["missed_late_deliveries"] = int(fp)  # these are the costly errors
    metrics["false_alarms"] = int(fn)

    return metrics


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Evaluate delay/ETA regression model."""
    metrics = {
        "mae_minutes": round(mean_absolute_error(y_true, y_pred), 2),
        "rmse_minutes": round(np.sqrt(mean_squared_error(y_true, y_pred)), 2),
        "median_ae_minutes": round(np.median(np.abs(y_true - y_pred)), 2),
    }

    # Business metrics: how often does the model correctly identify
    # the severity bucket?
    buckets_true = np.digitize(y_true, bins=[0, 30, 120, 300])
    buckets_pred = np.digitize(y_pred, bins=[0, 30, 120, 300])
    metrics["severity_bucket_accuracy"] = round(
        np.mean(buckets_true == buckets_pred), 4
    )

    # Percentage of predictions within 30 minutes of actual
    within_30 = np.mean(np.abs(y_true - y_pred) <= 30)
    metrics["within_30min_pct"] = round(within_30, 4)

    return metrics


def cost_sensitive_evaluation(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    cost_missed_late: float = 10.0,
    cost_false_alarm: float = 1.0,
    thresholds: np.ndarray | None = None,
) -> dict:
    """
    Find the optimal prediction threshold given asymmetric costs.

    cost_missed_late: cost of predicting on-time when actually late (expensive)
    cost_false_alarm: cost of predicting late when actually on-time (mild)
    """
    if thresholds is None:
        thresholds = np.arange(0.3, 0.8, 0.01)

    results = []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        # fp = predict on-time, actually late (missed late — expensive)
        # fn = predict late, actually on-time (false alarm — mild)
        total_cost = fp * cost_missed_late + fn * cost_false_alarm
        results.append({
            "threshold": round(t, 2),
            "total_cost": total_cost,
            "missed_lates": int(fp),
            "false_alarms": int(fn),
            "accuracy": round(accuracy_score(y_true, y_pred), 4),
        })

    best = min(results, key=lambda x: x["total_cost"])
    return {
        "optimal_threshold": best["threshold"],
        "optimal_cost": best["total_cost"],
        "default_cost_at_0.5": next(r["total_cost"] for r in results if r["threshold"] == 0.5),
        "cost_reduction_pct": round(
            (1 - best["total_cost"] / next(r["total_cost"] for r in results if r["threshold"] == 0.5)) * 100, 1
        ),
    }


def print_report(model_name: str, metrics: dict) -> None:
    """Print a clean evaluation report."""
    print(f"\n{'─' * 40}")
    print(f"  {model_name}")
    print(f"{'─' * 40}")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key:<30} {value:.4f}")
        elif value is not None:
            print(f"  {key:<30} {value}")
