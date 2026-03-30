"""
Model monitoring: drift detection for features and predictions.

Tracks prediction distribution shift, feature drift (KL divergence),
and business metric degradation over time.
"""

import numpy as np
import pandas as pd
from scipy.stats import entropy


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """
    Population Stability Index (PSI) — measures distribution shift.
    PSI < 0.1: no significant change
    PSI 0.1-0.25: moderate change, investigate
    PSI > 0.25: significant change, retrain
    """
    expected_hist, bin_edges = np.histogram(expected, bins=bins, density=True)
    actual_hist, _ = np.histogram(actual, bins=bin_edges, density=True)

    # Avoid division by zero
    expected_hist = np.clip(expected_hist, 1e-6, None)
    actual_hist = np.clip(actual_hist, 1e-6, None)

    psi = np.sum((actual_hist - expected_hist) * np.log(actual_hist / expected_hist))
    return round(psi, 4)


def compute_kl_divergence(p: np.ndarray, q: np.ndarray, bins: int = 20) -> float:
    """KL divergence between two distributions."""
    p_hist, bin_edges = np.histogram(p, bins=bins, density=True)
    q_hist, _ = np.histogram(q, bins=bin_edges, density=True)
    p_hist = np.clip(p_hist, 1e-10, None)
    q_hist = np.clip(q_hist, 1e-10, None)
    p_hist = p_hist / p_hist.sum()
    q_hist = q_hist / q_hist.sum()
    return round(float(entropy(p_hist, q_hist)), 4)


def monitor_prediction_drift(
    train_predictions: np.ndarray,
    current_predictions: np.ndarray,
    threshold: float = 0.05,
) -> dict:
    """Check if prediction distribution has shifted from training baseline."""
    train_mean = train_predictions.mean()
    current_mean = current_predictions.mean()
    shift = abs(current_mean - train_mean)

    psi = compute_psi(train_predictions, current_predictions)

    return {
        "train_mean_prob": round(train_mean, 4),
        "current_mean_prob": round(current_mean, 4),
        "shift": round(shift, 4),
        "shift_alert": shift > threshold,
        "psi": psi,
        "psi_alert": psi > 0.25,
        "recommendation": (
            "RETRAIN — significant distribution shift detected"
            if psi > 0.25
            else "INVESTIGATE — moderate shift" if psi > 0.1
            else "OK — no significant drift"
        ),
    }


def monitor_feature_drift(
    train_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Check feature distribution drift between training and current data."""
    results = []
    for col in feature_columns:
        if col not in train_df.columns or col not in current_df.columns:
            continue
        train_vals = train_df[col].dropna().values.astype(float)
        current_vals = current_df[col].dropna().values.astype(float)

        if len(train_vals) < 10 or len(current_vals) < 10:
            continue

        kl = compute_kl_divergence(train_vals, current_vals)
        psi = compute_psi(train_vals, current_vals)

        results.append({
            "feature": col,
            "train_mean": round(train_vals.mean(), 4),
            "current_mean": round(current_vals.mean(), 4),
            "kl_divergence": kl,
            "psi": psi,
            "alert": psi > 0.25,
        })

    return pd.DataFrame(results).sort_values("psi", ascending=False)


def monitor_business_metrics(
    df: pd.DataFrame,
    window_days: int = 7,
) -> pd.DataFrame:
    """Track rolling business metrics over time."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    daily = df.groupby("date").agg(
        ontime_rate=("is_ontime", "mean"),
        total_deliveries=("is_ontime", "count"),
        late_count=("is_ontime", lambda x: (x == 0).sum()),
    ).reset_index()

    daily["rolling_ontime_rate"] = daily["ontime_rate"].rolling(window_days, min_periods=1).mean()
    daily["rolling_late_count"] = daily["late_count"].rolling(window_days, min_periods=1).sum()

    return daily
