"""Basic tests for the feature engineering pipeline."""

import pandas as pd
import numpy as np
import pytest
from src.features.pipeline import (
    build_features, temporal_train_val_test_split, FEATURE_COLUMNS,
)


@pytest.fixture
def sample_data():
    """Create a small sample dataset for testing."""
    np.random.seed(42)
    n = 500
    return pd.DataFrame({
        "delivery_id": [f"D{i}" for i in range(n)],
        "date": pd.date_range("2023-01-01", periods=n, freq="D").strftime("%Y-%m-%d").tolist()[:n],
        "is_ontime": np.random.binomial(1, 0.55, n),
        "delay_minutes": np.random.normal(30, 60, n),
        "store_id": np.random.choice(["S0001", "S0002", "S0003"], n),
        "supplier_id": np.random.choice(["SUP0001", "SUP0002"], n),
        "carrier_id": np.random.choice(["C001", "C002", "C003"], n),
        "route_distance_km": np.random.uniform(50, 500, n),
        "snowfall_cm": np.random.exponential(2, n),
        "temp_celsius": np.random.normal(5, 15, n),
        "wind_speed_kmh": np.random.normal(15, 8, n),
        "precipitation_mm": np.random.exponential(3, n),
        "visibility_km": np.random.normal(12, 3, n),
        "active_weather_warning": np.random.binomial(1, 0.1, n),
        "day_of_week": np.random.randint(0, 7, n),
        "hour_of_day": np.random.choice([6, 8, 10, 12, 14, 16], n),
        "month": np.random.randint(1, 13, n),
        "is_holiday_week": np.random.binomial(1, 0.05, n),
        "is_month_end": np.random.binomial(1, 0.1, n),
        "store_is_urban": np.random.binomial(1, 0.7, n),
        "store_dock_capacity": np.random.choice([2, 4, 6], n),
        "store_receiving_window_hours": np.random.choice([8, 10, 12], n),
        "is_multi_stop": np.random.binomial(1, 0.4, n),
        "stop_position": np.random.randint(1, 4, n),
        "total_stops": np.random.randint(1, 5, n),
        "freight_weight_kg": np.random.normal(35, 10, n),
        "dwell_time_minutes": np.random.normal(35, 10, n),
        "driver_hours_into_shift": np.random.uniform(1, 11, n),
        "carrier_fleet_size": np.random.choice([30, 50, 80], n),
        "supplier_category": np.random.choice(["produce", "frozen", "general_merch"], n),
    })


def test_build_features_runs(sample_data):
    result = build_features(sample_data)
    assert len(result) == len(sample_data)
    # Check that key computed features exist
    assert "carrier_ontime_rate_30d" in result.columns
    assert "weather_route_interaction" in result.columns
    assert "cumulative_prior_dwell" in result.columns


def test_temporal_split(sample_data):
    train, val, test = temporal_train_val_test_split(sample_data, train_months=6, val_months=2)
    assert len(train) > 0
    assert len(val) > 0
    assert len(test) > 0
    # Train dates should be before val dates
    assert train["date"].max() <= val["date"].min()
    assert val["date"].max() <= test["date"].min()


def test_no_target_leakage(sample_data):
    """Ensure rolling carrier stats don't leak future data."""
    result = build_features(sample_data)
    # carrier_ontime_rate_30d should have NaN for early records (shifted)
    first_carrier = result[result["carrier_id"] == result["carrier_id"].iloc[0]]
    # First few records should have NaN or be based on fewer than 30 days
    assert first_carrier["carrier_ontime_rate_30d"].iloc[0] != first_carrier["is_ontime"].iloc[0]
