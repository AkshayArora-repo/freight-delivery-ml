"""
Feature engineering pipeline for freight delivery prediction.

Computes all feature categories: temporal, spatial, weather, carrier,
store, trip, and interaction features. Mirrors the production system's
materialized-view-based feature computation.
"""

import numpy as np
import pandas as pd


def compute_carrier_rolling_stats(df: pd.DataFrame, windows: list[int] = [30, 60, 90]) -> pd.DataFrame:
    """Compute carrier rolling on-time rates and volume over specified windows."""
    df = df.sort_values("date").copy()
    carrier_features = []

    for carrier_id, group in df.groupby("carrier_id"):
        group = group.sort_values("date")
        for window in windows:
            col_rate = f"carrier_ontime_rate_{window}d"
            col_vol = f"carrier_volume_{window}d"
            group[col_rate] = (
                group["is_ontime"]
                .rolling(window, min_periods=5)
                .mean()
                .shift(1)  # don't leak current delivery
            )
            group[col_vol] = (
                group["is_ontime"]
                .rolling(window, min_periods=1)
                .count()
                .shift(1)
            )
        carrier_features.append(group)

    return pd.concat(carrier_features).sort_index()


def compute_carrier_route_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute carrier on-time rate per route corridor."""
    df = df.copy()
    df["route_corridor"] = df["supplier_id"] + "_" + df["store_id"]

    route_stats = (
        df.groupby(["carrier_id", "route_corridor"])
        .agg(
            carrier_ontime_rate_route=("is_ontime", "mean"),
            route_corridor_delivery_count=("is_ontime", "count"),
        )
        .reset_index()
    )
    return df.merge(route_stats, on=["carrier_id", "route_corridor"], how="left")


def compute_carrier_tenure(df: pd.DataFrame) -> pd.DataFrame:
    """Compute days since carrier's first delivery in the system."""
    df = df.copy()
    first_delivery = df.groupby("carrier_id")["date"].min().reset_index()
    first_delivery.columns = ["carrier_id", "carrier_first_date"]
    df = df.merge(first_delivery, on="carrier_id")
    df["carrier_tenure_days"] = (
        pd.to_datetime(df["date"]) - pd.to_datetime(df["carrier_first_date"])
    ).dt.days
    df.drop(columns=["carrier_first_date"], inplace=True)
    return df


def compute_store_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute store-level aggregated features."""
    df = df.copy()

    # Average dwell time per store (rolling)
    store_dwell = (
        df.groupby("store_id")["dwell_time_minutes"]
        .transform(lambda x: x.rolling(50, min_periods=5).mean().shift(1))
    )
    df["store_avg_dwell_time_min"] = store_dwell.fillna(df["dwell_time_minutes"].mean())

    # Daily delivery count per store
    daily_counts = df.groupby(["store_id", "date"]).size().reset_index(name="store_daily_delivery_count")
    df = df.merge(daily_counts, on=["store_id", "date"], how="left")

    return df


def compute_trip_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute trip-level features for multi-stop routes."""
    df = df.copy()

    # Cumulative prior dwell time for multi-stop routes
    # Approximate: (stop_position - 1) * avg dwell time for this carrier
    avg_dwell_by_carrier = df.groupby("carrier_id")["dwell_time_minutes"].mean()
    df["carrier_avg_dwell"] = df["carrier_id"].map(avg_dwell_by_carrier)
    df["cumulative_prior_dwell"] = (df["stop_position"] - 1) * df["carrier_avg_dwell"]
    df.loc[df["is_multi_stop"] == 0, "cumulative_prior_dwell"] = 0
    df.drop(columns=["carrier_avg_dwell"], inplace=True)

    return df


def compute_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute temporal features."""
    df = df.copy()
    df["days_since_last_delivery"] = (
        df.groupby(["supplier_id", "store_id"])["date"]
        .transform(lambda x: pd.to_datetime(x).diff().dt.days)
    ).fillna(30)  # default for first delivery
    return df


def compute_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute interaction features that capture cross-feature patterns."""
    df = df.copy()

    # Weather x route distance
    df["weather_route_interaction"] = df["snowfall_cm"] * df["route_distance_km"] / 100

    # Carrier x route corridor (encoded as frequency-based feature)
    df["route_corridor"] = df.get("route_corridor", df["supplier_id"] + "_" + df["store_id"])
    carrier_route_freq = df.groupby(["carrier_id", "route_corridor"]).size().reset_index(name="carrier_route_freq")
    df = df.merge(carrier_route_freq, on=["carrier_id", "route_corridor"], how="left")

    # Carrier x day of week on-time rate
    carrier_dow = (
        df.groupby(["carrier_id", "day_of_week"])["is_ontime"]
        .mean()
        .reset_index(name="carrier_dow_ontime_rate")
    )
    df = df.merge(carrier_dow, on=["carrier_id", "day_of_week"], how="left")

    # Store x day of week delivery count
    store_dow = (
        df.groupby(["store_id", "day_of_week"]).size()
        .reset_index(name="store_dow_delivery_count")
    )
    df = df.merge(store_dow, on=["store_id", "day_of_week"], how="left")

    return df


# --- Feature selection for model ---

FEATURE_COLUMNS = [
    # Temporal
    "day_of_week", "hour_of_day", "month", "is_holiday_week", "is_month_end",
    "days_since_last_delivery",
    # Spatial
    "route_distance_km", "store_is_urban",
    # Weather
    "temp_celsius", "precipitation_mm", "snowfall_cm", "wind_speed_kmh",
    "visibility_km", "active_weather_warning",
    # Carrier
    "carrier_ontime_rate_30d", "carrier_ontime_rate_90d", "carrier_ontime_rate_route",
    "carrier_volume_30d", "carrier_tenure_days", "carrier_fleet_size",
    # Store
    "store_dock_capacity", "store_receiving_window_hours",
    "store_avg_dwell_time_min", "store_daily_delivery_count",
    # Trip
    "is_multi_stop", "stop_position", "total_stops", "cumulative_prior_dwell",
    "freight_weight_kg", "dwell_time_minutes", "driver_hours_into_shift",
    # Interactions
    "weather_route_interaction", "carrier_route_freq", "carrier_dow_ontime_rate",
    "store_dow_delivery_count",
    # Route confidence
    "route_corridor_delivery_count",
]

TARGET_CLASSIFICATION = "is_ontime"
TARGET_REGRESSION = "delay_minutes"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full feature engineering pipeline."""
    print("Computing carrier rolling stats...")
    df = compute_carrier_rolling_stats(df)

    print("Computing carrier route stats...")
    df = compute_carrier_route_stats(df)

    print("Computing carrier tenure...")
    df = compute_carrier_tenure(df)

    print("Computing store features...")
    df = compute_store_features(df)

    print("Computing trip features...")
    df = compute_trip_features(df)

    print("Computing temporal features...")
    df = compute_temporal_features(df)

    print("Computing interaction features...")
    df = compute_interaction_features(df)

    # Fill remaining NAs with sensible defaults
    for col in FEATURE_COLUMNS:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    print(f"Feature pipeline complete. Shape: {df.shape}")
    return df


def temporal_train_val_test_split(
    df: pd.DataFrame,
    train_months: int = 6,
    val_months: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Temporal split: train on first N months, validate on next M, test on remainder.
    Never shuffle — respects time ordering.
    """
    df = df.sort_values("date").copy()
    dates = pd.to_datetime(df["date"])
    min_date = dates.min()

    train_end = min_date + pd.DateOffset(months=train_months)
    val_end = train_end + pd.DateOffset(months=val_months)

    train = df[dates < train_end]
    val = df[(dates >= train_end) & (dates < val_end)]
    test = df[dates >= val_end]

    print(f"Train: {len(train):,} ({train['date'].min()} to {train['date'].max()})")
    print(f"Val:   {len(val):,} ({val['date'].min()} to {val['date'].max()})")
    print(f"Test:  {len(test):,} ({test['date'].min()} to {test['date'].max()})")

    return train, val, test
