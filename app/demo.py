"""
Streamlit demo: interactive freight delivery prediction dashboard.

Run: streamlit run app/demo.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import shap
import sys

sys.path.insert(0, ".")

from src.models.xgboost_model import FreightXGBoost
from src.features.pipeline import FEATURE_COLUMNS
from src.optimizer.scheduler import optimize_store_day, SLOT_HOURS

st.set_page_config(page_title="Freight Delivery ML", layout="wide")
st.title("Freight Delivery Prediction & Schedule Optimization")


@st.cache_resource
def load_model():
    path = Path("data/xgb_classifier.joblib")
    if path.exists():
        return FreightXGBoost.load(str(path))
    return None


@st.cache_data
def load_data():
    path = Path("data/deliveries.parquet")
    if path.exists():
        return pd.read_parquet(path)
    return None


model = load_model()
data = load_data()

if model is None:
    st.error("Model not found. Run `python -m src.models.train` first.")
    st.stop()

if data is None:
    st.error("Data not found. Run `python data/generate_synthetic.py` first.")
    st.stop()

# --- Sidebar: Single Delivery Prediction ---
st.sidebar.header("Single Delivery Prediction")

carrier_ids = sorted(data["carrier_id"].unique())
store_ids = sorted(data["store_id"].unique())[:50]  # limit for UI
categories = ["produce", "frozen", "general_merch", "bakery", "dairy", "beverages"]

col1, col2 = st.sidebar.columns(2)
with col1:
    carrier = st.selectbox("Carrier", carrier_ids)
    slot_hour = st.selectbox("Delivery Slot", SLOT_HOURS, format_func=lambda x: f"{x}:00-{x+2}:00")
    distance = st.slider("Route Distance (km)", 10, 800, 200)
    snowfall = st.slider("Snowfall (cm)", 0.0, 30.0, 0.0)
with col2:
    store = st.selectbox("Store", store_ids)
    category = st.selectbox("Category", categories)
    stops = st.selectbox("Multi-stop", [1, 2, 3, 4, 5])
    temp = st.slider("Temperature (C)", -30, 35, 10)

# Build prediction input
input_data = {
    "carrier_id": carrier,
    "store_id": store,
    "supplier_category": category,
    "route_distance_km": distance,
    "hour_of_day": slot_hour,
    "day_of_week": 2,
    "month": 1 if snowfall > 0 else 7,
    "is_multi_stop": int(stops > 1),
    "stop_position": min(stops, 3),
    "total_stops": stops,
    "snowfall_cm": snowfall,
    "temp_celsius": temp,
    "active_weather_warning": int(snowfall > 15),
    "wind_speed_kmh": 15.0,
    "precipitation_mm": snowfall * 0.8,
    "visibility_km": max(2, 15 - snowfall * 0.5),
    "store_dock_capacity": 4,
    "store_is_urban": 1,
    "carrier_fleet_size": 50,
    "carrier_ontime_rate_30d": 0.70,
    "carrier_ontime_rate_90d": 0.68,
    "freight_weight_kg": 35.0,
    "dwell_time_minutes": 35,
    "driver_hours_into_shift": 5.0,
}

# Fill remaining features
for col in FEATURE_COLUMNS:
    if col not in input_data:
        input_data[col] = 0

input_df = pd.DataFrame([input_data])

if st.sidebar.button("Predict", type="primary"):
    prob = model.predict_proba(input_df)[0]

    # Display prediction
    st.sidebar.markdown("---")
    if prob >= 0.6:
        st.sidebar.success(f"On-Time Probability: **{prob:.1%}**")
    elif prob >= 0.4:
        st.sidebar.warning(f"On-Time Probability: **{prob:.1%}**")
    else:
        st.sidebar.error(f"On-Time Probability: **{prob:.1%}**")

    st.sidebar.caption(f"Prediction: {'On-Time' if prob >= 0.5 else 'LATE'}")

# --- Main area: Dashboard ---
tab1, tab2, tab3, tab4 = st.tabs([
    "Data Overview", "Model Performance", "Feature Importance", "Schedule Optimizer"
])

with tab1:
    st.header("Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Deliveries", f"{len(data):,}")
    col2.metric("On-Time Rate", f"{data['is_ontime'].mean():.1%}")
    col3.metric("Unique Carriers", data["carrier_id"].nunique())
    col4.metric("Unique Stores", data["store_id"].nunique())

    # On-time rate by month
    st.subheader("On-Time Rate by Month")
    monthly = data.groupby("month")["is_ontime"].mean()
    fig, ax = plt.subplots(figsize=(10, 4))
    monthly.plot(kind="bar", ax=ax, color=["#2ecc71" if v > 0.6 else "#e74c3c" for v in monthly])
    ax.set_ylabel("On-Time Rate")
    ax.set_xlabel("Month")
    ax.axhline(y=0.55, color="red", linestyle="--", alpha=0.5, label="Baseline (55%)")
    ax.legend()
    st.pyplot(fig)
    plt.close()

    # On-time rate by region
    st.subheader("On-Time Rate by Region")
    regional = data.groupby("store_region")["is_ontime"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(10, 4))
    regional.plot(kind="barh", ax=ax, color="#3498db")
    ax.set_xlabel("On-Time Rate")
    st.pyplot(fig)
    plt.close()

with tab2:
    st.header("Model Performance")
    comparison_path = Path("data/model_comparison.csv")
    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path, index_col=0)
        st.dataframe(comparison.style.highlight_max(axis=0), use_container_width=True)
    else:
        st.info("Run training pipeline to see model comparison.")

with tab3:
    st.header("Feature Importance (SHAP)")
    try:
        explainer = shap.TreeExplainer(model.model)
        sample = data.sample(min(500, len(data)), random_state=42)
        X_sample = sample[[c for c in FEATURE_COLUMNS if c in sample.columns]].fillna(0)
        for col in X_sample.columns:
            if X_sample[col].dtype == "object":
                X_sample[col] = X_sample[col].astype("category").cat.codes

        shap_values = explainer.shap_values(X_sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, show=False, max_display=15)
        st.pyplot(fig)
        plt.close()
    except Exception as e:
        st.error(f"SHAP analysis failed: {e}")

with tab4:
    st.header("Schedule Optimizer")
    st.markdown("""
    Select a store and date to see schedule optimization recommendations.
    The optimizer identifies at-risk deliveries and suggests better time slots
    while respecting dock capacity, freezer availability, and category separation.
    """)

    opt_store = st.selectbox("Store", store_ids, key="opt_store")
    available_dates = sorted(data[data["store_id"] == opt_store]["date"].unique())[-30:]
    opt_date = st.selectbox("Date", available_dates)

    if st.button("Optimize Schedule"):
        store_day = data[(data["store_id"] == opt_store) & (data["date"] == opt_date)].copy()

        if len(store_day) == 0:
            st.warning("No deliveries found for this store-date.")
        else:
            # Show current schedule
            st.subheader("Current Schedule")
            display_cols = ["delivery_id", "hour_of_day", "supplier_category",
                           "carrier_id", "is_ontime", "route_distance_km"]
            available_display = [c for c in display_cols if c in store_day.columns]
            st.dataframe(store_day[available_display].sort_values("hour_of_day"))

            # Run optimizer
            recs = optimize_store_day(
                store_day,
                predict_fn=model.predict_proba,
                risk_threshold=0.6,
                dock_capacity=store_day["store_dock_capacity"].iloc[0],
            )

            if recs:
                st.subheader(f"Recommendations ({len(recs)} found)")
                for rec in recs:
                    improvement_pct = rec.improvement * 100
                    st.markdown(f"""
                    **{rec.delivery_id}**: Move from `{rec.current_slot}:00` to `{rec.recommended_slot}:00`
                    - Current: {rec.current_ontime_prob:.1%} → Recommended: {rec.recommended_ontime_prob:.1%}
                    (**+{improvement_pct:.1f}pp**)
                    - Reason: {rec.reason}
                    """)
            else:
                st.success("All deliveries are above the risk threshold. No changes needed.")
