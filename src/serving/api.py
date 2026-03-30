"""
FastAPI prediction service for freight delivery on-time prediction.

Endpoints:
- POST /predict — single delivery prediction with SHAP explanations
- POST /predict/batch — batch predictions
- POST /optimize — schedule optimization for a store-day
- GET /health — health check
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import shap
from pathlib import Path

from src.models.xgboost_model import FreightXGBoost
from src.features.pipeline import FEATURE_COLUMNS
from src.optimizer.scheduler import optimize_store_day

app = FastAPI(
    title="Freight Delivery ML API",
    description="On-time prediction and schedule optimization for DSD freight networks",
    version="0.1.0",
)

# Global model reference — loaded on startup
model: FreightXGBoost | None = None
explainer: shap.TreeExplainer | None = None


class DeliveryInput(BaseModel):
    carrier_id: str = "C001"
    store_id: str = "S0001"
    supplier_id: str = "SUP0001"
    supplier_category: str = "general_merch"
    route_distance_km: float = 150.0
    day_of_week: int = 2
    hour_of_day: int = 10
    month: int = 6
    is_multi_stop: int = 0
    stop_position: int = 1
    total_stops: int = 1
    freight_weight_kg: float = 30.0
    snowfall_cm: float = 0.0
    temp_celsius: float = 15.0
    wind_speed_kmh: float = 12.0
    precipitation_mm: float = 0.0
    visibility_km: float = 15.0
    active_weather_warning: int = 0
    store_dock_capacity: int = 4
    store_is_urban: int = 1
    store_receiving_window_hours: int = 10
    carrier_fleet_size: int = 50
    carrier_ontime_rate_30d: float = 0.70
    carrier_ontime_rate_90d: float = 0.68
    driver_hours_into_shift: float = 4.0
    dwell_time_minutes: int = 35


class PredictionOutput(BaseModel):
    ontime_probability: float
    prediction: str  # "on-time" or "late"
    confidence: str  # "high", "medium", "low"
    top_factors: list[dict]


class BatchInput(BaseModel):
    deliveries: list[DeliveryInput]


@app.on_event("startup")
async def load_model():
    global model, explainer
    model_path = Path("data/xgb_classifier.joblib")
    if model_path.exists():
        model = FreightXGBoost.load(str(model_path))
        explainer = shap.TreeExplainer(model.model)
        print("Model loaded successfully")
    else:
        print(f"WARNING: Model not found at {model_path}. Run training first.")


@app.get("/health")
async def health():
    return {"status": "healthy", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionOutput)
async def predict(delivery: DeliveryInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    df = pd.DataFrame([delivery.model_dump()])

    # Fill missing feature columns with defaults
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = 0

    prob = model.predict_proba(df)[0]
    prediction = "on-time" if prob >= 0.5 else "late"

    # Confidence based on distance from threshold
    if abs(prob - 0.5) > 0.25:
        confidence = "high"
    elif abs(prob - 0.5) > 0.1:
        confidence = "medium"
    else:
        confidence = "low"

    # SHAP explanation
    top_factors = []
    if explainer is not None:
        X = model._get_features(df)
        shap_values = explainer.shap_values(X)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # class 1 (on-time)
        feature_names = X.columns.tolist()
        shap_dict = dict(zip(feature_names, shap_values[0]))
        sorted_factors = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)
        for feat, val in sorted_factors[:5]:
            direction = "increases" if val > 0 else "decreases"
            top_factors.append({
                "feature": feat,
                "impact": round(float(val), 4),
                "direction": f"{direction} on-time probability",
            })

    return PredictionOutput(
        ontime_probability=round(float(prob), 4),
        prediction=prediction,
        confidence=confidence,
        top_factors=top_factors,
    )


@app.post("/predict/batch")
async def predict_batch(batch: BatchInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    df = pd.DataFrame([d.model_dump() for d in batch.deliveries])
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = 0

    probs = model.predict_proba(df)
    results = []
    for i, prob in enumerate(probs):
        results.append({
            "index": i,
            "ontime_probability": round(float(prob), 4),
            "prediction": "on-time" if prob >= 0.5 else "late",
        })
    return {"predictions": results, "count": len(results)}


def start_server(host: str = "0.0.0.0", port: int = 8000):
    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    start_server()
