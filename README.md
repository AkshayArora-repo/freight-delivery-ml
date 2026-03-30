# freight-delivery-ml

ML-driven freight delivery prediction and schedule optimization for direct store delivery (DSD) networks.

## What This Is

A complete ML pipeline that predicts whether freight deliveries will arrive on-time and recommends optimal delivery schedules. Built for a DSD supply chain context: suppliers ship goods through third-party carriers to 400+ retail stores, and the system predicts delivery outcomes and optimizes slot allocation.

The pipeline demonstrates the progression from rules-based heuristics → traditional ML (XGBoost) → deep learning (neural networks with entity embeddings), applied to a logistics prediction problem with real-world constraints: heterogeneous carrier data, Canadian weather effects, multi-stop route cascades, and dock capacity limitations.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│  Data Generation    → Synthetic freight delivery data   │
│  Feature Pipeline   → 40+ features across 8 categories  │
│  Model Training     → Rules → XGBoost → Neural Net      │
│  Evaluation         → ML + business metrics, SHAP       │
│  Schedule Optimizer → Constraint-aware slot allocation   │
│  Serving            → FastAPI + Streamlit demo           │
└─────────────────────────────────────────────────────────┘
```

## Feature Categories

| Category | Examples | Why It Matters |
|---|---|---|
| Temporal | day_of_week, hour, month, holiday_week | Monday catch-up, Friday rush, seasonal patterns |
| Spatial | route_distance, is_urban, region | Rural Northern Ontario ≠ downtown Toronto |
| Weather | snowfall_cm, temp, wind, visibility | Canadian winters are the #2 predictor by SHAP |
| Carrier | ontime_rate_30d/90d, fleet_size, tenure | Most predictive single feature category |
| Store | dock_capacity, receiving_window, dwell_time | Small docks congest faster |
| Trip | multi_stop, stop_position, load_type | Stop 5 of 5 is riskier than stop 1 |
| Driver HOS | hours_into_shift, consecutive_hours | Federally regulated in Canada |
| Interactions | weather×distance, carrier×route, carrier×day | Non-linear combinations matter |

## Quick Start

```bash
# Install dependencies
pip install -e ".[dev]"

# Generate synthetic data (~300K deliveries)
python data/generate_synthetic.py

# Run full training pipeline (rules → XGBoost → neural net)
python -m src.models.train

# Start prediction API
python -m src.serving.api

# Launch Streamlit dashboard
streamlit run app/demo.py
```

## Model Progression

| Model | Accuracy | AUC-ROC | Approach |
|---|---|---|---|
| Rules Baseline | ~60% | ~0.62 | Carrier × route lookup tables |
| Logistic Regression | ~68% | ~0.72 | Linear model, interpretable |
| **XGBoost** | **~76%** | **~0.82** | **Production model** — handles missing values, non-linear patterns |
| Neural Net | ~77% | ~0.83 | Entity embeddings for categoricals — marginal lift, higher complexity |

## Key Design Decisions

- **Binary classification before ETA regression**: clearer business action, simpler evaluation, robust to noisy arrival time labels
- **Temporal train/val/test split**: never shuffle time-series data — train on months 1-6, validate 7-8, test 9-10
- **XGBoost over deep learning**: tree-based models dominate tabular logistics data ([Grinsztajn et al. 2022](https://arxiv.org/abs/2207.08815))
- **Rules engine as guardrail**: runs in parallel with ML, catches cold-start scenarios and model blind spots
- **Weather as a first-class feature**: `snowfall_cm` is the #2 feature in winter, despite initial skepticism

## Schedule Optimizer

The optimizer identifies at-risk deliveries (predicted on-time probability < 60%) and recommends slot reassignments that respect:
- Dock capacity (max N trucks per 2-hour slot)
- Freezer bay availability (no two frozen deliveries in same slot if only 1 bay)
- Category separation (competing brands separated)
- Store receiving hours

## Project Structure

```
freight-delivery-ml/
├── data/
│   └── generate_synthetic.py    # Realistic freight data generator
├── src/
│   ├── features/
│   │   └── pipeline.py          # 40+ features, temporal split
│   ├── models/
│   │   ├── rules_baseline.py    # Heuristic lookup tables
│   │   ├── xgboost_model.py     # XGBoost + Optuna tuning
│   │   ├── neural_model.py      # PyTorch entity embeddings
│   │   └── train.py             # Training orchestrator + MLflow
│   ├── optimizer/
│   │   └── scheduler.py         # Constraint-aware slot optimization
│   ├── serving/
│   │   └── api.py               # FastAPI prediction endpoint
│   └── evaluation/
│       ├── metrics.py           # ML + business metrics
│       └── monitoring.py        # Drift detection (PSI, KL divergence)
├── app/
│   └── demo.py                  # Streamlit dashboard
├── notebooks/                   # EDA and analysis notebooks
├── tests/
└── pyproject.toml
```

## Tech Stack

- **ML**: scikit-learn, XGBoost, PyTorch, SHAP, Optuna
- **Serving**: FastAPI, Streamlit
- **Tracking**: MLflow
- **Data**: pandas, numpy, faker
