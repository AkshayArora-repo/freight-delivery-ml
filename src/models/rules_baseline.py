"""
Rules-based baseline model.

Mimics the Phase 1 heuristic engine: lookup tables based on carrier × route × day
with fallback to carrier-only and population averages. Also encodes store-level
constraints (dock capacity, freezer bays, delivery category separation).
"""

import pandas as pd
import numpy as np


class RulesBaseline:
    """Heuristic prediction model based on historical lookup tables."""

    def __init__(self):
        self.carrier_route_rates = {}
        self.carrier_rates = {}
        self.route_rates = {}
        self.global_rate = 0.55
        self.name = "RulesBaseline"

    def fit(self, df: pd.DataFrame) -> "RulesBaseline":
        """Build lookup tables from historical delivery data."""
        df = df.copy()
        df["route_corridor"] = df["supplier_id"] + "_" + df["store_id"]

        # Carrier x route lookup
        cr = df.groupby(["carrier_id", "route_corridor"])["is_ontime"].agg(["mean", "count"])
        self.carrier_route_rates = {
            (row.name[0], row.name[1]): row["mean"]
            for _, row in cr.iterrows()
            if row["count"] >= 10
        }

        # Carrier-only fallback
        self.carrier_rates = df.groupby("carrier_id")["is_ontime"].mean().to_dict()

        # Route-only fallback
        self.route_rates = df.groupby("route_corridor")["is_ontime"].mean().to_dict()

        # Global fallback
        self.global_rate = df["is_ontime"].mean()

        print(f"Rules baseline fitted: {len(self.carrier_route_rates)} carrier-route combos, "
              f"{len(self.carrier_rates)} carriers, global rate={self.global_rate:.3f}")
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Predict on-time probability using cascading lookup."""
        df = df.copy()
        df["route_corridor"] = df["supplier_id"] + "_" + df["store_id"]

        probas = []
        for _, row in df.iterrows():
            key = (row["carrier_id"], row["route_corridor"])
            if key in self.carrier_route_rates:
                p = self.carrier_route_rates[key]
            elif row["carrier_id"] in self.carrier_rates:
                p = self.carrier_rates[row["carrier_id"]]
            elif row["route_corridor"] in self.route_rates:
                p = self.route_rates[row["route_corridor"]]
            else:
                p = self.global_rate

            # Apply weather penalty (blunt heuristic)
            if row.get("snowfall_cm", 0) > 10:
                p -= 0.15
            elif row.get("snowfall_cm", 0) > 5:
                p -= 0.08

            if row.get("active_weather_warning", 0):
                p -= 0.20

            # Multi-stop penalty
            if row.get("is_multi_stop", 0) and row.get("stop_position", 1) > 2:
                p -= 0.05 * (row["stop_position"] - 2)

            probas.append(np.clip(p, 0.05, 0.95))

        return np.array(probas)

    def predict(self, df: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Predict binary on-time (1) or late (0)."""
        return (self.predict_proba(df) >= threshold).astype(int)
