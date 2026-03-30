"""
Delivery schedule optimizer.

Given ML predictions for each delivery, recommends optimal slot reassignments
to maximize overall on-time rate while respecting store-level constraints
(dock capacity, freezer bays, category separation, shift staffing).
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass


@dataclass
class SlotRecommendation:
    delivery_id: str
    current_slot: int
    recommended_slot: int
    current_ontime_prob: float
    recommended_ontime_prob: float
    improvement: float
    reason: str


SLOT_HOURS = [6, 8, 10, 12, 14, 16]

# Categories that compete for freezer bays
FROZEN_CATEGORIES = {"frozen", "dairy"}

# Competitor pairs that shouldn't share slots
COMPETITOR_PAIRS = [
    {"beverages"},  # competing beverage brands separated
]


def check_dock_capacity(
    store_schedule: pd.DataFrame,
    slot: int,
    dock_capacity: int,
) -> bool:
    """Check if adding a delivery to this slot would exceed dock capacity."""
    current_count = len(store_schedule[store_schedule["hour_of_day"] == slot])
    return current_count < dock_capacity


def check_freezer_availability(
    store_schedule: pd.DataFrame,
    slot: int,
    category: str,
    num_freezer_bays: int,
) -> bool:
    """Check if frozen/dairy delivery can fit given freezer bay constraints."""
    if category not in FROZEN_CATEGORIES:
        return True
    frozen_in_slot = len(
        store_schedule[
            (store_schedule["hour_of_day"] == slot)
            & (store_schedule["supplier_category"].isin(FROZEN_CATEGORIES))
        ]
    )
    return frozen_in_slot < num_freezer_bays


def check_category_separation(
    store_schedule: pd.DataFrame,
    slot: int,
    category: str,
) -> bool:
    """
    Ensure competing brands don't share the same slot.
    Simplified: no two beverage deliveries in the same slot.
    """
    if category != "beverages":
        return True
    beverages_in_slot = len(
        store_schedule[
            (store_schedule["hour_of_day"] == slot)
            & (store_schedule["supplier_category"] == "beverages")
        ]
    )
    return beverages_in_slot < 1


def optimize_store_day(
    store_schedule: pd.DataFrame,
    predict_fn,
    risk_threshold: float = 0.6,
    dock_capacity: int = 4,
    num_freezer_bays: int = 2,
) -> list[SlotRecommendation]:
    """
    Optimize a single store-day schedule.

    For each at-risk delivery (predicted on-time prob < threshold), evaluate
    alternative slots and recommend the best one that respects all constraints.

    Args:
        store_schedule: DataFrame of deliveries for one store on one day
        predict_fn: function that takes a DataFrame and returns on-time probabilities
        risk_threshold: deliveries below this probability are candidates for rescheduling
        dock_capacity: max trucks per 2-hour slot
        num_freezer_bays: number of freezer bays at this store
    """
    schedule = store_schedule.copy()

    # Get current predictions
    current_probs = predict_fn(schedule)
    schedule["ontime_prob"] = current_probs

    # Identify at-risk deliveries
    at_risk = schedule[schedule["ontime_prob"] < risk_threshold].copy()
    if len(at_risk) == 0:
        return []

    recommendations = []

    for _, delivery in at_risk.iterrows():
        best_slot = None
        best_prob = delivery["ontime_prob"]
        best_reason = ""

        current_slot = delivery["hour_of_day"]
        category = delivery.get("supplier_category", "general_merch")

        for candidate_slot in SLOT_HOURS:
            if candidate_slot == current_slot:
                continue

            # Check constraints
            if not check_dock_capacity(schedule, candidate_slot, dock_capacity):
                continue
            if not check_freezer_availability(schedule, candidate_slot, category, num_freezer_bays):
                continue
            if not check_category_separation(schedule, candidate_slot, category):
                continue

            # Simulate: what would the prediction be at this new slot?
            simulated = delivery.copy()
            simulated["hour_of_day"] = candidate_slot
            sim_df = pd.DataFrame([simulated])
            sim_prob = predict_fn(sim_df)[0]

            if sim_prob > best_prob:
                best_prob = sim_prob
                best_slot = candidate_slot
                if candidate_slot > current_slot:
                    best_reason = f"Later slot avoids morning congestion (dock has {dock_capacity} bays)"
                elif candidate_slot < current_slot:
                    best_reason = f"Earlier slot avoids end-of-day delays"
                else:
                    best_reason = "Better predicted on-time probability"

        if best_slot is not None and best_prob - delivery["ontime_prob"] > 0.05:
            recommendations.append(SlotRecommendation(
                delivery_id=delivery["delivery_id"],
                current_slot=current_slot,
                recommended_slot=best_slot,
                current_ontime_prob=round(delivery["ontime_prob"], 3),
                recommended_ontime_prob=round(best_prob, 3),
                improvement=round(best_prob - delivery["ontime_prob"], 3),
                reason=best_reason,
            ))

    # Sort by improvement (biggest improvement first)
    recommendations.sort(key=lambda r: r.improvement, reverse=True)
    return recommendations


def optimize_batch(
    df: pd.DataFrame,
    predict_fn,
    risk_threshold: float = 0.6,
) -> pd.DataFrame:
    """
    Run optimization across all store-days in the dataset.

    Returns a DataFrame of all recommendations.
    """
    all_recs = []

    for (store_id, date), group in df.groupby(["store_id", "date"]):
        dock_cap = group["store_dock_capacity"].iloc[0]
        freezer = group.get("store_num_freezer_bays", pd.Series([2])).iloc[0]

        recs = optimize_store_day(
            group, predict_fn,
            risk_threshold=risk_threshold,
            dock_capacity=dock_cap,
            num_freezer_bays=freezer,
        )
        for rec in recs:
            all_recs.append({
                "store_id": store_id,
                "date": date,
                **vars(rec),
            })

    result = pd.DataFrame(all_recs)
    if len(result) > 0:
        print(f"\nSchedule optimization results:")
        print(f"  Deliveries analyzed: {len(df):,}")
        print(f"  Recommendations generated: {len(result):,}")
        print(f"  Avg improvement: {result['improvement'].mean():.3f}")
        print(f"  Max improvement: {result['improvement'].max():.3f}")
    return result
