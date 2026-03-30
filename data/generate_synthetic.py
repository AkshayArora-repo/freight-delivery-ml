"""
Synthetic freight delivery data generator.

Generates realistic DSD (Direct Store Delivery) data mimicking patterns from a national
retail network: 400+ stores, 30+ carriers, seasonal effects, multi-stop routes,
and Canadian weather impact.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from faker import Faker
from dataclasses import dataclass

fake = Faker("en_CA")
Faker.seed(42)
np.random.seed(42)


@dataclass
class StoreConfig:
    store_id: str
    name: str
    lat: float
    lng: float
    region: str
    is_urban: bool
    dock_capacity: int
    receiving_window_hours: int
    num_freezer_bays: int
    volume_tier: str  # low, medium, high


@dataclass
class CarrierConfig:
    carrier_id: str
    name: str
    fleet_size: int
    base_ontime_rate: float
    integration_type: str  # rest_api, soap_api, sftp
    has_telematics: bool


@dataclass
class SupplierConfig:
    supplier_id: str
    name: str
    warehouse_lat: float
    warehouse_lng: float
    category: str  # produce, frozen, general_merch, bakery, dairy, beverages
    avg_weight_kg: float


# --- Store generation ---

REGIONS = {
    "GTA": {"lat_range": (43.5, 43.9), "lng_range": (-79.8, -79.1), "is_urban": True},
    "Southern Ontario": {"lat_range": (42.3, 44.5), "lng_range": (-81.5, -78.5), "is_urban": True},
    "Northern Ontario": {"lat_range": (46.0, 49.5), "lng_range": (-85.0, -79.0), "is_urban": False},
    "Western Canada": {"lat_range": (49.0, 53.5), "lng_range": (-123.5, -110.0), "is_urban": True},
    "Eastern Canada": {"lat_range": (45.0, 47.5), "lng_range": (-75.0, -63.0), "is_urban": True},
}

REGION_WEIGHTS = [0.30, 0.25, 0.10, 0.20, 0.15]  # distribution of stores


def generate_stores(n: int = 420) -> list[StoreConfig]:
    stores = []
    regions = list(REGIONS.keys())
    region_counts = np.random.multinomial(n, REGION_WEIGHTS)

    store_num = 1
    for region, count in zip(regions, region_counts):
        cfg = REGIONS[region]
        for _ in range(count):
            lat = np.random.uniform(*cfg["lat_range"])
            lng = np.random.uniform(*cfg["lng_range"])
            is_urban = cfg["is_urban"] if region != "Southern Ontario" else np.random.random() > 0.3
            dock = np.random.choice([2, 3, 4, 6, 8], p=[0.1, 0.2, 0.35, 0.25, 0.1])
            freezer = min(np.random.choice([1, 2, 3], p=[0.4, 0.45, 0.15]), dock)
            vol = np.random.choice(
                ["low", "medium", "high"], p=[0.25, 0.50, 0.25]
            )
            stores.append(StoreConfig(
                store_id=f"S{store_num:04d}",
                name=f"Store #{store_num}",
                lat=round(lat, 4),
                lng=round(lng, 4),
                region=region,
                is_urban=is_urban,
                dock_capacity=dock,
                receiving_window_hours=np.random.choice([6, 8, 10, 12]),
                num_freezer_bays=freezer,
                volume_tier=vol,
            ))
            store_num += 1
    return stores


# --- Carrier generation ---

CARRIER_PROFILES = [
    ("Transway Logistics", 85, 0.72, "rest_api", True),
    ("Northern Express", 45, 0.65, "rest_api", True),
    ("PacificFreight", 120, 0.78, "soap_api", False),
    ("QuickHaul Inc", 30, 0.58, "sftp", False),
    ("GreatLakes Carriers", 60, 0.70, "sftp", False),
    ("Prairie Transport", 55, 0.68, "sftp", True),
    ("Maritime Movers", 40, 0.62, "rest_api", False),
    ("Alpine Freight Co", 35, 0.60, "sftp", False),
    ("CanadaWide Logistics", 150, 0.75, "rest_api", True),
    ("FrostLine Carriers", 25, 0.55, "sftp", False),
    ("Metro Delivery Svcs", 70, 0.73, "rest_api", False),
    ("Maple Leaf Transport", 50, 0.67, "soap_api", False),
    ("Shield Logistics", 90, 0.71, "rest_api", True),
    ("TrueNorth Haulage", 65, 0.69, "sftp", False),
    ("Velocity Freight", 40, 0.64, "rest_api", False),
    ("Summit Carriers", 30, 0.57, "sftp", False),
    ("Coastal Express", 55, 0.66, "soap_api", False),
    ("Boreal Transport", 20, 0.52, "sftp", False),
    ("Keystone Freight", 75, 0.74, "rest_api", True),
    ("Pioneer Logistics", 45, 0.63, "sftp", False),
    ("Ridgeline Carriers", 35, 0.59, "sftp", False),
    ("Heartland Haulage", 60, 0.70, "rest_api", False),
    ("Cascade Freight", 50, 0.68, "sftp", False),
    ("Lakehead Transport", 25, 0.54, "sftp", False),
    ("Dominion Carriers", 80, 0.72, "rest_api", True),
    ("NovaTrans", 40, 0.65, "soap_api", False),
    ("WestJet Freight", 95, 0.76, "rest_api", True),
    ("Titan Logistics", 110, 0.77, "rest_api", True),
    ("Evergreen Haulage", 30, 0.56, "sftp", False),
    ("CrossCountry Express", 70, 0.71, "rest_api", False),
    ("Tundra Transport", 15, 0.48, "sftp", False),
    ("Bayshore Freight", 45, 0.66, "sftp", False),
]


def generate_carriers() -> list[CarrierConfig]:
    carriers = []
    for i, (name, fleet, ontime, integ, telem) in enumerate(CARRIER_PROFILES):
        carriers.append(CarrierConfig(
            carrier_id=f"C{i+1:03d}",
            name=name,
            fleet_size=fleet,
            base_ontime_rate=ontime,
            integration_type=integ,
            has_telematics=telem,
        ))
    return carriers


# --- Supplier generation ---

CATEGORIES = ["produce", "frozen", "general_merch", "bakery", "dairy", "beverages"]
CATEGORY_WEIGHTS = {"produce": 35.0, "frozen": 55.0, "general_merch": 25.0,
                    "bakery": 20.0, "dairy": 40.0, "beverages": 45.0}


def generate_suppliers(n: int = 200) -> list[SupplierConfig]:
    suppliers = []
    for i in range(n):
        region = np.random.choice(list(REGIONS.keys()), p=REGION_WEIGHTS)
        cfg = REGIONS[region]
        cat = np.random.choice(CATEGORIES)
        suppliers.append(SupplierConfig(
            supplier_id=f"SUP{i+1:04d}",
            name=fake.company(),
            warehouse_lat=round(np.random.uniform(*cfg["lat_range"]), 4),
            warehouse_lng=round(np.random.uniform(*cfg["lng_range"]), 4),
            category=cat,
            avg_weight_kg=CATEGORY_WEIGHTS[cat] + np.random.normal(0, 5),
        ))
    return suppliers


# --- Weather generation ---

def generate_weather(date: datetime, dest_lat: float) -> dict:
    """Generate realistic Canadian weather for a given date and latitude."""
    month = date.month
    # Northern latitudes get colder
    lat_factor = max(0, (dest_lat - 43.0) / 7.0)

    if month in [12, 1, 2]:  # winter
        temp = np.random.normal(-10 - lat_factor * 8, 6)
        snowfall = max(0, np.random.exponential(5 + lat_factor * 3))
        precip = snowfall * 0.8 + max(0, np.random.normal(1, 2))
        warning_prob = 0.15 + lat_factor * 0.1
    elif month in [3, 4, 11]:  # shoulder
        temp = np.random.normal(2 - lat_factor * 5, 5)
        snowfall = max(0, np.random.exponential(2))
        precip = max(0, np.random.normal(3, 3))
        warning_prob = 0.05
    elif month in [5, 6, 9, 10]:  # spring/fall
        temp = np.random.normal(12 - lat_factor * 3, 4)
        snowfall = 0.0
        precip = max(0, np.random.normal(4, 4))
        warning_prob = 0.02
    else:  # summer
        temp = np.random.normal(22 - lat_factor * 3, 4)
        snowfall = 0.0
        precip = max(0, np.random.normal(3, 5))
        warning_prob = 0.01

    wind = max(0, np.random.normal(15, 8))
    visibility = max(0.5, min(20, np.random.normal(15 - snowfall * 0.5, 3)))

    return {
        "temp_celsius": round(temp, 1),
        "precipitation_mm": round(precip, 1),
        "snowfall_cm": round(snowfall, 1),
        "wind_speed_kmh": round(wind, 1),
        "visibility_km": round(visibility, 1),
        "active_weather_warning": int(np.random.random() < warning_prob),
    }


# --- Delivery generation ---

def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Compute haversine distance between two points in km."""
    R = 6371
    dlat = np.radians(lat2 - lat1)
    dlng = np.radians(lng2 - lng1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlng / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def compute_ontime_probability(
    carrier: CarrierConfig,
    distance_km: float,
    weather: dict,
    stop_position: int,
    total_stops: int,
    hour: int,
    day_of_week: int,
    month: int,
    store: StoreConfig,
    category: str,
) -> float:
    """
    Compute realistic on-time probability based on multiple factors.
    This encodes the ground truth generating process for the synthetic data.
    """
    p = carrier.base_ontime_rate

    # Distance effect: longer routes = more delay risk
    if distance_km > 500:
        p -= 0.15
    elif distance_km > 200:
        p -= 0.08
    elif distance_km > 100:
        p -= 0.03

    # Weather effects (Canadian winter is dominant)
    if weather["snowfall_cm"] > 15:
        p -= 0.20
    elif weather["snowfall_cm"] > 5:
        p -= 0.10
    elif weather["snowfall_cm"] > 0:
        p -= 0.04

    if weather["temp_celsius"] < -20:
        p -= 0.08
    elif weather["temp_celsius"] < -10:
        p -= 0.04

    if weather["active_weather_warning"]:
        p -= 0.12

    if weather["wind_speed_kmh"] > 40:
        p -= 0.05

    # Weather x distance interaction
    if weather["snowfall_cm"] > 5 and distance_km > 200:
        p -= 0.08

    # Multi-stop cascade: later stops are riskier
    if total_stops > 1:
        cascade_penalty = 0.04 * (stop_position - 1)
        p -= cascade_penalty

    # Time of day effects
    if hour < 7:
        p -= 0.03  # early morning, less staff
    elif hour > 16:
        p -= 0.05  # end of day rush

    # Day of week
    if day_of_week == 0:  # Monday catch-up
        p -= 0.04
    elif day_of_week == 4:  # Friday rush
        p -= 0.03

    # Seasonal
    if month in [12, 1, 2]:
        p -= 0.05  # winter baseline penalty
    elif month == 12 and day_of_week >= 3:
        p -= 0.03  # holiday shipping rush

    # Store effects
    if store.dock_capacity <= 2:
        p -= 0.06  # congestion at small docks
    if not store.is_urban and distance_km > 300:
        p -= 0.05  # rural + long distance

    # Category effects
    if category == "frozen" and weather["temp_celsius"] > 25:
        p -= 0.04  # hot weather + frozen = loading delays
    if category == "produce":
        p += 0.02  # produce suppliers tend to be more punctual (perishable urgency)

    # Add noise
    p += np.random.normal(0, 0.05)

    return np.clip(p, 0.05, 0.98)


def generate_deliveries(
    stores: list[StoreConfig],
    carriers: list[CarrierConfig],
    suppliers: list[SupplierConfig],
    start_date: str = "2023-01-01",
    end_date: str = "2023-10-31",
    avg_daily_deliveries: int = 10000,
) -> pd.DataFrame:
    """Generate synthetic delivery records for the specified date range."""

    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    num_days = (end - start).days + 1

    records = []
    delivery_id = 1

    for day_offset in range(num_days):
        date = start + timedelta(days=day_offset)
        if date.weekday() == 6:  # no Sunday deliveries
            continue

        # Vary daily volume
        day_volume = int(avg_daily_deliveries * np.random.uniform(0.8, 1.2))
        # Weekend reduction
        if date.weekday() == 5:
            day_volume = int(day_volume * 0.4)

        for _ in range(day_volume):
            store = stores[np.random.randint(len(stores))]
            supplier = suppliers[np.random.randint(len(suppliers))]
            carrier = carriers[np.random.randint(len(carriers))]

            # Generate route: single stop or multi-stop
            is_multi_stop = np.random.random() < 0.45
            total_stops = np.random.choice([2, 3, 4, 5], p=[0.4, 0.3, 0.2, 0.1]) if is_multi_stop else 1
            stop_position = np.random.randint(1, total_stops + 1) if is_multi_stop else 1

            distance = haversine_km(
                supplier.warehouse_lat, supplier.warehouse_lng,
                store.lat, store.lng,
            )
            # Add realistic routing factor (roads aren't straight lines)
            distance *= np.random.uniform(1.2, 1.5)

            # Scheduled hour (6 AM to 6 PM, 2-hour slots)
            slot_start = np.random.choice([6, 8, 10, 12, 14, 16])
            scheduled_time = date.replace(hour=slot_start, minute=0)

            weather = generate_weather(date, store.lat)

            ontime_prob = compute_ontime_probability(
                carrier, distance, weather, stop_position, total_stops,
                slot_start, date.weekday(), date.month, store, supplier.category,
            )

            is_ontime = int(np.random.random() < ontime_prob)

            # Generate actual arrival time
            if is_ontime:
                delay_minutes = int(np.random.normal(0, 20))
                delay_minutes = np.clip(delay_minutes, -30, 110)  # within 2hr window
            else:
                delay_minutes = int(np.random.exponential(60) + 120)  # late by 2hr+

            actual_arrival = scheduled_time + timedelta(minutes=int(delay_minutes))

            # Dwell time at store dock
            base_dwell = 30 if supplier.category in ["general_merch", "beverages"] else 45
            dwell_minutes = int(max(15, np.random.normal(base_dwell, 10)))

            # Driver HOS (simulated — hours into shift)
            driver_hours_into_shift = round(np.random.uniform(1, 11), 1)

            records.append({
                "delivery_id": f"D{delivery_id:07d}",
                "date": date.strftime("%Y-%m-%d"),
                "scheduled_time": scheduled_time.strftime("%Y-%m-%d %H:%M"),
                "actual_arrival": actual_arrival.strftime("%Y-%m-%d %H:%M"),
                "delay_minutes": delay_minutes,
                "is_ontime": is_ontime,
                "store_id": store.store_id,
                "store_region": store.region,
                "store_lat": store.lat,
                "store_lng": store.lng,
                "store_is_urban": int(store.is_urban),
                "store_dock_capacity": store.dock_capacity,
                "store_receiving_window_hours": store.receiving_window_hours,
                "store_num_freezer_bays": store.num_freezer_bays,
                "store_volume_tier": store.volume_tier,
                "supplier_id": supplier.supplier_id,
                "supplier_category": supplier.category,
                "supplier_lat": supplier.warehouse_lat,
                "supplier_lng": supplier.warehouse_lng,
                "freight_weight_kg": round(max(5, supplier.avg_weight_kg + np.random.normal(0, 8)), 1),
                "carrier_id": carrier.carrier_id,
                "carrier_fleet_size": carrier.fleet_size,
                "carrier_integration_type": carrier.integration_type,
                "carrier_has_telematics": int(carrier.has_telematics),
                "route_distance_km": round(distance, 1),
                "is_multi_stop": int(is_multi_stop),
                "total_stops": total_stops,
                "stop_position": stop_position,
                "load_type": "LTL" if is_multi_stop else "FTL",
                "dwell_time_minutes": dwell_minutes,
                "driver_hours_into_shift": driver_hours_into_shift,
                "day_of_week": date.weekday(),
                "hour_of_day": slot_start,
                "month": date.month,
                "is_holiday_week": int(date.month == 12 and date.day > 18)
                or int(date.month == 7 and 1 <= date.day <= 7)
                or int(date.month == 9 and date.day <= 7),
                "is_month_end": int(date.day >= 28),
                **weather,
            })
            delivery_id += 1

        if day_offset % 30 == 0:
            print(f"Generated {len(records):,} records through {date.strftime('%Y-%m-%d')}")

    df = pd.DataFrame(records)
    print(f"\nTotal records: {len(df):,}")
    print(f"On-time rate: {df['is_ontime'].mean():.1%}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    return df


def main():
    print("Generating stores...")
    stores = generate_stores(420)

    print("Generating carriers...")
    carriers = generate_carriers()

    print("Generating suppliers...")
    suppliers = generate_suppliers(200)

    print("Generating deliveries (this may take a minute)...")
    df = generate_deliveries(
        stores, carriers, suppliers,
        start_date="2023-01-01",
        end_date="2023-10-31",
        avg_daily_deliveries=1200,  # ~3.65M/yr ÷ 365 ≈ 10K, but we scale down for prototype
    )

    output_path = "data/deliveries.parquet"
    df.to_parquet(output_path, index=False)
    print(f"\nSaved to {output_path}")

    # Also save entity tables
    pd.DataFrame([vars(s) for s in stores]).to_parquet("data/stores.parquet", index=False)
    pd.DataFrame([vars(c) for c in carriers]).to_parquet("data/carriers.parquet", index=False)
    pd.DataFrame([vars(s) for s in suppliers]).to_parquet("data/suppliers.parquet", index=False)
    print("Saved entity tables (stores, carriers, suppliers)")


if __name__ == "__main__":
    main()
