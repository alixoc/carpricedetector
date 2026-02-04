from __future__ import annotations

# Base numeric inputs the user will provide
BASE_FEATURES = ["engine-size", "horsepower", "curb-weight", "city-mpg", "highway-mpg"]

# Engineered features (domain-based)
ENGINEERED = [
    {"name": "hp_per_weight", "description": "horsepower / curb-weight (power-to-weight proxy)"},
    {"name": "engine_per_weight", "description": "engine-size / curb-weight (engine size relative to weight)"},
    {"name": "mpg_avg", "description": "(city-mpg + highway-mpg) / 2 (overall fuel efficiency)"},
    {"name": "mpg_gap", "description": "highway-mpg - city-mpg (efficiency difference)"},
]


def all_feature_names() -> list[str]:
    return BASE_FEATURES + [f["name"] for f in ENGINEERED]


def make_full_feature_row(base_values_in_order: list[float]) -> list[float]:
    """
    Input order must match BASE_FEATURES.
    Returns full row: base + engineered features (in fixed order).
    """
    engine_size, horsepower, curb_weight, city_mpg, highway_mpg = base_values_in_order

    if curb_weight <= 0:
        raise ValueError("curb-weight must be > 0")
    if horsepower <= 0:
        raise ValueError("horsepower must be > 0")

    hp_per_weight = horsepower / curb_weight
    engine_per_weight = engine_size / curb_weight
    mpg_avg = (city_mpg + highway_mpg) / 2.0
    mpg_gap = highway_mpg - city_mpg

    return base_values_in_order + [hp_per_weight, engine_per_weight, mpg_avg, mpg_gap]