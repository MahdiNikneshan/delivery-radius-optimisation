"""What happens to coverage and cost when every store uses the same radius."""
import numpy as np
import pandas as pd

from .city import City
from .cost import CostCurve

DISTANCE_AVERSION = 0.15  # how strongly customers prefer a closer store


def customer_choice(city: City, radius_km: float) -> np.ndarray:
    """Orders per day by zone and store when customers pick any store that delivers to them.

    Customers choose by appeal and, only weakly, by distance. That is why a large
    radius raises cost: it lets people order from stores far away.
    """
    in_reach = city.distance <= radius_km
    weight = city.stores["appeal"].to_numpy() * np.exp(-DISTANCE_AVERSION * city.distance) * in_reach
    total = weight.sum(axis=1, keepdims=True)
    share = np.divide(weight, total, out=np.zeros_like(weight), where=total > 0)
    return share * city.zones["demand"].to_numpy()[:, None]


def summarise(city: City, orders: np.ndarray, curve: CostCurve, income_per_order: float) -> dict:
    served = orders.sum()
    cost = (orders * curve(city.distance)).sum()
    over = np.maximum(orders.sum(axis=0) - city.stores["capacity"].to_numpy(), 0).sum()
    return {
        "coverage": served / city.zones["demand"].sum(),
        "orders_per_day": served,
        "avg_km": (orders * city.distance).sum() / served if served else np.nan,
        "cost_per_order": cost / served if served else np.nan,
        "contribution_per_day": served * income_per_order - cost,
        "orders_over_capacity": over,
    }


def radius_table(city: City, curve: CostCurve, income_per_order: float, radii) -> pd.DataFrame:
    rows = [{"radius_km": r, **summarise(city, customer_choice(city, r), curve, income_per_order)}
            for r in radii]
    return pd.DataFrame(rows)


def minimum_radius(table: pd.DataFrame, coverage_target: float) -> float:
    """Smallest radius in the table that still reaches the coverage target."""
    ok = table.loc[table["coverage"] >= coverage_target, "radius_km"]
    if ok.empty:
        raise ValueError(f"No radius in the table reaches {coverage_target:.0%} coverage")
    return float(ok.min())
