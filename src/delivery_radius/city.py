"""Synthetic city: demand zones, stores and a history of deliveries. No real data."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

DETOUR = 1.3  # road distance / straight-line distance

# True cost of a delivery (currency units). The models never see these values,
# only the noisy deliveries generated from them.
TRUE_BASE, TRUE_PER_KM, TRUE_PER_KM2, COST_NOISE = 1.60, 0.38, 0.035, 0.60


@dataclass(frozen=True)
class City:
    zones: pd.DataFrame  # x, y, demand (orders per day)
    stores: pd.DataFrame  # x, y, capacity (orders per day), appeal
    distance: np.ndarray  # road km, zones x stores


def make_city(seed: int = 7, n_zones: int = 600, n_stores: int = 24,
              size_km: float = 24.0, orders_per_day: float = 6000.0) -> City:
    rng = np.random.default_rng(seed)

    # Demand: five dense districts plus a thin spread over the whole city.
    centres = rng.uniform(0.2 * size_km, 0.8 * size_km, (5, 2))
    n_dense = int(0.75 * n_zones)
    dense = centres[rng.integers(0, 5, n_dense)] + rng.normal(0, 0.09 * size_km, (n_dense, 2))
    sparse = rng.uniform(0, size_km, (n_zones - n_dense, 2))
    xy = np.clip(np.vstack([dense, sparse]), 0, size_km)
    demand = rng.lognormal(0, 0.6, n_zones)
    demand[n_dense:] *= 0.5
    demand *= orders_per_day / demand.sum()
    zones = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "demand": demand})

    # Stores sit near demand, with 35% spare capacity in total.
    picked = rng.choice(n_zones, n_stores, replace=False, p=demand / demand.sum())
    store_xy = np.clip(xy[picked] + rng.normal(0, 0.8, (n_stores, 2)), 0, size_km)
    capacity = rng.lognormal(0, 0.3, n_stores)
    capacity *= 1.35 * orders_per_day / capacity.sum()
    stores = pd.DataFrame({"x": store_xy[:, 0], "y": store_xy[:, 1], "capacity": capacity,
                           "appeal": rng.lognormal(0, 0.5, n_stores)})

    gap = xy[:, None, :] - store_xy[None, :, :]
    return City(zones, stores, DETOUR * np.sqrt((gap**2).sum(axis=2)))


def true_cost(km):
    return TRUE_BASE + TRUE_PER_KM * km + TRUE_PER_KM2 * km**2


def simulate_deliveries(city: City, shares: np.ndarray, n: int = 20_000, seed: int = 11) -> pd.DataFrame:
    """Sample past deliveries. `shares` is orders per day from each zone to each store."""
    rng = np.random.default_rng(seed)
    p = (shares / shares.sum()).ravel()
    zone, store = np.unravel_index(rng.choice(p.size, n, p=p), shares.shape)
    km = city.distance[zone, store]
    cost = np.maximum(true_cost(km) + rng.normal(0, COST_NOISE, n), 0.5)
    return pd.DataFrame({"zone": zone, "store": store, "km": km, "cost": cost})
