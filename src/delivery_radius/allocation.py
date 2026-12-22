"""Linear programme: which store should serve which zone."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pulp

from .city import City
from .cost import CostCurve


@dataclass(frozen=True)
class Allocation:
    orders: np.ndarray  # orders per day, zones x stores
    capacity_value: np.ndarray  # saving per day from one extra order of capacity, per store

    def store_radius(self, city: City, share: float = 1.0) -> pd.Series:
        """Distance within which each store delivers `share` of its allocated orders."""
        radii = []
        for s in range(self.orders.shape[1]):
            order = np.argsort(city.distance[:, s])
            filled = np.cumsum(self.orders[order, s])
            if filled[-1] < 1e-6:
                radii.append(0.0)
                continue
            radii.append(city.distance[order, s][np.searchsorted(filled, share * filled[-1] - 1e-9)])
        return pd.Series(radii, name="radius_km")


def allocate(city: City, curve: CostCurve, max_radius_km: float, min_coverage: float) -> Allocation:
    """Minimise delivery cost.

    Subject to: each zone gets at most its demand, each store stays within capacity,
    no delivery is longer than the radius, and total coverage meets the minimum.
    """
    demand = city.zones["demand"].to_numpy()
    capacity = city.stores["capacity"].to_numpy()
    pairs = [tuple(map(int, p)) for p in np.argwhere(city.distance <= max_radius_km)]
    cost = curve(city.distance)

    model = pulp.LpProblem("delivery_allocation", pulp.LpMinimize)
    x = {p: pulp.LpVariable(f"x_{p[0]}_{p[1]}", lowBound=0) for p in pairs}
    by_zone, by_store = {}, {}
    for (z, s), var in x.items():
        by_zone.setdefault(z, []).append(var)
        by_store.setdefault(s, []).append(var)

    model += pulp.lpSum(float(cost[p]) * var for p, var in x.items())
    for z, variables in by_zone.items():
        model += pulp.lpSum(variables) <= float(demand[z]), f"demand_{z}"
    for s, variables in by_store.items():
        model += pulp.lpSum(variables) <= float(capacity[s]), f"capacity_{s}"
    model += pulp.lpSum(x.values()) >= float(min_coverage * demand.sum()), "coverage"

    model.solve(pulp.HiGHS(msg=False))
    if pulp.LpStatus[model.status] != "Optimal":
        raise ValueError(
            f"No allocation covers {min_coverage:.1%} within {max_radius_km} km "
            f"and store capacity (solver: {pulp.LpStatus[model.status]})")

    orders = np.zeros_like(city.distance)
    for p, var in x.items():
        orders[p] = max(var.value() or 0.0, 0.0)
    value = np.array([-(model.constraints[f"capacity_{s}"].pi or 0.0) if s in by_store else 0.0
                      for s in range(len(capacity))])
    return Allocation(orders, value)
