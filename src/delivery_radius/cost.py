"""Cost per delivery as a function of distance."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CostCurve:
    base: float
    per_km: float
    per_km2: float

    def __call__(self, km):
        return self.base + self.per_km * km + self.per_km2 * km**2

    def break_even_km(self, income_per_order: float) -> float:
        """Distance where delivery cost equals what the order earns before delivery."""
        spare = income_per_order - self.base
        if spare <= 0:
            return 0.0
        if self.per_km2 <= 1e-12:
            return spare / self.per_km if self.per_km > 0 else float("inf")
        root = np.sqrt(self.per_km**2 + 4 * self.per_km2 * spare)
        return float((root - self.per_km) / (2 * self.per_km2))


def fit_cost_curve(deliveries: pd.DataFrame) -> CostCurve:
    km = deliveries["km"].to_numpy()
    design = np.column_stack([np.ones_like(km), km, km**2])
    coef, *_ = np.linalg.lstsq(design, deliveries["cost"].to_numpy(), rcond=None)
    return CostCurve(*map(float, coef))


def holdout_error(deliveries: pd.DataFrame, test_share: float = 0.2, seed: int = 3) -> dict:
    """Mean absolute error on unseen deliveries, next to a flat-average baseline."""
    test = deliveries.sample(frac=test_share, random_state=seed)
    train = deliveries.drop(test.index)
    curve = fit_cost_curve(train)
    return {
        "mae_curve": float((test["cost"] - curve(test["km"])).abs().mean()),
        "mae_flat_average": float((test["cost"] - train["cost"].mean()).abs().mean()),
    }
