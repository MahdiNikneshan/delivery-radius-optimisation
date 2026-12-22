import numpy as np
import pandas as pd
import pytest

from delivery_radius import city as city_module
from delivery_radius.cost import CostCurve, fit_cost_curve
from delivery_radius.radius import customer_choice, minimum_radius, radius_table

CURVE = CostCurve(1.6, 0.4, 0.03)


def test_fit_recovers_the_true_curve(city):
    deliveries = city_module.simulate_deliveries(city, customer_choice(city, 12.0))
    curve = fit_cost_curve(deliveries)
    km = np.array([1.0, 4.0, 8.0])
    assert curve(km) == pytest.approx(city_module.true_cost(km), abs=0.1)


@pytest.mark.parametrize("curve", [CURVE, CostCurve(1.6, 0.4, 0.0)])
def test_cost_equals_income_at_break_even(curve):
    assert curve(curve.break_even_km(5.5)) == pytest.approx(5.5)


def test_no_break_even_when_base_cost_is_above_income():
    assert CURVE.break_even_km(1.0) == 0.0


def test_customers_only_order_from_stores_that_reach_them(city):
    orders = customer_choice(city, 4.0)
    assert orders[city.distance > 4.0].sum() == 0
    reached = (city.distance <= 4.0).any(axis=1)
    assert orders.sum(axis=1) == pytest.approx(np.where(reached, city.zones["demand"], 0))


def test_larger_radius_covers_more_and_costs_more_per_order(city):
    table = radius_table(city, CURVE, 5.5, [2, 4, 6, 8, 10])
    assert table["coverage"].is_monotonic_increasing
    assert table["cost_per_order"].is_monotonic_increasing


def test_minimum_radius_is_the_smallest_that_meets_the_target():
    table = pd.DataFrame({"radius_km": [1.0, 2.0, 3.0], "coverage": [0.5, 0.95, 0.99]})
    assert minimum_radius(table, 0.95) == 2.0
    with pytest.raises(ValueError, match="No radius"):
        minimum_radius(table, 0.999)
