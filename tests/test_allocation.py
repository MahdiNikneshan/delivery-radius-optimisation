import numpy as np
import pytest

from delivery_radius.allocation import allocate
from delivery_radius.cost import CostCurve

KM = CostCurve(0.0, 1.0, 0.0)  # cost equals distance, so answers can be checked by hand


def test_known_optimum(tiny):
    # Store 0 has room for one zone. Giving it zone 1 costs 10*1 + 10*2 = 30, the other way costs 60.
    plan = allocate(tiny, KM, max_radius_km=6, min_coverage=1.0)
    assert plan.orders == pytest.approx(np.array([[0, 10], [10, 0]]))


def test_capacity_value_is_the_saving_from_one_more_order(tiny):
    plan = allocate(tiny, KM, 6, 1.0)
    before = (plan.orders * tiny.distance).sum()
    tiny.stores.loc[0, "capacity"] += 1
    after = (allocate(tiny, KM, 6, 1.0).orders * tiny.distance).sum()
    assert plan.capacity_value[0] == pytest.approx(before - after)
    assert plan.capacity_value[1] == pytest.approx(0)


def test_constraints_hold(city):
    curve = CostCurve(1.6, 0.4, 0.03)
    plan = allocate(city, curve, 6.0, 0.5)
    assert (plan.orders.sum(axis=1) <= city.zones["demand"] + 1e-6).all()
    assert (plan.orders.sum(axis=0) <= city.stores["capacity"] + 1e-6).all()
    assert plan.orders[city.distance > 6.0].sum() == 0
    assert plan.orders.sum() >= 0.5 * city.zones["demand"].sum() - 1e-6
    assert (plan.store_radius(city) <= 6.0).all()


def test_impossible_target_raises(tiny):
    with pytest.raises(ValueError, match="No allocation"):
        allocate(tiny, KM, max_radius_km=0.5, min_coverage=1.0)
    with pytest.raises(ValueError, match="No allocation"):
        allocate(tiny, KM, max_radius_km=1.5, min_coverage=1.0)  # in reach, but over capacity
