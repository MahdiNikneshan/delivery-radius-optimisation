import numpy as np
import pandas as pd
import pytest

from delivery_radius.city import City, make_city


@pytest.fixture(scope="session")
def city():
    return make_city(n_zones=120, n_stores=8, orders_per_day=1000)


@pytest.fixture
def tiny():
    """Two zones, two stores. Store 0 is close to both zones but can serve only 10 orders."""
    zones = pd.DataFrame({"x": [0, 0], "y": [0, 0], "demand": [10.0, 10.0]})
    stores = pd.DataFrame({"x": [0, 0], "y": [0, 0], "capacity": [10.0, 20.0], "appeal": [1.0, 1.0]})
    return City(zones, stores, np.array([[1.0, 2.0], [1.0, 5.0]]))
