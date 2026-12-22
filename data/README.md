# Data

There are no data files. Everything is synthetic and generated in code from fixed random seeds, so each run gives the same result.

| Data | Generated in | Contents |
|---|---|---|
| City | `src/delivery_radius/city.py`, `make_city` | 600 demand zones, 24 stores with capacity and appeal, road distances |
| Past deliveries | `src/delivery_radius/city.py`, `simulate_deliveries` | 20,000 deliveries: zone, store, km, cost |
| Test regions | `src/delivery_radius/experiment.py`, `make_regions` | 40 regions with size, distance and cost level |

The numbers do not come from any company. Costs are in made-up currency units.
