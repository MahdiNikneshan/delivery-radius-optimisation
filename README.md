# Delivery radius optimisation

How far should each store deliver? A radius that is too large brings long trips that cost more than they earn. A radius that is too small leaves customers without service. This project finds the balance and shows how to test the change before rolling it out.

**All data is synthetic.** The results below describe a simulated city, not a real company.

![Coverage and cost by radius](figures/radius_tradeoff.png)

## Approach

1. **Cost to serve.** Fit delivery cost against distance on past deliveries, and find the distance where an order stops earning money.
2. **Minimum radius.** Find the smallest radius that still covers 95% of demand.
3. **Allocation.** Use a linear programme (PuLP with the HiGHS solver) to decide which store serves which zone, within store capacity. This also gives each store its own radius.
4. **Regional test.** Pair similar regions, change the radius in one region of each pair, and measure the difference.

## Results on the synthetic city

600 demand zones, 24 stores, 6,000 orders per day.

| | Current radius (10 km) | Smaller radius (5.75 km) | Smaller radius + allocation |
|---|---|---|---|
| Demand covered | 99.5% | 95.7% | 95.7% |
| Average distance | 5.2 km | 3.5 km | 2.2 km |
| Cost per order | 4.72 | 3.43 | 2.66 |
| Orders above store capacity, per day | 901 | 853 | 0 |

- A delivery breaks even at 6.4 km. The cost curve predicts unseen deliveries with an average error of 0.48, against 1.60 for a flat average.
- The smaller radius cuts cost per order by 27%, but loses about 225 orders per day.
- Profit alone would point to a 3.25 km radius, which covers only 81% of demand. The coverage target is a business choice, not a result of the model.
- 10 of the 24 stores are full in the best allocation. Room for one more order at the tightest store saves 1.40 per day.

![Recommended radius per store](figures/city_map.png)

### Regional test

The simulated test uses 40 regions in 20 matched pairs. The true effect was set to -1.29 per order, and the test estimated -1.25 (95% interval -1.34 to -1.15).

Over 1,000 repeated simulations with no real effect, the test gave a false alarm 4.6% of the time, close to the intended 5%. Matching made the interval about 14% narrower than random pairs. The test is weak for small changes: it finds a true effect of 0.05 only about 1 time in 5.

This shows that the test method works on a known effect. It does not show that the policy would work in a real city.

## Run it

You need Python 3.10 or newer.

```bash
make setup      # virtual environment and packages
make run        # full analysis, writes figures/ and figures/metrics.json
make test       # unit tests
make notebook   # re-run the walkthrough notebook
```

Start with [notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb) for the full story.

## Structure

| Path | Contents |
|---|---|
| `src/delivery_radius/city.py` | Synthetic city and past deliveries |
| `src/delivery_radius/cost.py` | Cost curve and break-even distance |
| `src/delivery_radius/radius.py` | Coverage and cost for each radius |
| `src/delivery_radius/allocation.py` | Linear programme and store radii |
| `src/delivery_radius/experiment.py` | Matching, simulated test and its error rates |
| `tests/` | Unit tests, including a small case solved by hand |
| `data/README.md` | Where the data comes from |

## Limitations

- Distance is straight-line distance times 1.3. A real project needs travel times by hour.
- Demand is fixed. In reality some customers would switch stores or stop ordering when the radius changes.
- The allocation assumes customers accept the store they are given. The real saving would lie between the last two columns of the table.
- Each delivery is costed on its own. Combining orders in one trip would lower the cost of longer distances.
- The simulated history has the same shape as the fitted cost curve, so real data would fit less well.

## Stack

Python, NumPy, pandas, SciPy, PuLP, HiGHS, matplotlib, pytest
