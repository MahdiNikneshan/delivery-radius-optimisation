"""Run the full analysis: python -m delivery_radius.run"""
import json
from pathlib import Path

import numpy as np

from . import plots
from .allocation import allocate
from .city import make_city, simulate_deliveries
from .cost import fit_cost_curve, holdout_error
from .experiment import analyse, make_regions, match_pairs, operating_characteristics, random_pairs, run_test
from .radius import customer_choice, minimum_radius, radius_table, summarise

CURRENT_RADIUS = 10.0
COVERAGE_TARGET = 0.95
INCOME_PER_ORDER = 5.50  # margin plus delivery fee, before delivery cost
RADII = np.round(np.arange(1.0, 12.01, 0.25), 2)


def analysis() -> dict:
    city = make_city()
    today = customer_choice(city, CURRENT_RADIUS)
    deliveries = simulate_deliveries(city, today)
    curve = fit_cost_curve(deliveries)

    table = radius_table(city, curve, INCOME_PER_ORDER, RADII)
    best = minimum_radius(table, COVERAGE_TARGET)
    choice = customer_choice(city, best)

    # Same number of orders as customer choice at that radius, so the costs compare fairly.
    coverage = float(choice.sum() / city.zones["demand"].sum())
    plan = allocate(city, curve, best, coverage)

    before = summarise(city, today, curve, INCOME_PER_ORDER)
    after = summarise(city, choice, curve, INCOME_PER_ORDER)
    optimised = summarise(city, plan.orders, curve, INCOME_PER_ORDER)

    regions = make_regions()
    pairs = match_pairs(regions)
    effect = after["cost_per_order"] - before["cost_per_order"]
    pair_effects = run_test(regions, pairs, effect, seed=5)
    return {
        "city": city, "deliveries": deliveries, "curve": curve, "table": table, "best_radius": best,
        "plan": plan, "scenarios": {"current": before, "smaller_radius": after, "optimised": optimised},
        "pair_effects": pair_effects, "true_effect": effect,
        "test": analyse(pair_effects["effect"].to_numpy()),
        "matched": operating_characteristics(regions, lambda i: pairs, effect),
        "unmatched": operating_characteristics(regions, lambda i: random_pairs(regions, i), effect),
        "weak_effect_power": operating_characteristics(regions, lambda i: pairs, -0.05)["power"],
    }


def metrics(r: dict) -> dict:
    """The numbers quoted in the README."""
    value = r["plan"].capacity_value
    return {
        "cost_curve": vars(r["curve"]), "cost_model_error": holdout_error(r["deliveries"]),
        "break_even_km": r["curve"].break_even_km(INCOME_PER_ORDER),
        "current_radius_km": CURRENT_RADIUS, "minimum_radius_km": r["best_radius"],
        "scenarios": r["scenarios"],
        "store_radius_km": r["plan"].store_radius(r["city"], 0.95).describe()[["min", "50%", "max"]].to_dict(),
        "stores_at_capacity": int((value > 1e-6).sum()), "max_capacity_value": float(value.max()),
        "test": {"true_effect": r["true_effect"], **r["test"], "matched": r["matched"],
                 "unmatched": r["unmatched"], "power_for_0.05_effect": r["weak_effect_power"]},
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    result = analysis()
    plots.save_all(result, root / "figures", CURRENT_RADIUS, COVERAGE_TARGET, INCOME_PER_ORDER)
    text = json.dumps(metrics(result), indent=2, default=float)
    (root / "figures" / "metrics.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
