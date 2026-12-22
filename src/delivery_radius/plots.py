"""Figures for the README and the notebook."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlelocation": "left",
    "axes.titlesize": 11, "axes.titleweight": "bold", "lines.linewidth": 2, "lines.solid_capstyle": "round",
})


def _dot(ax, x, y, color=BLUE):
    ax.plot([x], [y], "o", ms=8, color=color, mec=SURFACE, mew=1.5, zorder=5)


def cost_curve(r, income):
    fig, ax = plt.subplots(figsize=(7, 4))
    d = r["deliveries"].sample(1500, random_state=0)
    km = np.linspace(0, 12, 200)
    limit = r["curve"].break_even_km(income)
    ax.scatter(d["km"], d["cost"], s=7, color=BLUE, alpha=0.18, lw=0, label="Simulated deliveries (sample)")
    ax.plot(km, r["curve"](km), color=BLUE, label="Fitted cost curve")
    ax.axhline(income, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.text(0.1, income + 0.12, f"Income per order: {income:.2f}", color=MUTED)
    _dot(ax, limit, income)
    ax.annotate(f"Break-even at {limit:.1f} km", (limit, income), (8, -16), textcoords="offset points")
    ax.set(xlim=(0, 12), ylim=(0, None), xlabel="Delivery distance (km)", ylabel="Cost per delivery",
           title="Long deliveries cost more than they earn")
    ax.legend(frameon=False, loc="lower right")
    return fig


def radius_tradeoff(r, current, target):
    t, best = r["table"], r["best_radius"]
    fig, (top, low) = plt.subplots(2, 1, figsize=(7, 5.6), sharex=True)
    at = t.set_index("radius_km")
    top.plot(t["radius_km"], 100 * t["coverage"], color=BLUE)
    top.axhline(100 * target, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    top.text(1.05, 100 * target + 2.5, f"Target: {target:.0%}", color=MUTED)
    top.set(ylabel="Demand covered (%)", ylim=(0, 108), title="Coverage flattens out as the radius grows")
    low.plot(t["radius_km"], t["cost_per_order"], color=BLUE)
    low.set(ylabel="Cost per order", ylim=(0, None), xlabel="Delivery radius, same for every store (km)",
            title="Cost per order keeps rising")
    for radius, name in ((best, "Smallest"), (current, "Current")):
        _dot(top, radius, 100 * at.loc[radius, "coverage"])
        _dot(low, radius, at.loc[radius, "cost_per_order"])
        top.annotate(f"{name}: {radius:g} km\n{at.loc[radius, 'coverage']:.1%} covered",
                     (radius, 100 * at.loc[radius, "coverage"]), (0, -38), textcoords="offset points",
                     ha="center")
        low.annotate(f"{at.loc[radius, 'cost_per_order']:.2f}", (radius, at.loc[radius, "cost_per_order"]),
                     (0, -18), textcoords="offset points", ha="center")
    fig.tight_layout()
    return fig


def city_map(r):
    city, plan = r["city"], r["plan"]
    radii = plan.store_radius(city, 0.95)
    fig, ax = plt.subplots(figsize=(6.6, 6.6))
    ax.scatter(city.zones["x"], city.zones["y"], s=2.2 * city.zones["demand"], color="#9dc8f7", lw=0,
               label="Demand zone (size = orders)")
    for (x, y), km in zip(city.stores[["x", "y"]].to_numpy(), radii):
        # Road km back to straight-line km, so the circle fits the map.
        ax.add_patch(plt.Circle((x, y), km / 1.3, fc=ORANGE, ec=ORANGE, alpha=0.10, lw=0))
        ax.add_patch(plt.Circle((x, y), km / 1.3, fc="none", ec=ORANGE, alpha=0.7, lw=1))
    ax.scatter(city.stores["x"], city.stores["y"], s=60, color=ORANGE, ec=SURFACE, lw=1.5, zorder=5,
               label="Store and its recommended radius")
    ax.set(aspect="equal", xlabel="km", ylabel="km", title="Each store gets its own radius (synthetic city)")
    ax.grid(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2)
    return fig


def test_effects(r):
    d, res = r["pair_effects"]["effect"].sort_values().to_numpy(), r["test"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.axvspan(res["ci_low"], res["ci_high"], color=BLUE, alpha=0.12, lw=0, label="95% interval of the average")
    ax.axvline(res["effect"], color=BLUE, label=f"Average effect: {res['effect']:.2f}")
    ax.axvline(0, color=MUTED, lw=1)
    ax.plot(d, range(1, len(d) + 1), "o", ms=8, color=BLUE, mec=SURFACE, mew=1.5, label="One matched pair")
    ax.set(xlabel="Change in cost per order, treated minus control", ylabel="Matched pair (sorted)", yticks=[],
           xlim=(min(d.min() * 1.1, -0.1), 0.12), title="Simulated test: cost fell in the treated regions")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    return fig


def save_all(r, folder, current, target, income):
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    figures = {"cost_curve": cost_curve(r, income), "radius_tradeoff": radius_tradeoff(r, current, target),
               "city_map": city_map(r), "regional_test": test_effects(r)}
    for name, fig in figures.items():
        fig.savefig(folder / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
