"""Matched regional test: pair similar regions, change the radius in one of each pair."""
import numpy as np
import pandas as pd
from scipy import stats

COVARIATES = ["log_orders", "cost_per_order", "avg_km"]


def make_regions(n: int = 40, seed: int = 21) -> pd.DataFrame:
    """Synthetic regions. Growth in cost depends on size, so unlike regions drift apart."""
    rng = np.random.default_rng(seed)
    log_orders = rng.normal(5.5, 0.6, n)
    avg_km = rng.normal(4.0, 0.6, n)
    size = (log_orders - 5.5) / 0.6
    return pd.DataFrame({
        "log_orders": log_orders,
        "avg_km": avg_km,
        "cost_per_order": true_level(avg_km) + rng.normal(0, 0.15, n),
        "drift": 0.10 * size + rng.normal(0, 0.03, n),
    })


def true_level(avg_km):
    return 1.6 + 0.55 * avg_km


def match_pairs(regions: pd.DataFrame) -> list[tuple[int, int]]:
    """Greedy nearest-neighbour pairs on standardised pre-test covariates."""
    if len(regions) % 2:
        raise ValueError("Need an even number of regions")
    z = regions[COVARIATES]
    z = ((z - z.mean()) / z.std()).to_numpy()
    gap = np.sqrt(((z[:, None] - z[None]) ** 2).sum(axis=2))
    free, pairs = set(range(len(z))), []
    i, j = np.triu_indices(len(z), 1)
    for k in np.argsort(gap[i, j]):
        a, b = int(i[k]), int(j[k])
        if a in free and b in free:
            pairs.append((a, b))
            free -= {a, b}
    return pairs


def random_pairs(regions: pd.DataFrame, seed: int) -> list[tuple[int, int]]:
    order = np.random.default_rng(seed).permutation(len(regions))
    return [(int(a), int(b)) for a, b in order.reshape(-1, 2)]


def run_test(regions: pd.DataFrame, pairs, effect: float, seed: int,
             pre_weeks: int = 8, test_weeks: int = 6, noise: float = 0.20) -> pd.DataFrame:
    """Simulate weekly cost per order and return one difference-in-differences per pair."""
    rng = np.random.default_rng(seed)
    level, drift = regions["cost_per_order"].to_numpy(), regions["drift"].to_numpy()
    pre = level + rng.normal(0, noise / np.sqrt(pre_weeks), len(regions))
    post = level + drift + rng.normal(0, noise / np.sqrt(test_weeks), len(regions))
    rows = []
    for a, b in pairs:
        treated, control = (a, b) if rng.random() < 0.5 else (b, a)
        change_t = post[treated] + effect - pre[treated]
        change_c = post[control] - pre[control]
        rows.append({"treated": treated, "control": control, "effect": change_t - change_c})
    return pd.DataFrame(rows)


def analyse(pair_effects: np.ndarray, n_flips: int = 5000, seed: int = 0) -> dict:
    """Mean effect, 95% t interval over pairs, and a sign-flip randomisation p-value."""
    d = np.asarray(pair_effects, dtype=float)
    mean, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    half = stats.t.ppf(0.975, len(d) - 1) * se
    flips = np.random.default_rng(seed).choice([-1, 1], (n_flips, len(d)))
    extreme = np.abs((flips * d).mean(axis=1)) >= abs(mean) - 1e-12
    return {"effect": float(mean), "ci_low": float(mean - half), "ci_high": float(mean + half),
            "p_value": float((extreme.sum() + 1) / (n_flips + 1))}


def operating_characteristics(regions: pd.DataFrame, pairs_for, effect: float, n_sims: int = 1000) -> dict:
    """Repeat the test many times: how often is it wrong with no effect, and right with one?"""
    def results(true_effect):
        runs = [run_test(regions, pairs_for(i), true_effect, seed=1000 + i)["effect"].to_numpy()
                for i in range(n_sims)]
        d = np.array(runs)
        se = d.std(axis=1, ddof=1) / np.sqrt(d.shape[1])
        half = stats.t.ppf(0.975, d.shape[1] - 1) * se
        mean = d.mean(axis=1)
        return mean, half

    null_mean, null_half = results(0.0)
    mean, half = results(effect)
    return {
        "false_positive_rate": float((np.abs(null_mean) > null_half).mean()),
        "power": float((np.abs(mean) > half).mean()),
        "ci_coverage": float((np.abs(mean - effect) <= half).mean()),
        "avg_ci_half_width": float(half.mean()),
    }
