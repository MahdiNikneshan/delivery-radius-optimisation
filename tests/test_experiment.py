import numpy as np
import pytest

from delivery_radius.experiment import (COVARIATES, analyse, make_regions, match_pairs,
                                        operating_characteristics, random_pairs, run_test)


def test_every_region_is_in_exactly_one_pair():
    pairs = match_pairs(make_regions(40))
    assert sorted(r for pair in pairs for r in pair) == list(range(40))


def test_matched_pairs_are_more_alike_than_random_pairs():
    regions = make_regions(40)
    z = ((regions[COVARIATES] - regions[COVARIATES].mean()) / regions[COVARIATES].std()).to_numpy()

    def gap(pairs):
        return np.mean([np.linalg.norm(z[a] - z[b]) for a, b in pairs])

    assert gap(match_pairs(regions)) < 0.7 * gap(random_pairs(regions, 0))


def test_analysis_on_known_numbers():
    result = analyse(np.array([-1.0, -1.2, -0.8, -1.1, -0.9, -1.0, -1.0, -1.0]))
    assert result["effect"] == pytest.approx(-1.0)
    assert result["ci_low"] < -1.0 < result["ci_high"] < 0
    assert result["p_value"] < 0.02
    assert analyse(np.array([-1.0, 1.0, -0.5, 0.5]))["p_value"] > 0.5


def test_error_rate_and_interval_are_honest():
    regions = make_regions(40)
    pairs = match_pairs(regions)
    oc = operating_characteristics(regions, lambda i: pairs, effect=-0.3, n_sims=600)
    assert 0.02 < oc["false_positive_rate"] < 0.085
    assert oc["power"] > 0.9


def test_effect_is_recovered():
    regions = make_regions(40)
    effects = run_test(regions, match_pairs(regions), effect=-0.5, seed=1)["effect"]
    assert effects.mean() == pytest.approx(-0.5, abs=0.15)


def test_odd_number_of_regions_is_rejected():
    with pytest.raises(ValueError, match="even"):
        match_pairs(make_regions(5))
