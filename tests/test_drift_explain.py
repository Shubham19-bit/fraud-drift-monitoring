import numpy as np
import pytest

from fraudmon.experiments.baf_drift_explain import feature_shift


def test_no_shift_psi_is_near_noise_floor():
    rng = np.random.default_rng(0)
    out = feature_shift(rng.normal(size=50_000), rng.normal(size=20_000))
    assert out["psi"] < 3 * out["noise_floor"]
    assert out["noise_floor"] == pytest.approx(9 * (1 / 20_000 + 1 / 50_000))


def test_shift_gives_psi_far_above_floor_and_proportions_sum_to_one():
    rng = np.random.default_rng(1)
    out = feature_shift(rng.normal(size=50_000), rng.normal(loc=0.5, size=20_000))
    assert out["psi"] > 50 * out["noise_floor"]
    assert sum(out["ref_prop"]) == pytest.approx(1.0)
    assert sum(out["new_prop"]) == pytest.approx(1.0)


def test_constant_feature_has_negligible_psi():
    # all mass sits in one bin; only the pseudocount smoothing of the empty bin remains
    out = feature_shift(np.zeros(1000), np.zeros(500))
    assert out["psi"] < 1e-3


def test_empty_sample_returns_nan():
    assert np.isnan(feature_shift(np.zeros(0), np.ones(5))["psi"])
