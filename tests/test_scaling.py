import numpy as np
import pandas as pd
import pytest
from scipy import stats

from fraudmon.scaling import (
    fit_loglog_slope,
    gaussian_psi_D,
    lambda_star,
    nstar_from_power,
    nstar_table,
    pooled_nstar_table,
    psi_nstar_theory,
    slope_table,
)


def test_lambda_star_one_df_matches_z_formula():
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)
    assert lambda_star(1) == pytest.approx(z**2, rel=1e-4)


def test_lambda_star_grows_with_df_and_power():
    assert lambda_star(9) > lambda_star(1)
    assert lambda_star(9, power=0.9) > lambda_star(9, power=0.8)


def test_nstar_interpolates_and_flags_censoring():
    ns = np.array([100, 1000, 10000])
    n_star, status = nstar_from_power(ns, np.array([0.2, 0.6, 1.0]), 0.8)
    assert status == "ok" and 1000 < n_star < 10000
    assert nstar_from_power(ns, np.array([0.9, 1.0, 1.0]))[1] == "left_censored"
    n_nan, status = nstar_from_power(ns, np.array([0.1, 0.2, 0.3]))
    assert status == "right_censored" and np.isnan(n_nan)
    # exact hit at the second grid point
    assert nstar_from_power(ns, np.array([0.5, 0.8, 0.9]))[0] == pytest.approx(1000)


def test_fit_loglog_slope_recovers_power_law():
    pi = np.array([0.01, 0.02, 0.05, 0.1])
    slope, intercept, se = fit_loglog_slope(pi, 3.0 / pi**2)
    assert slope == pytest.approx(-2.0) and 10**intercept == pytest.approx(3.0)
    assert se == pytest.approx(0.0, abs=1e-6)


def test_theory_scales_as_pi_minus_two_and_D_is_nearly_prevalence_free():
    n1 = psi_nstar_theory(0.01, 0.2)
    n2 = psi_nstar_theory(0.02, 0.2)
    assert n1 / n2 == pytest.approx(4.0)
    assert gaussian_psi_D(0, 0.01, 0.35) == pytest.approx(gaussian_psi_D(0, 0.1, 0.35), rel=0.1)
    assert gaussian_psi_D(1, 0.01, 0.35) > gaussian_psi_D(0, 0.01, 0.35)  # X2 shifts more than X1
    assert gaussian_psi_D(4, 0.01, 0.35) == pytest.approx(0.0, abs=1e-12)  # X5 unchanged


def test_tables_recover_slope_from_synthetic_power_curves():
    rows = []
    ns = [500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000]
    for seed in (0, 1):
        for pi in (0.02, 0.05, 0.1):
            true_n = 4.0e1 / pi**2
            for n in ns:
                power = float(np.clip(0.8 + 0.5 * np.log(n / true_n), 0, 1))
                rows.append({"seed": seed, "detector": "d", "pi": pi, "n": n, "power": power})
    df = pd.DataFrame(rows)
    per_seed = nstar_table(df)
    pooled = pooled_nstar_table(df)
    assert (pooled["status"] == "ok").all()
    slopes = slope_table(per_seed, pooled).iloc[0]
    assert slopes["slope_pooled"] == pytest.approx(-2.0, abs=0.05)
    assert slopes["slope_seed_mean"] == pytest.approx(-2.0, abs=0.05)
