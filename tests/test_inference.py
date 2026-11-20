import numpy as np
import pandas as pd
import pytest
from scipy import stats

from fraudmon.inference import (
    binomial_mc_se,
    cost_paired_table,
    holm_adjust,
    nstar_interval_table,
    paired_power_table,
    paired_summary,
    power_mc_table,
    relative_cost_by_seed,
    seed_bootstrap_ci,
    seed_mean_table,
)
from fraudmon.scaling import pooled_nstar_table


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_binomial_mc_se_matches_formula_and_clips():
    assert binomial_mc_se(0.5, 50) == pytest.approx(np.sqrt(0.25 / 50))
    assert binomial_mc_se(0.0, 100) == 0.0
    assert binomial_mc_se(1.2, 100) == 0.0
    assert binomial_mc_se(0.5, 0) == pytest.approx(0.5)  # window count floored at 1


def test_holm_matches_hand_computation_and_keeps_nan():
    adj = holm_adjust([0.01, 0.04, 0.03, np.nan])
    # sorted 0.01, 0.03, 0.04 -> 3*0.01, 2*0.03, 1*0.04 -> 0.03, 0.06, 0.06 (monotone)
    assert adj[0] == pytest.approx(0.03)
    assert adj[2] == pytest.approx(0.06)
    assert adj[1] == pytest.approx(0.06)
    assert np.isnan(adj[3])
    assert np.all(holm_adjust([0.5, 0.9]) <= 1.0)


def test_paired_summary_all_positive_five_seeds_hits_sign_test_floor():
    a = np.array([0.5, 0.6, 0.7, 0.8, 0.9])
    b = a - np.array([0.1, 0.2, 0.05, 0.15, 0.1])
    s = paired_summary(a, b, 2000, rng())
    assert s["n_pos"] == 5 and s["n_neg"] == 0
    assert s["sign_p"] == pytest.approx(2 / 2**5)  # smallest p with five seeds
    d = a - b
    assert s["mean_diff"] == pytest.approx(d.mean())
    assert s["t_p"] == pytest.approx(stats.ttest_1samp(d, 0).pvalue)
    assert s["ci_lo"] <= s["mean_diff"] <= s["ci_hi"]
    assert s["ci_lo"] >= d.min() and s["ci_hi"] <= d.max()


def test_paired_summary_zero_differences_and_ties():
    s = paired_summary(np.ones(5), np.ones(5), 100, rng())
    assert s["sign_p"] == 1.0 and s["t_p"] == 1.0 and s["mean_diff"] == 0.0
    mixed = paired_summary(np.array([1.0, 1.0, 2.0, 0.0]), np.ones(4), 100, rng())
    assert mixed["n_pos"] == 1 and mixed["n_neg"] == 1  # the two ties are dropped
    one = paired_summary(np.array([0.3]), np.array([0.1]), 100, rng())
    assert np.isnan(one["ci_lo"]) and one["n_seeds"] == 1


def test_bootstrap_is_deterministic_given_seed_and_covers_constant():
    v = np.array([0.1, 0.4, 0.2, 0.9, 0.5])
    assert seed_bootstrap_ci(v, 500, rng(3)) == seed_bootstrap_ci(v, 500, rng(3))
    lo, hi = seed_bootstrap_ci(np.full(5, 0.7), 200, rng())
    assert lo == pytest.approx(0.7) and hi == pytest.approx(0.7)


def _power_frame() -> pd.DataFrame:
    rows = []
    for seed in range(5):
        for n, base in [(1000, 0.1), (2000, 0.5), (5000, 0.9)]:
            for det, shift in [("a", 0.05), ("b", 0.0)]:
                rows.append({"variant": "V", "seed": seed, "scenario": "s", "pi": 0.01, "n": n,
                             "detector": det, "windows": 100,
                             "power": min(1.0, base + shift + 0.01 * seed)})
    return pd.DataFrame(rows)


def test_paired_power_table_pairs_by_seed_and_cell():
    table = paired_power_table(_power_frame(), [("a", "b")], ["variant", "scenario", "pi", "n"],
                               200, rng())
    assert len(table) == 3
    assert np.allclose(table["mean_diff"], 0.05)
    assert table["t_p"].isna().all()  # constant differences: t undefined, not a tiny p-value
    row = table[table["n"] == 2000].iloc[0]
    assert row["n_pos"] == 5 and row["power_a"] == pytest.approx(0.57)
    assert (table["sign_p_holm"] >= table["sign_p"]).all()


def test_paired_power_table_skips_cells_missing_for_one_detector():
    df = _power_frame()
    df = df[~((df["detector"] == "b") & (df["n"] == 5000))]
    table = paired_power_table(df, [("a", "b")], ["variant", "scenario", "pi", "n"], 100, rng())
    assert sorted(table["n"]) == [1000, 2000]


def test_power_mc_table_error_columns():
    df = _power_frame()
    df.loc[df["detector"] == "b", "windows"] = 50
    table = power_mc_table(df, ["variant", "scenario", "pi", "n"])
    b = table[(table["detector"] == "b") & (table["n"] == 2000)].iloc[0]
    assert b["windows"] == 50
    assert b["mc_halfwidth_at_half"] == pytest.approx(1.96 * np.sqrt(0.25 / 50))
    p = df[(df["detector"] == "b") & (df["n"] == 2000)]["power"].to_numpy()
    expected = np.sqrt(np.sum(p * (1 - p) / 50)) / 5
    assert b["mc_se_mean"] == pytest.approx(expected)
    assert b["seed_sd"] == pytest.approx(p.std(ddof=1))


def test_nstar_interval_matches_pooled_table_and_brackets_crossing():
    df = _power_frame()
    table = nstar_interval_table(df, ["variant", "scenario"], 0.8)
    pooled = pooled_nstar_table(df, 0.8, by=("variant", "scenario"))
    for det in ("a", "b"):
        got = table[table["detector"] == det].iloc[0]
        ref = pooled[pooled["detector"] == det].iloc[0]
        assert got["nstar_interp"] == pytest.approx(ref["nstar"])
        assert got["grid_below"] == 2000 and got["grid_above"] == 5000
        assert got["grid_below"] < got["nstar_interp"] <= got["grid_above"]
        assert got["sure_below"] <= got["grid_below"]


def test_nstar_interval_flags_censoring_without_a_bracket():
    df = _power_frame()
    df["power"] = 0.1
    row = nstar_interval_table(df, ["variant", "scenario"], 0.8).iloc[0]
    assert row["status"] == "right_censored"
    assert np.isnan(row["grid_above"]) and np.isnan(row["sure_above"])
    assert row["sure_below"] == 5000  # whole grid is surely below target
    df["power"] = 1.0
    row = nstar_interval_table(df, ["variant", "scenario"], 0.8).iloc[0]
    assert row["status"] == "left_censored" and np.isnan(row["grid_below"])


def _cost_frame() -> pd.DataFrame:
    rows = []
    for seed in range(5):
        for month in (4, 5):
            for policy, mult in [("fixed", 1.0), ("cheap", 0.98), ("dear", 1.03)]:
                rows.append({"variant": "V", "loss": "limit", "cf": 0.01, "K": 0.01, "seed": seed,
                             "month": month, "policy": policy,
                             "total": 100.0 * (1 + 0.1 * seed) * mult})
    return pd.DataFrame(rows)


def test_relative_cost_and_paired_table():
    keys = ["variant", "loss", "cf", "K"]
    ratios = relative_cost_by_seed(_cost_frame(), "fixed", keys)
    cheap = ratios[ratios["policy"] == "cheap"]["ratio"].to_numpy()
    assert np.allclose(cheap, 0.98)
    table = cost_paired_table(ratios, keys, "fixed", 200, rng())
    assert set(table["policy"]) == {"cheap", "dear"}
    cheap_row = table[table["policy"] == "cheap"].iloc[0]
    assert cheap_row["rel_cost"] == pytest.approx(0.98)
    assert cheap_row["n_neg"] == 5 and cheap_row["ci_hi"] < 1.0
    dear_row = table[table["policy"] == "dear"].iloc[0]
    assert dear_row["n_pos"] == 5 and dear_row["ci_lo"] > 1.0


def test_seed_mean_table_averages_months_before_summarising():
    rows = []
    for seed in range(5):
        for month, val in [(4, 0.0), (5, 0.2 + 0.1 * seed)]:
            rows.append({"variant": "V", "policy": "p", "seed": seed, "month": month, "gap": val})
    table = seed_mean_table(pd.DataFrame(rows), ["variant", "policy"], ["gap"], 200, rng())
    row = table.iloc[0]
    assert row["metric"] == "gap"
    assert row["n_seeds"] == 5
    assert row["mean_diff"] == pytest.approx(np.mean([(0.2 + 0.1 * s) / 2 for s in range(5)]))
    assert row["n_pos"] == 5
