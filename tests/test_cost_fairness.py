import numpy as np
import pytest

from fraudmon.cost import (
    CostModel,
    cost_at_threshold,
    cost_breakdown,
    fraud_loss,
    optimal_threshold,
)
from fraudmon.fairness import fairness_row, gap_change


def test_cost_breakdown_by_hand():
    y = np.array([1, 1, 0, 0, 0, 1])
    alert = np.array([1, 0, 1, 1, 0, 0], dtype=bool)
    loss = np.array([100.0, 200.0, 0, 0, 0, 50.0])
    m = CostModel(c_f=10.0, c_q=5.0, capacity=2)
    b = cost_breakdown(y, alert, loss, m)
    assert b["fn_loss"] == 250.0  # frauds 2 and 6 missed
    assert b["n_fp"] == 2 and b["fp_cost"] == 20.0
    assert b["n_alerts"] == 3 and b["backlog_cost"] == 5.0  # one alert above capacity
    assert b["total"] == 275.0 and b["n_fn"] == 2


def test_from_ratios():
    m = CostModel.from_ratios(mean_loss=1000.0, cf_over_lbar=0.01, cq_over_cf=5.0,
                              capacity_frac=0.01, n_rows=50_000)
    assert m.c_f == 10.0 and m.c_q == 50.0 and m.capacity == 500


def _brute_force(y, scores, loss, model):
    best = (float("inf"), float("inf"))
    for thr in [*np.unique(scores), np.inf]:
        c = cost_at_threshold(y, scores, loss, thr, model)["total"]
        if c < best[1]:
            best = (thr, c)
    return best


def test_optimal_threshold_matches_brute_force_including_ties():
    rng = np.random.default_rng(0)
    n = 400
    y = (rng.random(n) < 0.1).astype(int)
    scores = np.round(rng.normal(2.0 * y, 1.0), 1)  # rounding creates ties
    loss = rng.uniform(100, 2000, n)
    models = (CostModel(5.0, 25.0, 30), CostModel(200.0, 0.0, 10**6), CostModel(0.1, 0.0, 10**6))
    for model in models:
        thr, cost = optimal_threshold(y, scores, loss, model)
        bf_thr, bf_cost = _brute_force(y, scores, loss, model)
        assert cost == pytest.approx(bf_cost)
        assert cost_at_threshold(y, scores, loss, thr, model)["total"] == pytest.approx(cost)


def test_optimal_threshold_extremes():
    y = np.array([0, 0, 0, 1])  # fraud scored lowest: catching it costs 3 false positives
    scores = np.array([0.9, 0.5, 0.4, 0.1])
    loss = np.array([0, 0, 0, 10.0])
    assert optimal_threshold(y, scores, loss, CostModel(5.0, 0.0, 100)) == (float("inf"), 10.0)
    thr, cost = optimal_threshold(y, scores, loss, CostModel(1.0, 0.0, 100))
    assert thr == 0.1 and cost == 3.0  # alert everything: 3 FP at cost 1 beats a loss of 10
    assert optimal_threshold(y, scores, loss, CostModel(0.0, 0.0, 100)) == (0.1, 0.0)
    y2 = np.array([1, 0, 0, 0])  # fraud ranked first: alerting it is free
    thr, cost = optimal_threshold(y2, scores, np.array([10.0, 0, 0, 0]), CostModel(1000.0, 0, 9))
    assert thr == 0.9 and cost == 0.0


def test_backlog_pushes_the_optimum_toward_fewer_alerts():
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.05).astype(int)
    scores = rng.normal(1.5 * y, 1.0)
    loss = np.full(2000, 500.0)
    free = optimal_threshold(y, scores, loss, CostModel(5.0, 0.0, 10**6))[0]
    tight = optimal_threshold(y, scores, loss, CostModel(5.0, 50.0, 40))[0]
    assert tight > free


def test_fraud_loss_modes():
    limit = np.array([200.0, 1000.0, 600.0])
    assert fraud_loss(limit, "limit").tolist() == limit.tolist()
    assert fraud_loss(limit, "constant").tolist() == [600.0] * 3
    assert fraud_loss(limit, "constant", 50.0).tolist() == [50.0] * 3
    with pytest.raises(ValueError):
        fraud_loss(limit, "nope")


def test_fairness_row_and_gap_change():
    y = np.zeros(8, dtype=int)
    y[[0, 4]] = 1
    scores = np.array([0.9, 0.9, 0.1, 0.1, 0.9, 0.9, 0.9, 0.1])
    group = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    row = fairness_row(y, scores, group, 0.5)
    assert row["fpr_g0"] == pytest.approx(1 / 3) and row["fpr_g1"] == pytest.approx(2 / 3)
    assert row["fpr_ratio"] == pytest.approx(0.5) and row["fpr_gap"] == pytest.approx(1 / 3)
    narrower = {**row, "fpr_gap": 0.1, "fpr_ratio": 0.8}
    change = gap_change(row, narrower)
    assert change["fpr_gap_change"] < 0 and change["fpr_ratio_change"] == pytest.approx(0.3)
