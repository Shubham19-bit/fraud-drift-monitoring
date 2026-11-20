import numpy as np
import pandas as pd
import pytest
import yaml

from fraudmon import metrics
from fraudmon.data import baf
from fraudmon.data.fake_baf import make_fake_baf, write_fake_baf
from fraudmon.experiments import baf_baseline
from fraudmon.models import (
    fit_lightgbm,
    fit_logistic,
    random_search_lightgbm,
    tune_metric_value,
)


def test_threshold_and_recall_at_fpr_on_known_scores():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(100_000), np.ones(10_000)].astype(int)
    s = np.r_[rng.normal(0, 1, 100_000), rng.normal(2, 1, 10_000)]
    thr = metrics.threshold_at_fpr(y, s, 0.05)
    assert thr == pytest.approx(1.645, abs=0.03)
    assert metrics.fpr_at_threshold(y, s, thr) == pytest.approx(0.05, abs=0.002)
    # recall = P(N(2,1) > 1.645) = Phi(0.355)
    assert metrics.recall_at_threshold(y, s, thr) == pytest.approx(0.639, abs=0.01)
    assert metrics.recall_at_fpr(y, s, 0.05) == metrics.recall_at_threshold(y, s, thr)
    with pytest.raises(ValueError):
        metrics.threshold_at_fpr(y, s, 1.5)


def test_average_precision_perfect_and_random():
    y = np.array([0, 0, 1, 1])
    assert metrics.average_precision(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert metrics.average_precision(y, np.array([0.9, 0.8, 0.2, 0.1])) < 0.6


def test_group_rates_and_ratio():
    y = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
    s = np.array([0.9, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.1, 0.1, 0.9])
    g = np.array([0] * 5 + [1] * 5)
    r = metrics.group_rates(y, s, g, 0.5)
    assert r["fpr_g0"] == pytest.approx(0.25) and r["fpr_g1"] == pytest.approx(0.5)
    assert r["fpr_ratio"] == pytest.approx(0.5)
    assert r["recall_g0"] == r["recall_g1"] == 1.0


def test_bootstrap_ci_covers_mean_and_is_seeded():
    x = np.random.default_rng(1).normal(5, 1, 400)
    lo, hi = metrics.bootstrap_ci(np.mean, x, n_boot=500, seed=3)
    assert lo < 5.0 < hi and hi - lo < 0.4
    assert (lo, hi) == metrics.bootstrap_ci(np.mean, x, n_boot=500, seed=3)


def test_mean_sd_single_value_has_zero_sd():
    assert metrics.mean_sd(np.array([2.0])) == (2.0, 0.0)
    assert metrics.mean_sd(np.array([1.0, 3.0])) == (2.0, pytest.approx(np.sqrt(2.0)))


@pytest.fixture(scope="module")
def fake_splits():
    df = make_fake_baf(30_000, seed=1, fraud_rate=0.05)
    train, val, test = baf.split_by_month(df)
    return train, val, test, baf.BAFPreprocessor().fit(train)


def test_models_beat_chance_on_planted_signal_and_are_deterministic(fake_splits):
    train, val, test, pre = fake_splits
    for fitted in (fit_logistic(train, pre, 0), fit_lightgbm(train, pre, 0, {"n_estimators": 60})):
        auc_like = metrics.average_precision(val[baf.TARGET].to_numpy(), fitted.score(val))
        assert auc_like > 2 * val[baf.TARGET].mean()
    a = fit_lightgbm(train, pre, 3, {"n_estimators": 30, "subsample": 0.8}).score(val)
    b = fit_lightgbm(train, pre, 3, {"n_estimators": 30, "subsample": 0.8}).score(val)
    assert np.array_equal(a, b)


def test_lightgbm_feature_importance_and_logistic_guard(fake_splits):
    train, _, _, pre = fake_splits
    imp = fit_lightgbm(train, pre, 0, {"n_estimators": 40}).feature_importance()
    assert imp.index[0] in {"credit_risk_score", "keep_alive_session", "email_is_free",
                            "bank_branch_count_8w", "velocity_6h", "customer_age",
                            "date_of_birth_distinct_emails_4w", "proposed_credit_limit",
                            "income", "name_email_similarity"}
    with pytest.raises(ValueError):
        fit_logistic(train, pre, 0).feature_importance()


def test_random_search_is_seeded_and_never_uses_test(fake_splits):
    train, val, _, pre = fake_splits
    small = {"n_estimators": [20], "num_leaves": [7, 15], "learning_rate": [0.1]}
    best1, log1 = random_search_lightgbm(train, val, pre, n_trials=3, seed=2, space=small)
    best2, log2 = random_search_lightgbm(train, val, pre, n_trials=3, seed=2, space=small)
    assert best1 == best2 and [t["params"] for t in log1] == [t["params"] for t in log2]
    assert len(log1) == 3
    assert max(t["value"] for t in log1) == tune_metric_value(
        "recall_at_5fpr", val[baf.TARGET].to_numpy(),
        fit_lightgbm(train, pre, 2, best1).score(val),
    )
    with pytest.raises(ValueError):
        tune_metric_value("nope", np.array([0, 1]), np.array([0.0, 1.0]))


def test_baseline_experiment_end_to_end_on_fake_data(tmp_path, monkeypatch):
    raw = write_fake_baf(tmp_path / "raw", variants=("Base", "II"), n=20_000, seed=4)
    cfg = {
        "name": "baf_baseline", "seeds": [0, 1], "raw_dir": raw.as_posix(),
        "cache_dir": (tmp_path / "cache").as_posix(), "variants": ["Base", "II"],
        "models": ["logistic", "lightgbm"], "fpr_points": [0.01, 0.05], "subsample_frac": None,
        "num_threads": 1, "tune": {"trials": 2, "metric": "recall_at_5fpr"},
    }
    path = tmp_path / "b.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out = baf_baseline.run(path, out_dir=tmp_path / "out")
    rows = pd.read_csv(out / "baf_baseline.csv")
    assert len(rows) == 2 * 2 * 2  # variants x models x seeds
    assert rows["recall_at_5fpr"].between(0, 1).all()
    assert (rows["recall_at_5fpr"] >= rows["recall_at_1fpr"] - 1e-9).all()
    assert {"fpr_ratio_5fpr", "recall_g1_5fpr"} <= set(rows.columns)
    summary = pd.read_csv(out / "baf_baseline_summary.csv")
    assert len(summary) == 4 and "recall_at_5fpr_sd" in summary.columns
    tex = (out / "tables" / "baseline.tex").read_text()
    assert "\\begin{tabular}" in tex and "lightgbm" in tex
    assert (out / "baf_baseline_params.json").exists()

    calls = []
    monkeypatch.setattr(baf_baseline, "fit_lightgbm", lambda *a, **k: calls.append(1))
    monkeypatch.setattr(baf_baseline, "fit_logistic", lambda *a, **k: calls.append(1))
    baf_baseline.run(path, out_dir=tmp_path / "out")
    assert calls == []  # resumed: nothing refit
