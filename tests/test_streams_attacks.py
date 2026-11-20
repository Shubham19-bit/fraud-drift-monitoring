import numpy as np
import pandas as pd
import pytest

from fraudmon.attacks import QuantileMimicry, top_features
from fraudmon.data import baf
from fraudmon.data.fake_baf import make_fake_baf
from fraudmon.streams import Pool, sample_window


def _pool():
    rng = np.random.default_rng(0)
    return Pool(
        X_fraud=rng.normal(2, 1, (300, 3)), s_fraud=rng.normal(2, 1, 300),
        X_legit=rng.normal(0, 1, (5000, 3)), s_legit=rng.normal(0, 1, 5000),
    )


def test_sample_window_prevalence_and_shapes():
    pool, rng = _pool(), np.random.default_rng(1)
    ks = []
    for _ in range(300):
        X, s, y = sample_window(pool, 2000, 0.05, rng)
        assert X.shape == (2000, 3) and s.shape == (2000,) and y.shape == (2000,)
        ks.append(y.sum())
    assert np.mean(ks) == pytest.approx(100, rel=0.05)
    assert np.std(ks) == pytest.approx(np.sqrt(2000 * 0.05 * 0.95), rel=0.2)


def test_sample_window_rows_come_from_the_right_class():
    pool, rng = _pool(), np.random.default_rng(2)
    X, s, y = sample_window(pool, 1000, 0.3, rng)
    assert X[y == 1].mean() > 1.5 > X[y == 0].mean()
    assert np.isin(s[y == 1], pool.s_fraud).all()


def test_sample_window_needs_fraud_rows_when_prevalence_positive():
    pool = _pool().replace(X_fraud=np.empty((0, 3)), s_fraud=np.empty(0))
    with pytest.raises(ValueError):
        sample_window(pool, 100, 0.5, np.random.default_rng(0))
    assert sample_window(pool, 100, 0.0, np.random.default_rng(0))[2].sum() == 0


@pytest.fixture(scope="module")
def train():
    df = make_fake_baf(40_000, seed=3, fraud_rate=0.1)
    return baf.split_by_month(df)[0]


def test_numeric_mimicry_moves_fraud_toward_legit_by_alpha(train):
    fraud = train[train["month"] >= 0][train[baf.TARGET] == 1]
    mim = QuantileMimicry(["credit_risk_score"]).fit(train)
    legit_mean = train.loc[train[baf.TARGET] == 0, "credit_risk_score"].mean()
    rng = np.random.default_rng(0)
    base = fraud["credit_risk_score"].mean()
    half = mim.apply(fraud, 0.5, rng)["credit_risk_score"].mean()
    full = mim.apply(fraud, 1.0, rng)["credit_risk_score"].mean()
    assert base > half > full
    assert full == pytest.approx(legit_mean, abs=3.0)  # full mimicry reproduces legit marginal
    assert half == pytest.approx((base + full) / 2, abs=3.0)
    same = mim.apply(fraud, 0.0, rng)["credit_risk_score"]
    expected = fraud["credit_risk_score"].astype(float)
    pd.testing.assert_series_equal(same, expected, check_names=False)


def test_categorical_and_binary_mimicry_resamples_with_probability_alpha(train):
    fraud = train[train[baf.TARGET] == 1]
    mim = QuantileMimicry(["email_is_free", "device_os"]).fit(train)
    rng = np.random.default_rng(1)
    out = mim.apply(fraud, 1.0, rng)
    legit_rate = train.loc[train[baf.TARGET] == 0, "email_is_free"].mean()
    assert out["email_is_free"].mean() == pytest.approx(legit_rate, abs=0.03)
    assert isinstance(out["device_os"].dtype, pd.CategoricalDtype)
    assert list(out["device_os"].cat.categories) == list(fraud["device_os"].cat.categories)
    untouched = mim.apply(fraud, 0.0, rng)
    assert (untouched["email_is_free"].to_numpy() == fraud["email_is_free"].to_numpy()).all()
    some = mim.apply(fraud, 0.3, rng)
    before = fraud["device_os"].astype(str).to_numpy()
    changed = some["device_os"].astype(str).to_numpy() != before
    assert 0.15 < changed.mean() < 0.3  # ~alpha * P(draw differs)


def test_to_fraud_direction_moves_legit_rows_up(train):
    legit = train[train[baf.TARGET] == 0]
    mim = QuantileMimicry(["credit_risk_score"], direction="to_fraud").fit(train)
    moved = mim.apply(legit, 1.0, np.random.default_rng(2))["credit_risk_score"].mean()
    assert moved > legit["credit_risk_score"].mean() + 10
    with pytest.raises(ValueError):
        QuantileMimicry(["x"], direction="sideways")
    with pytest.raises(ValueError):
        mim.apply(legit, 1.5, np.random.default_rng(0))


def test_top_features_maps_missing_indicators_to_base_columns():
    imp = pd.Series({"bank_months_count_missing": 5.0, "income": 4.0,
                     "bank_months_count": 3.0, "device_os": 2.0})
    assert top_features(imp, 3) == ["bank_months_count", "income", "device_os"]
    assert top_features(imp, 1) == ["bank_months_count"]
