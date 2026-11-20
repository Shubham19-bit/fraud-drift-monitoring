import numpy as np
import pandas as pd
import pytest

from fraudmon.adaptive import Bands, apply_monitor_aware, choose_monitored, fit_bands
from fraudmon.attacks import GreedyModelAttack, QuantileMimicry, top_features
from fraudmon.data import baf
from fraudmon.data.fake_baf import make_fake_baf
from fraudmon.experiments.baf_monitoring import _pool_from
from fraudmon.models import fit_lightgbm


@pytest.fixture(scope="module")
def setup():
    df = make_fake_baf(30_000, seed=7, fraud_rate=0.08)
    train, val, _ = baf.split_by_month(df)
    pre = baf.BAFPreprocessor().fit(train)
    model = fit_lightgbm(train, pre, 0, {"n_estimators": 40})
    rng = np.random.default_rng(0)
    in_ref = rng.random(len(val)) < 0.5
    ref_df, calib_df = val[in_ref], val[~in_ref]
    return {
        "train": train, "pre": pre, "model": model, "calib_df": calib_df,
        "ref_pool": _pool_from(ref_df, pre, model), "calib_pool": _pool_from(calib_df, pre, model),
        "order": top_features(model.feature_importance(), 8),
    }


def test_mimicry_accepts_per_feature_alpha_mapping(setup):
    train = setup["train"]
    fraud = train[train[baf.TARGET] == 1]
    mim = QuantileMimicry(["credit_risk_score", "velocity_6h"]).fit(train)
    rng = np.random.default_rng(0)
    out = mim.apply(fraud, {"credit_risk_score": 1.0}, rng)
    assert out["credit_risk_score"].mean() < fraud["credit_risk_score"].mean() - 10
    pd.testing.assert_series_equal(out["velocity_6h"], fraud["velocity_6h"])  # unlisted: same
    same = mim.apply(fraud, 0.3, np.random.default_rng(1))  # float form still works
    assert (same["credit_risk_score"] != fraud["credit_risk_score"]).any()
    with pytest.raises(ValueError):
        mim.apply(fraud, {"credit_risk_score": 2.0}, rng)


def test_greedy_model_attack_lowers_scores_within_budget(setup):
    train, model = setup["train"], setup["model"]
    fraud = train[train[baf.TARGET] == 1].head(40).reset_index(drop=True)
    feats = top_features(model.feature_importance(), 4)
    atk = GreedyModelAttack(model.score, feats, k=2, n_quantiles=5).fit(train)
    out = atk.apply(fraud)
    before, after = model.score(fraud), model.score(out)
    assert (after <= before + 1e-9).all()  # greedy only accepts improving substitutions
    assert after.mean() < before.mean() - 0.1
    changed = np.zeros(len(fraud), dtype=int)
    for col in fraud.columns:
        a, b = fraud[col].astype(object).to_numpy(), out[col].astype(object).to_numpy()
        changed += (a != b).astype(int)
    assert changed.max() <= 2  # feature budget k
    assert set(fraud.columns[(fraud.astype(object) != out.astype(object)).any()]) <= set(feats)
    assert list(out.columns) == list(fraud.columns) and len(out) == len(fraud)


def test_greedy_model_attack_budget_zero_changes_nothing(setup):
    train, model = setup["train"], setup["model"]
    fraud = train[train[baf.TARGET] == 1].head(20).reset_index(drop=True)
    out = GreedyModelAttack(model.score, ["credit_risk_score"], k=0).fit(train).apply(fraud)
    pd.testing.assert_frame_equal(out, fraud)


def test_choose_monitored_coverage():
    cols = [f"c{i}" for i in range(10)]
    assert len(choose_monitored(cols, 0.5, np.random.default_rng(0))) == 5
    assert choose_monitored(cols, 1.0, np.random.default_rng(0)) == set(cols)
    assert len(choose_monitored(cols, 0.01, np.random.default_rng(0))) == 1
    with pytest.raises(ValueError):
        choose_monitored(cols, 0.0, np.random.default_rng(0))


def _bands(setup, monitored, max_k=3):
    return fit_bands(
        pre=setup["pre"], train=setup["train"], calib_df=setup["calib_df"],
        ref_pool=setup["ref_pool"], calib_pool=setup["calib_pool"], order=setup["order"],
        monitored=monitored, max_k=max_k, pi=0.2, n=8000, rng=np.random.default_rng(1),
        ref_n=20_000, null_windows=30, probe_windows=8, bisection_steps=5,
    )


def test_unmonitored_features_are_attacked_at_full_strength(setup):
    bands = _bands(setup, monitored=set())
    assert all(a == 1.0 for a in bands.alphas.values())
    assert list(bands.alphas)[:3] == setup["order"][:3]
    assert list(bands.selected(2)) == setup["order"][:2]


def test_monitored_features_are_held_inside_the_psi_band(setup):
    order = setup["order"]
    bands = _bands(setup, monitored=set(order), max_k=3)
    assert bands.threshold > 0
    assert any(a < 1.0 for a in bands.alphas.values())  # at least one feature is band-limited
    assert all(0.0 <= a <= 1.0 for a in bands.alphas.values())
    assert len(bands.selected(3)) <= 3
    # a covered, strongly informative feature is limited compared with leaving it unmonitored
    free = _bands(setup, monitored=set(), max_k=3)
    assert sum(bands.alphas.values()) < sum(free.alphas.values()) + 1e-9


def test_apply_monitor_aware_uses_selected_strengths(setup):
    bands = Bands({"credit_risk_score": 1.0, "velocity_6h": 0.0, "income": 0.5},
                  threshold=1.0, monitored=set())
    fraud = setup["calib_df"][setup["calib_df"][baf.TARGET] == 1]
    out, chosen = apply_monitor_aware(fraud, setup["train"], bands, 2, np.random.default_rng(0))
    assert set(chosen) == {"credit_risk_score", "income"}  # velocity_6h has alpha 0: skipped
    assert out["credit_risk_score"].mean() < fraud["credit_risk_score"].mean()
    pd.testing.assert_series_equal(out["velocity_6h"], fraud["velocity_6h"])
    empty = Bands({"a": 0.0}, 1.0, set())
    out2, chosen2 = apply_monitor_aware(fraud, setup["train"], empty, 3, np.random.default_rng(0))
    assert chosen2 == {} and out2.equals(fraud)
