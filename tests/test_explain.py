import warnings

import numpy as np
import pandas as pd
import pytest
import yaml

from fraudmon import explain
from fraudmon.data import baf
from fraudmon.data.fake_baf import make_fake_baf, write_fake_baf
from fraudmon.experiments import baf_shap
from fraudmon.models import fit_lightgbm


@pytest.fixture(scope="module")
def fitted():
    df = make_fake_baf(30_000, seed=2, fraud_rate=0.06)
    train, _, test = baf.split_by_month(df)
    pre = baf.BAFPreprocessor().fit(train)
    model = fit_lightgbm(train, pre, 0, {"n_estimators": 30, "num_leaves": 7})
    return train, test.head(300).reset_index(drop=True), model


def test_shap_values_sum_to_the_margin_minus_base(fitted):
    _, sample, model = fitted
    phi, names = explain.shap_values(model, sample)
    assert phi.shape == (len(sample), len(names))
    full = model.estimator.predict(model.pre.transform_tree(sample), pred_contrib=True)
    margin = model.score(sample)
    assert np.allclose(full.sum(axis=1), margin, atol=1e-6)  # TreeSHAP is exact and additive
    assert np.allclose(phi.sum(axis=1) + full[:, -1], margin, atol=1e-6)


def test_jaccard_and_pairwise_stability():
    a = np.array([5.0, 4, 3, 2, 1, 0])
    assert explain.jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)
    same = explain.pairwise_stability([a, a.copy(), a.copy()], k=3)
    assert same["jaccard_topk_mean"] == 1.0 and same["kendall_tau_mean"] == pytest.approx(1.0)
    assert same["n_pairs"] == 3
    flipped = explain.pairwise_stability([a, a[::-1]], k=3)
    assert flipped["jaccard_topk_mean"] == 0.0
    assert flipped["kendall_tau_mean"] == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        explain.pairwise_stability([a], k=3)


def test_quantile_shift_moves_rank_by_delta(fitted):
    train, sample, _ = fitted
    col = "credit_risk_score"
    up = explain.quantile_shift(sample, train, [col], 0.01)
    down = explain.quantile_shift(sample, train, [col], -0.01)
    assert (up[col] >= sample[col] - 1e-9).all() and (down[col] <= sample[col] + 1e-9).all()
    ref = np.sort(train[col].to_numpy(float))
    rank = lambda x: np.searchsorted(ref, x, side="right") / len(ref)  # noqa: E731
    shift = rank(up[col].to_numpy()) - rank(sample[col].to_numpy())
    assert np.median(shift) == pytest.approx(0.01, abs=0.004)
    zero = explain.quantile_shift(sample, train, [col], 0.0)
    assert np.abs(zero[col] - sample[col]).max() < 3.0  # tie mid-ranks only
    other = [c for c in sample.columns if c != col and c != "payment_type"]
    pd.testing.assert_series_equal(up[other[3]], sample[other[3]])  # untouched columns


def test_attribution_change_identity_and_known_change():
    rng = np.random.default_rng(0)
    phi = rng.normal(size=(50, 8))
    same = explain.attribution_change(phi, phi, k=3)
    assert same == {"rel_l1": 0.0, "topk_jaccard": 1.0, "top1_changed": 0.0}
    doubled = explain.attribution_change(phi, 2 * phi, k=3)
    assert doubled["rel_l1"] == pytest.approx(1.0) and doubled["topk_jaccard"] == 1.0
    reversed_ = explain.attribution_change(phi, phi[:, ::-1], k=2)
    assert reversed_["top1_changed"] > 0.5 and reversed_["rel_l1"] > 0.5


def test_small_perturbation_changes_attributions_less_than_a_large_one(fitted):
    train, sample, model = fitted
    base, _ = explain.shap_values(model, sample)
    numeric = ["credit_risk_score", "velocity_6h", "name_email_similarity"]
    small = explain.attribution_change(
        base, explain.shap_values(model, explain.quantile_shift(sample, train, numeric, 0.01))[0])
    large = explain.attribution_change(
        base, explain.shap_values(model, explain.quantile_shift(sample, train, numeric, 0.3))[0])
    assert small["rel_l1"] < large["rel_l1"]


def test_experiment_end_to_end_and_resume(tmp_path, monkeypatch):
    raw = write_fake_baf(tmp_path / "raw", variants=("Base",), n=30_000, seed=4)
    cfg = yaml.safe_load(open("configs/baf_shap.yaml", encoding="utf-8"))
    cfg.pop("smoke")
    cfg.update(seeds=[0, 1], n_boot=3, n_explain=200, raw_dir=raw.as_posix(),
               cache_dir=(tmp_path / "cache").as_posix(), train_subsample=0.5)
    cfg["model"] = {"params_from": None, "num_threads": 1}
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = baf_shap.run(path, out_dir=tmp_path / "out")
    stab = pd.read_csv(out / "baf_shap_stability.csv")
    assert len(stab) == 2 and stab["jaccard_topk_mean"].between(0, 1).all()
    assert stab["kendall_tau_mean"].between(-1, 1).all()
    assert {"perturb_-0.01_rel_l1", "perturb_+0.01_rel_l1"} <= set(stab.columns)
    summary = pd.read_csv(out / "baf_shap_summary.csv")
    assert summary["n_seeds"].iloc[0] == 2 and "jaccard_topk_mean_sd" in summary.columns
    imp = pd.read_csv(out / "baf_shap_importance.csv")
    assert set(imp["boot"]) == {0, 1, 2}
    calls = []
    monkeypatch.setattr(baf_shap, "stability_for", lambda *a, **k: calls.append(1))
    baf_shap.run(path, out_dir=out)
    assert calls == []
