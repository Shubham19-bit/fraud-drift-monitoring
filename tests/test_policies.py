import warnings

import numpy as np
import pandas as pd
import pytest
import yaml

from fraudmon import policies
from fraudmon.data import baf
from fraudmon.data.fake_baf import make_fake_baf, write_fake_baf
from fraudmon.experiments import baf_cost_fairness as cf


def _cfg(tmp_path=None, **over):
    cfg = yaml.safe_load(open("configs/baf_cost_fairness.yaml", encoding="utf-8"))
    cfg.pop("smoke")
    cfg.update(
        seeds=[0], variants=["Base"],
        detectors=["psi_max", "alert_rate", "fwdt_delayed", "labelled"],
        monitor={"n": 1500, "null_windows": 15, "false_alarm": 0.05}, max_samples=300,
        model={"params_from": None, "num_threads": 1},
    )
    cfg["cost"] = {"loss_modes": ["limit", "constant"], "cf_over_lbar": [0.001, 0.05],
                   "capacity_frac": [0.01], "cq_over_cf": 5.0}
    cfg["headline_cost"] = {"loss": "limit", "cf": 0.05, "K": 0.01}
    cfg["model_params"] = {"n_estimators": 25, "num_leaves": 7}
    cfg.update(over)
    if tmp_path is not None:
        raw = write_fake_baf(tmp_path / "raw", variants=("Base",), n=40_000, seed=3)
        cfg["raw_dir"] = raw.as_posix()
        cfg["cache_dir"] = (tmp_path / "cache").as_posix()
    return cfg


@pytest.fixture(scope="module")
def sim():
    df = make_fake_baf(40_000, seed=3, fraud_rate=0.06)
    cfg = _cfg()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        recs = policies.simulate(df, cfg, 0)
    return df, cfg, pd.DataFrame(recs)


def test_every_policy_month_and_setting_is_recorded(sim):
    _, cfg, recs = sim
    expected_policies = {"fixed", "cost_opt", "retrain_always", "retrain_on_alarm:psi_max",
                         "retrain_on_alarm:alert_rate", "retrain_on_alarm:fwdt_delayed",
                         "retrain_on_alarm:labelled"}
    assert set(recs["policy"]) == expected_policies
    n_settings = len(policies.cost_settings(cfg))
    assert len(recs[(recs["policy"] == "fixed")]) == 4 * n_settings  # 4 eval months
    assert (recs["total"] >= 0).all() and recs["fpr_ratio"].notna().any()


def test_fixed_never_retrains_and_retrain_always_does_until_the_last_month(sim):
    _, _, recs = sim
    fixed = recs[recs["policy"] == "fixed"]
    assert (fixed["deployed_from"] == -1).all() and not fixed["retrain_after"].any()
    always = recs[recs["policy"] == "retrain_always"].drop_duplicates("month").set_index("month")
    assert always["retrain_after"].to_dict() == {4: True, 5: True, 6: True, 7: False}
    assert always["deployed_from"].to_dict() == {4: -1, 5: 4, 6: 5, 7: 6}


def test_alarm_policies_record_their_decision(sim):
    _, _, recs = sim
    sub = recs[recs["policy"] == "retrain_on_alarm:psi_max"].drop_duplicates("month")
    assert sub["alarm"].iloc[:3].notna().all()  # decided at the end of months 4-6
    assert pd.isna(sub["alarm"].iloc[3])  # no decision after the last evaluated month
    assert (sub["retrain_after"].iloc[:3] == sub["alarm"].iloc[:3]).all()


def test_retraining_uses_only_labels_that_have_arrived(sim, monkeypatch):
    df, cfg, _ = sim
    seen = []
    real = policies.build_state

    def spy(key, train, calib, cfg_, seed, retrained_after=None):
        seen.append((retrained_after, set(train[baf.MONTH]), set(calib[baf.MONTH])))
        return real(key, train, calib, cfg_, seed, retrained_after)

    monkeypatch.setattr(policies, "build_state", spy)
    policies.simulate(df, cfg, 0)
    delay = cfg["protocol"]["delay"]
    retrains = [s for s in seen if s[0] is not None]
    assert retrains
    for after_month, train_months, calib_months in retrains:
        last = after_month - delay
        assert max(train_months) <= last  # never a month whose labels have not arrived
        assert calib_months == {last}  # threshold calibrated on the newest labelled month
    assert max(after for after, *_ in retrains) <= 6  # nothing is retrained after month 7


def test_cost_optimal_threshold_rises_with_friction_cost(sim):
    df, cfg, _ = sim
    by_month = {m: df[df[baf.MONTH] == m] for m in range(8)}
    initial = pd.concat([by_month[m] for m in cfg["protocol"]["initial_train_months"]])
    state = policies.build_state("init", initial, by_month[3], cfg, 0)
    mean_loss = float(initial.loc[initial[baf.TARGET] == 1, "proposed_credit_limit"].mean())
    thr = policies.cost_optimal_thresholds(state, mean_loss, cfg)
    assert thr[("limit", 0.05, 0.01)] >= thr[("limit", 0.001, 0.01)]
    assert set(thr) == {(lm, c, 0.01) for lm in ("limit", "constant") for c in (0.001, 0.05)}


def test_simulation_is_deterministic(sim):
    df, cfg, recs = sim
    again = pd.DataFrame(policies.simulate(df, cfg, 0))
    pd.testing.assert_frame_equal(recs, again)


def test_stable_int_is_process_independent():
    assert policies._stable_int("retrain_after_4") == policies._stable_int("retrain_after_4")
    assert policies._stable_int("a") != policies._stable_int("b")


def test_experiment_end_to_end_and_resume(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    cfg.pop("model_params")
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = cf.run(path, out_dir=tmp_path / "out")
    for name in ("baf_cost_fairness_records.csv", "baf_cost_summary.csv", "baf_fairness_delta.csv",
                 "baf_retrain_decisions.csv"):
        assert (out / name).exists(), name
    for fig in ("fig_cost_by_policy", "fig_cost_sensitivity"):
        assert (out / "figures" / f"{fig}.pdf").exists()
    summary = pd.read_csv(out / "baf_cost_summary.csv")
    fixed = summary[summary["policy"] == "fixed"]
    assert np.allclose(fixed["rel_cost_mean"], 1.0)
    delta = pd.read_csv(out / "baf_fairness_delta.csv")
    assert {"fpr_gap_diff", "abs_fpr_gap_diff", "fpr_ratio_diff"} <= set(delta.columns)
    assert "fixed" not in set(delta["policy"])
    calls = []
    monkeypatch.setattr(cf, "simulate", lambda *a, **k: calls.append(1))
    cf.run(path, out_dir=out)
    assert calls == []
