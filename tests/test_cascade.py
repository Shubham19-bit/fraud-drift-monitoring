import json
import warnings

import numpy as np
import pandas as pd
import pytest
import yaml

from fraudmon.cascade import Cascade, Gate, environment_info, time_per_100k
from fraudmon.data import baf
from fraudmon.data.fake_baf import make_fake_baf, write_fake_baf
from fraudmon.experiments import baf_cascade
from fraudmon.metrics import average_precision
from fraudmon.models import fit_lightgbm

GATE = ["credit_risk_score", "email_is_free", "payment_type", "bank_months_count", "income"]


@pytest.fixture(scope="module")
def parts():
    df = make_fake_baf(60_000, seed=5, fraud_rate=0.05)
    train, val, test = baf.split_by_month(df)
    pre = baf.BAFPreprocessor().fit(train)
    model = fit_lightgbm(train, pre, 0, {"n_estimators": 30, "num_leaves": 7})
    gate = Gate(GATE).fit(train)
    return train, val, test, model, gate


def test_gate_scores_are_finite_and_informative(parts):
    _, val, _, _, gate = parts
    s = gate.score(val)
    assert np.isfinite(s).all() and s.shape == (len(val),)
    assert average_precision(val[baf.TARGET].to_numpy(), s) > 1.5 * val[baf.TARGET].mean()


def test_gate_handles_unseen_category_and_sentinel(parts):
    train, val, _, _, gate = parts
    odd = val.head(5).copy()
    odd["payment_type"] = odd["payment_type"].astype(object)
    odd.loc[odd.index[0], "payment_type"] = "ZZ"
    odd.loc[odd.index[1], "bank_months_count"] = -1
    assert np.isfinite(gate.score(odd)).all()


def test_thresholds_keep_retention_and_cap_validation_fpr(parts):
    _, val, _, model, gate = parts
    cascade = Cascade(gate, model)
    cascade.fit_thresholds(val, retention=0.95, fpr=0.05)
    y = val[baf.TARGET].to_numpy()
    kept = np.mean(gate.score(val)[y == 1] >= cascade.gate_threshold)
    assert kept >= 0.95 - 1e-9
    alert, share = cascade.alerts(val)
    assert 0 < share < 1
    assert alert[y == 0].mean() <= 0.05 + 1e-9  # cascade FPR on validation
    assert alert[y == 0].mean() > 0.04  # and close to the target
    assert not alert[gate.score(val) < cascade.gate_threshold].any()  # cleared rows never alert


def test_cascade_with_open_gate_equals_the_full_model(parts, monkeypatch):
    _, val, test, model, gate = parts
    cascade = Cascade(gate, model)
    cascade.fit_thresholds(val, retention=1.0, fpr=0.05)
    cascade.gate_threshold = -np.inf  # open gate: everything reaches stage 2
    alert, share = cascade.alerts(test)
    assert share == 1.0
    assert (alert == (model.score(test) >= cascade.alert_threshold)).all()


def test_stage_two_only_scores_rows_that_pass(parts):
    _, val, test, model, gate = parts
    cascade = Cascade(gate, model)
    cascade.fit_thresholds(val, retention=0.9, fpr=0.05)
    seen = []
    real = model.score
    model.score = lambda d: (seen.append(len(d)), real(d))[1]
    try:
        _, share = cascade.alerts(test)
    finally:
        model.score = real
    assert seen == [int(round(share * len(test)))]


def test_time_per_100k_contract():
    df = pd.DataFrame({"a": np.arange(100_000)})
    calls = []
    out = time_per_100k(lambda d: calls.append(len(d)), df, n_warmup=2, n_runs=4)
    assert len(calls) == 6 and out["n_runs"] == 4 and out["n_warmup"] == 2
    assert out["p25_ms"] <= out["median_ms"] <= out["p75_ms"]
    with pytest.raises(ValueError, match="100,000"):
        time_per_100k(lambda d: None, df.head(10))


def test_environment_info_has_cpu_and_versions():
    env = environment_info()
    assert {"cpu", "python", "lightgbm", "numpy", "scikit_learn", "logical_cpus"} <= set(env)
    assert all(isinstance(v, str) and v for v in env.values())


def test_experiment_end_to_end_and_resume(tmp_path, monkeypatch):
    raw = write_fake_baf(tmp_path / "raw", variants=("Base",), n=40_000, seed=6)
    cfg = yaml.safe_load(open("configs/baf_cascade.yaml", encoding="utf-8"))
    cfg.pop("smoke")
    cfg.update(seeds=[0], gate_retention=[0.95, 0.99], raw_dir=raw.as_posix(),
               cache_dir=(tmp_path / "cache").as_posix(), gate_features=GATE,
               timing={"rows": 100000, "warmup": 0, "runs": 2})
    cfg["model"] = {"params_from": None, "num_threads": 1}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = baf_cascade.run(path, out_dir=tmp_path / "out")
    rows = pd.read_csv(out / "baf_cascade.csv")
    assert len(rows) == 2 and rows["share_to_stage2"].between(0, 1).all()
    assert rows["test_fpr_cascade"].max() < 0.10 and (rows["speedup"] > 0).all()
    assert json.loads((out / "baf_cascade_env.json").read_text())["python"]
    summary = pd.read_csv(out / "baf_cascade_summary.csv")
    assert "recall_loss_mean" in summary.columns
    calls = []
    monkeypatch.setattr(baf_cascade, "evaluate_cascade", lambda *a, **k: calls.append(1))
    baf_cascade.run(path, out_dir=out)
    assert calls == []


def test_threshold_at_most_never_splits_ties():
    from fraudmon.cascade import _threshold_at_most

    s = np.sort(np.array([1.0, 2.0, 2.0, 2.0, 3.0, 4.0]))
    assert (s >= _threshold_at_most(s, 2)).sum() <= 2
    assert _threshold_at_most(s, 2) == 3.0
    assert _threshold_at_most(s, 5) == 2.0 and (s >= 2.0).sum() == 5  # 4th..: ties stay together
    assert _threshold_at_most(s, 0) == float("inf")
    assert _threshold_at_most(s, 6) == 1.0
    assert _threshold_at_most(np.full(5, 7.0), 3) == float("inf")  # all tied above the cap
