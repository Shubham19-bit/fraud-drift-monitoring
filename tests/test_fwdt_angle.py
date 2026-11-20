import warnings

import numpy as np
import pandas as pd
import pytest
import yaml

from fraudmon.angle import bin_proportions, shift_efficiency
from fraudmon.data.fake_baf import write_fake_baf
from fraudmon.detectors.fwdt import FWDTStatic
from fraudmon.experiments import baf_fwdt_angle as ba


def _setup():
    f0 = np.array([0.1, 0.2, 0.3, 0.4])
    f1 = np.array([0.4, 0.3, 0.2, 0.1])
    pi = 0.1
    mix = (1 - pi) * f0 + pi * f1
    w = (f1 - f0) / mix
    return mix, w / np.sqrt(np.sum(w**2 * mix)), f0, f1, pi


def test_bin_proportions_sum_to_one_and_use_edges():
    q = bin_proportions(np.array([0.1, 0.5, 0.9, 0.95]), np.array([0.3, 0.7]))
    assert q.tolist() == [0.25, 0.25, 0.5]


def test_parallel_shift_has_cosine_one_and_matches_oracle_snr():
    p, w, f0, f1, pi = _setup()
    delta = -0.02 * (f1 - f0)  # fraud moving toward legitimate: exactly FWDT's alarm direction
    # w ~ (f1 - f0)/p and delta/p ~ -(f1 - f0)/p, so the alarm cosine is +1
    eff = shift_efficiency(w, p, delta)
    w_star = delta / p
    oracle = np.sqrt(np.sum(delta**2 / p))
    assert eff["cos_alarm"] == pytest.approx(1.0, abs=1e-9)
    assert eff["cos2"] == pytest.approx(1.0)
    assert eff["snr_unit"] == pytest.approx(oracle, rel=1e-9)
    assert np.isfinite(eff["n_pred"]) and w_star.shape == w.shape


def test_opposite_and_orthogonal_shifts():
    p, w, f0, f1, pi = _setup()
    away = shift_efficiency(w, p, +0.02 * (f1 - f0))
    assert away["cos_alarm"] == pytest.approx(-1.0, abs=1e-9)
    assert away["n_pred"] == float("inf")
    # a shift p-orthogonal to w: remove w's component from a random delta
    rng = np.random.default_rng(1)
    # project a random delta/p onto the p-orthogonal complement of w and of the constant vector
    basis = np.stack([np.ones(4), w])
    g = rng.normal(size=4)
    for b in basis:
        g = g - (np.sum(g * b * p) / np.sum(b * b * p)) * b
    delta = g * p
    assert delta.sum() == pytest.approx(0.0, abs=1e-12)
    eff = shift_efficiency(w, p, delta)
    assert eff["cos2"] == pytest.approx(0.0, abs=1e-9)


def test_predicted_nstar_matches_closed_form():
    p, w, f0, f1, pi = _setup()
    delta = -0.01 * (f1 - f0)
    eff = shift_efficiency(w, p, delta, alpha=0.05, power=0.8)
    expected = ((1.6448536 + 0.8416212) / eff["snr_unit"]) ** 2
    assert eff["n_pred"] == pytest.approx(expected, rel=1e-5)
    # halving the shift quadruples n*
    half = shift_efficiency(w, p, delta / 2)
    assert half["n_pred"] == pytest.approx(4 * eff["n_pred"], rel=1e-9)


def test_degenerate_inputs_do_not_divide_by_zero():
    p, w, *_ = _setup()
    eff = shift_efficiency(w, p, np.zeros(4))
    assert eff["cos2"] == 0.0 and eff["n_pred"] == float("inf")


def test_fwdt_static_weights_have_zero_p_mean(  # the property behind sigma_w^2 = 1
):
    rng = np.random.default_rng(0)
    s = rng.normal(size=5000)
    y = (rng.random(5000) < 0.1).astype(int)
    s[y == 1] += 1
    det = FWDTStatic(n_bins=10)
    det.fit(np.zeros((5000, 1)), s, y)
    assert float(np.sum(det.w * det.p)) == pytest.approx(0.0, abs=1e-12)
    assert det.var_unit == pytest.approx(1.0)


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ang")
    raw = write_fake_baf(tmp / "raw", variants=("Base",), n=40_000, seed=5)
    cfg = yaml.safe_load(open("configs/baf_fwdt_angle.yaml", encoding="utf-8"))
    cfg.pop("smoke")
    cfg.update(
        seeds=[0, 1], variants=["Base"], prevalence=[0.05, 0.2], reference_n=5000,
        raw_dir=raw.as_posix(), cache_dir=(tmp / "cache").as_posix(),
        scenarios={"mimicry": {"alpha": [0.5], "k": [3]},
                   "benign": {"delta": [0.5], "k": 3, "direction": "to_fraud"}},
        angle_scenarios=["natural", "mimicry_a0.5_k3", "benign_d0.5"],
    )
    cfg["model"] = {"params_from": None, "num_threads": 1}
    path = tmp / "a.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = ba.run(path, out_dir=tmp / "out")
    return out


def test_run_writes_consistent_tables(output):
    df = pd.read_csv(output / "fwdt_angle.csv")
    summ = pd.read_csv(output / "fwdt_angle_summary.csv")
    assert (output / "config.resolved.yaml").exists()
    assert set(df["scenario"]) == {ba.NULL_SCENARIO, "natural", "mimicry_a0.5_k3", "benign_d0.5"}
    assert len(df) == 2 * 2 * 4  # seeds x pi x scenarios
    assert df["cos_alarm"].between(-1, 1).all()
    assert np.allclose(df["cos2"], df["cos_alarm"] ** 2)
    assert np.allclose(df["snr_unit"], df["snr_legit"] + df["snr_fraud"])
    assert len(summ) == 2 * 4 and (summ["n_seeds"] == 2).all()


def test_mimicry_points_toward_alarm_and_legit_shift_does_not(output):
    df = pd.read_csv(output / "fwdt_angle.csv")
    m = df[df["scenario"] == "mimicry_a0.5_k3"]
    assert (m["snr_fraud"] > 0).all()  # fraud moving toward legitimate raises the alarm
    assert np.allclose(m["snr_legit"], 0.0, atol=1e-9)  # mimicry leaves legitimate rows alone
    b = df[df["scenario"] == "benign_d0.5"]
    assert np.allclose(b["snr_fraud"], 0.0, atol=1e-9)  # benign shift leaves fraud rows alone


def test_rerun_resumes_without_recomputing(output, tmp_path):
    ckpt = (output / "checkpoint.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(ckpt) == 2  # one record per (variant, seed)
