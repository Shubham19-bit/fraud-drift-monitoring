import warnings

import pandas as pd
import pytest
import yaml

from fraudmon.data.fake_baf import write_fake_baf
from fraudmon.experiments import baf_monitoring as bm


def _cfg(tmp_path):
    raw = write_fake_baf(tmp_path / "raw", variants=("Base",), n=40_000, seed=5)
    cfg = yaml.safe_load(open("configs/baf_monitoring.yaml", encoding="utf-8"))
    cfg.pop("smoke")
    cfg.update(
        seeds=[0], variants=["Base"], prevalence=[0.05, 0.2], window_sizes=[500, 2000],
        windows_per_cell=10, raw_dir=raw.as_posix(), cache_dir=(tmp_path / "cache").as_posix(),
        detectors=["psi_max", "ks_bonf", "mmd", "bbsd_ks", "alert_rate", "fwdt_static",
                   "fwdt_delayed", "labelled"],
        detector_max_windows={"mmd": 5}, recent_n=2000, max_samples=300,
        headline_scenario="mimicry_a0.5_k3",
        scenarios={"mimicry": {"alpha": [0.0, 0.5, 1.0], "k": [3]},
                   "benign": {"delta": [0.5], "k": 3, "direction": "to_fraud"}},
    )
    cfg["model"] = {"params_from": None, "num_threads": 1}
    path = tmp_path / "m.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mon")
    path = _cfg(tmp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = bm.run(path, out_dir=tmp / "out")
    return path, out, tmp


def test_outputs_exist_and_are_consistent(output):
    _, out, _ = output
    for name in ("baf_monitoring_power.csv", "baf_nstar.csv", "baf_nstar_by_seed.csv",
                 "baf_nstar_slopes.csv", "baf_monitoring_harm.csv", "config.resolved.yaml"):
        assert (out / name).exists(), name
    for fig in ("fig_nstar_vs_prevalence_baf", "fig_power_vs_window",
                "fig_benign_false_alarm", "fig_power_vs_harm"):
        for ext in ("pdf", "png"):
            assert (out / "figures" / f"{fig}.{ext}").exists()
    power = pd.read_csv(out / "baf_monitoring_power.csv")
    assert power["power"].between(0, 1).all()
    expected = {"natural", "mimicry_a0.0_k3", "mimicry_a0.5_k3", "mimicry_a1.0_k3",
                "benign_d0.5"}
    assert set(power["scenario"]) == expected
    names = set(power["detector"])
    assert {"fwdt_delayed:fresh", "fwdt_delayed:stale", "labelled", "psi_max"} <= names
    # 2 prevalences x 2 window sizes x 1 seed
    assert len(power[(power["detector"] == "psi_max") & (power["scenario"] == "natural")]) == 4


def test_mimicry_harm_grows_with_alpha_and_benign_raises_fpr(output):
    _, out, _ = output
    harm = pd.read_csv(out / "baf_monitoring_harm.csv").set_index("scenario")
    assert harm.loc["base", "recall_drop"] == 0
    assert harm.loc["mimicry_a0.0_k3", "recall_drop"] == pytest.approx(0.0, abs=1e-12)
    assert harm.loc["mimicry_a1.0_k3", "recall_drop"] >= harm.loc["mimicry_a0.5_k3", "recall_drop"]
    assert harm.loc["mimicry_a1.0_k3", "recall_drop"] > 0
    assert harm.loc["benign_d0.5", "fpr_rise"] > 0


def test_capped_detector_uses_fewer_windows(output):
    _, out, _ = output
    power = pd.read_csv(out / "baf_monitoring_power.csv")
    assert (power.loc[power["detector"] == "mmd", "windows"] == 5).all()
    assert (power.loc[power["detector"] == "psi_max", "windows"] == 10).all()


def test_resume_does_nothing_and_results_are_deterministic(output, monkeypatch):
    path, out, tmp = output
    calls = []
    monkeypatch.setattr(bm, "build_context", lambda *a, **k: calls.append(1))
    bm.run(path, out_dir=out)
    assert calls == []
    monkeypatch.undo()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = bm.run(path, out_dir=tmp / "out2")
    a = pd.read_csv(out / "baf_monitoring_power.csv")
    b = pd.read_csv(again / "baf_monitoring_power.csv")
    pd.testing.assert_frame_equal(a, b)


def test_alpha_zero_scenario_is_paired_with_the_null_window(output):
    """Injected scenarios reuse the null windows, so alpha = 0 reproduces the null exactly."""
    _, out, _ = output
    import json

    cells = [json.loads(line) for line in open(out / "checkpoint.jsonl", encoding="utf-8")]
    cells = [c["value"] for c in cells if c["key"].startswith("cell|")]
    assert cells
    for cell in cells:
        for name, det in cell["detectors"].items():
            if name.startswith("mmd") or name.startswith("fwdt_delayed:fresh"):
                continue  # mmd subsamples per call; fresh recent window differs per scenario
            zero = det["scenarios"]["mimicry_a0.0_k3"]
            assert zero["mean"] == pytest.approx(det["null_mean"], rel=1e-9, abs=1e-12), name


def test_scenario_source_test_injects_into_test_pool(tmp_path):
    cfg = yaml.safe_load(open(_cfg(tmp_path), encoding="utf-8"))
    cfg["scenario_source"] = "test"
    cfg["detectors"] = ["psi_max", "bbsd_ks"]
    cfg["prevalence"], cfg["window_sizes"], cfg["windows_per_cell"] = [0.1], [500], 6
    cfg["scenarios"]["mimicry"]["alpha"] = [1.0]
    ctx = bm.build_context(cfg, "Base", 0)
    assert ctx.source == "test"
    nat, mim = ctx.scenario_pools["natural"], ctx.scenario_pools["mimicry_a1.0_k3"]
    assert len(mim.s_fraud) == len(nat.s_fraud) and len(mim.s_legit) == len(nat.s_legit)
    cfg["scenario_source"] = "calibration"
    ctx_c = bm.build_context(cfg, "Base", 0)
    assert len(ctx_c.scenario_pools["mimicry_a1.0_k3"].s_legit) == len(ctx_c.calib.s_legit)
    cfg["scenario_source"] = "nope"
    with pytest.raises(ValueError, match="scenario_source"):
        bm.build_context(cfg, "Base", 0)


def test_windows_for_row_budget_and_floor():
    cfg = {"windows_per_cell": 300, "min_windows": 100, "row_budget_per_scenario": 5_000_000}
    assert bm.windows_for(1000, cfg) == 300
    assert bm.windows_for(20_000, cfg) == 250
    assert bm.windows_for(50_000, cfg) == 100
    assert bm.windows_for(500_000, cfg) == 100
    assert bm.windows_for(50_000, {**cfg, "row_budget_per_scenario": None}) == 300


def test_heavy_detectors_skip_only_non_headline_mimicry():
    cfg = {"detector_max_windows": {"mmd": 10}, "headline_scenario": "mimicry_a0.5_k5"}
    assert bm._skip(cfg, "mmd", "mimicry_a0.25_k3")
    assert not bm._skip(cfg, "mmd", "mimicry_a0.5_k5")
    assert not bm._skip(cfg, "mmd", "natural") and not bm._skip(cfg, "mmd", "benign_d0.5")
    assert not bm._skip(cfg, "psi_max", "mimicry_a0.25_k3")
    assert not bm._skip({**cfg, "heavy_scope": "all"}, "mmd", "mimicry_a0.25_k3")


def test_reference_is_resampled_at_the_window_prevalence(tmp_path):
    """Regression: a natural-prevalence reference made |z| detectors shrink under attack."""
    cfg = yaml.safe_load(open(_cfg(tmp_path), encoding="utf-8"))
    cfg["detectors"] = ["fwdt_static", "alert_rate"]
    cfg["reference_n"] = 40_000
    ctx = bm.build_context(cfg, "Base", 0)
    fwdt = {n: d for n, d, *_ in bm._detector_specs(cfg, ctx, 0.2, 0)}["fwdt_static"]
    assert fwdt.pi == pytest.approx(0.2, abs=0.01)
    fwdt_low = {n: d for n, d, *_ in bm._detector_specs(cfg, ctx, 0.01, 0)}["fwdt_static"]
    assert fwdt_low.pi == pytest.approx(0.01, abs=0.005)
    natural = {**cfg, "reference_at": "natural"}
    nat = {n: d for n, d, *_ in bm._detector_specs(natural, ctx, 0.2, 0)}["fwdt_static"]
    share = len(ctx.ref_pool.s_fraud) / (len(ctx.ref_pool.s_fraud) + len(ctx.ref_pool.s_legit))
    assert nat.pi == pytest.approx(share)
