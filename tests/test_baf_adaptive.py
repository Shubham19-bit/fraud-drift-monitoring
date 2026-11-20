import warnings

import pandas as pd
import pytest
import yaml

from fraudmon.data.fake_baf import write_fake_baf
from fraudmon.experiments import baf_adaptive as ba


def _cfg(tmp_path):
    raw = write_fake_baf(tmp_path / "raw", variants=("Base",), n=30_000, seed=9)
    cfg = yaml.safe_load(open("configs/baf_adaptive.yaml", encoding="utf-8"))
    cfg.pop("smoke")
    cfg.update(
        seeds=[0], variants=["Base"], window_sizes=[1500], prevalence=[0.1],
        windows_per_cell=8, raw_dir=raw.as_posix(), cache_dir=(tmp_path / "cache").as_posix(),
        detectors=["psi_max", "alert_rate", "fwdt_static", "labelled"], recent_n=2000,
        reference_n=20000, headline_scenario="mimicry_a1.0_k3",
    )
    cfg["model"] = {"params_from": None, "num_threads": 1}
    cfg["scenarios"]["mimicry"] = {"alpha": [1.0], "k": [3]}
    cfg["attack"].update(
        k=[3], coverage=[1.0, 0.5], band_design={"pi": 0.1, "n": 1500},
        band_search={"ref_n": 20000, "null_windows": 15, "probe_windows": 5, "bisection_steps": 3},
        candidate_features=5, n_quantiles=4,
    )
    path = tmp_path / "a.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("adaptive")
    path = _cfg(tmp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = ba.run(path, out_dir=tmp / "out")
    return path, out


def test_attacker_labels():
    assert ba.attacker_label("mimicry_a1.0_k5") == "naive mimicry"
    assert ba.attacker_label("adaptA_cov0.5_k3") == "monitor-aware (50% monitored)"
    assert ba.attacker_label("adaptB_k10") == "model-aware"


def test_outputs_and_scenarios(output):
    _, out = output
    for name in ("baf_adaptive_power.csv", "baf_adaptive_harm.csv", "baf_adaptive_summary.csv",
                 "config.resolved.yaml"):
        assert (out / name).exists(), name
    for ext in ("pdf", "png"):
        assert (out / "figures" / f"fig_adaptive_detection.{ext}").exists()
    harm = pd.read_csv(out / "baf_adaptive_harm.csv")
    assert set(harm["scenario"]) == {
        "mimicry_a1.0_k3", "adaptA_cov1.0_k3", "adaptA_cov0.5_k3", "adaptB_k3"
    }
    assert harm["evasion"].between(0, 1).all()
    # distinct features touched across rows: fixed by k for naive/A; <= candidates for B (the
    # per-row budget of B is checked in test_adaptive.py)
    fixed = harm[~harm["scenario"].str.startswith("adaptB")]
    assert (fixed["n_features_changed"] <= 3).all()
    assert (harm.loc[harm["scenario"].str.startswith("adaptB"), "n_features_changed"] <= 5).all()
    power = pd.read_csv(out / "baf_adaptive_power.csv")
    assert power["power"].between(0, 1).all() and "natural" not in set(power["scenario"])


def test_model_aware_attacker_costs_the_model_more_than_it_changes_inputs(output):
    _, out = output
    harm = pd.read_csv(out / "baf_adaptive_harm.csv").set_index("scenario")
    # B optimises the model's score directly with the same feature budget as the naive attacker
    assert harm.loc["adaptB_k3", "recall_drop"] >= harm.loc["mimicry_a1.0_k3", "recall_drop"] - 0.02
    assert harm.loc["adaptB_k3", "recall_drop"] > 0


def test_resume_recomputes_nothing(output, monkeypatch):
    path, out = output
    calls = []
    monkeypatch.setattr(ba, "build_context", lambda *a, **k: calls.append(1))
    ba.run(path, out_dir=out)
    assert calls == []


def test_k_lists_must_match(tmp_path):
    cfg = yaml.safe_load(open(_cfg(tmp_path), encoding="utf-8"))
    cfg["attack"]["k"] = [5]
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="attack.k"):
        ba.run(bad, out_dir=tmp_path / "o")
