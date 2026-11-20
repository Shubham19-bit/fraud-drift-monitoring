from pathlib import Path

import pandas as pd
import yaml

from fraudmon.experiments import gaussian_scaling as gs

TINY = {
    "name": "gaussian_scaling",
    "seeds": [0],
    "generator": {"mimicry_m": 0.35, "train_n": 5000, "train_pi": 0.1},
    "reference_n": 5000,
    "prevalence": [0.1, 0.2],
    "window_sizes": [200, 800],
    "windows": {"per_cell": 20, "min_per_cell": 10, "row_budget_per_cell": None},
    "n_bins": 10,
    "pseudocount": 0.5,
    "alert_fpr": 0.05,
    "false_alarm": 0.05,
    "power_target": 0.8,
    "detectors": ["psi_x1", "psi_max", "ks_x1", "alert_rate"],
    "theory_feature": 0,
}


def _write(tmp_path: Path) -> Path:
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(TINY), encoding="utf-8")
    return path


def test_windows_for_respects_budget_and_floor():
    w = {"per_cell": 500, "min_per_cell": 100, "row_budget_per_cell": 50_000_000}
    assert gs.windows_for(1000, w) == 500
    assert gs.windows_for(200_000, w) == 250
    assert gs.windows_for(500_000, w) == 100
    assert gs.windows_for(5_000_000, w) == 100
    assert gs.windows_for(500_000, {**w, "row_budget_per_cell": None}) == 500


def test_end_to_end_tiny_run_writes_outputs_and_resumes(tmp_path, monkeypatch):
    out = gs.run(_write(tmp_path), out_dir=tmp_path / "out")
    for name in (
        "config.resolved.yaml", "checkpoint.jsonl", "run_info.json",
        "gaussian_scaling_power.csv", "gaussian_scaling.csv", "gaussian_scaling_pooled.csv",
        "gaussian_scaling_slopes.csv", "gaussian_scaling_theory.csv",
    ):
        assert (out / name).exists(), name
    power = pd.read_csv(out / "gaussian_scaling_power.csv")
    assert len(power) == 1 * 2 * 2 * 4  # seeds x pi x n x detectors
    assert power["power"].between(0, 1).all()
    assert (out / "checkpoint.jsonl").read_text().count("\n") == 4

    calls = []
    monkeypatch.setattr(gs, "_run_cell", lambda *a, **k: calls.append(1))
    gs.run(_write(tmp_path), out_dir=tmp_path / "out")
    assert calls == []  # everything was checkpointed; nothing recomputed


def test_same_seed_gives_identical_results(tmp_path):
    a = gs.run(_write(tmp_path), out_dir=tmp_path / "a")
    b = gs.run(_write(tmp_path), out_dir=tmp_path / "b")
    pd.testing.assert_frame_equal(
        pd.read_csv(a / "gaussian_scaling_power.csv"), pd.read_csv(b / "gaussian_scaling_power.csv")
    )


def test_power_rises_with_prevalence_for_alert_rate(tmp_path):
    cfg = {**TINY, "prevalence": [0.02, 0.2], "window_sizes": [2000],
           "windows": {"per_cell": 60, "min_per_cell": 60, "row_budget_per_cell": None}}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out = gs.run(path, out_dir=tmp_path / "o")
    power = pd.read_csv(out / "gaussian_scaling_power.csv")
    alert = power[power["detector"] == "alert_rate"].set_index("pi")["power"]
    assert alert[0.2] > alert[0.02]
