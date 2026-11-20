import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from fraudmon.experiments import gaussian_scaling as gs
from fraudmon.runtime import (
    Run,
    cli,
    load_config,
    make_key,
    merge_checkpoints,
    run_parallel,
)

CALLS: list[tuple[int, str]] = []


def toy_run(config_path, *, smoke=False, seeds=None, resume=True, out_dir=None):
    """Minimal experiment: one cell per (seed, i); writes a summary of what the folder holds."""
    cfg = load_config(config_path, smoke=smoke, seeds=seeds)
    run = Run(cfg["name"], cfg, out_dir=out_dir, resume=resume)
    keys = [make_key(seed=s, i=i) for s in cfg["seeds"] for i in range(3)]
    for key in run.cells(keys):
        CALLS.append((0, key))
        run.save(key, {"value": int(key.split("seed=")[1].split("|")[0]) * 10})
    (run.out_dir / "summary.json").write_text(
        json.dumps(sorted(k for k, _ in run.items())), encoding="utf-8"
    )
    run.finish()
    return run.out_dir


def _toy_cfg(tmp_path: Path) -> Path:
    path = tmp_path / "toy.yaml"
    path.write_text(yaml.safe_dump({"name": "toy", "seeds": [0, 1, 2]}), encoding="utf-8")
    return path


def test_merge_checkpoints_dedupes_and_ignores_truncated_lines(tmp_path):
    a, b, target = tmp_path / "a", tmp_path / "b", tmp_path / "t"
    for d in (a, b, target):
        d.mkdir()
    (a / "checkpoint.jsonl").write_text('{"key": "k1", "value": 1}\n{"key": "k2", "value": 2}\n')
    (b / "checkpoint.jsonl").write_text(
        '{"key": "k2", "value": 99}\n{"key": "k3", "value": 3}\n{"ke'
    )
    (target / "checkpoint.jsonl").write_text('{"key": "k0", "value": 0}\n')
    assert merge_checkpoints(target, [a, b, tmp_path / "missing"]) == 3
    run = Run("x", {"seeds": [0]}, out_dir=target)
    assert dict(run.items()) == {"k0": 0, "k1": 1, "k2": 2, "k3": 3}  # first writer wins
    assert merge_checkpoints(target, [a, b]) == 0  # idempotent


def test_run_parallel_with_threads_merges_and_summarises(tmp_path):
    out = run_parallel(
        toy_run, _toy_cfg(tmp_path), workers=3, out_dir=tmp_path / "out", executor="thread"
    )
    keys = json.loads((out / "summary.json").read_text())
    assert len(keys) == 9 and {f"seed={s}" for s in range(3)} <= {k.split("|")[1] for k in keys}
    assert (out / "_workers" / "seed_1" / "checkpoint.jsonl").exists()
    before = len(CALLS)
    run_parallel(
        toy_run, _toy_cfg(tmp_path), workers=3, out_dir=tmp_path / "out", executor="thread"
    )
    assert len(CALLS) == before  # resume: nothing recomputed


def test_parallel_extends_existing_results_with_new_seeds(tmp_path):
    cfg = _toy_cfg(tmp_path)
    out = tmp_path / "out"
    run_parallel(toy_run, cfg, seeds=[0], workers=2, out_dir=out, executor="thread")
    before = len(CALLS)
    run_parallel(toy_run, cfg, seeds=[0, 1, 2], workers=2, out_dir=out, executor="thread")
    assert len(CALLS) - before == 6  # only seeds 1 and 2 ran
    assert len(json.loads((out / "summary.json").read_text())) == 9


def test_parallel_refuses_fresh_and_propagates_worker_errors(tmp_path):
    with pytest.raises(ValueError, match="always resume"):
        run_parallel(toy_run, _toy_cfg(tmp_path), resume=False, out_dir=tmp_path / "o")

    def boom(*a, **k):
        raise RuntimeError("worker failed")

    with pytest.raises(RuntimeError, match="worker failed"):
        run_parallel(
            boom, _toy_cfg(tmp_path), workers=2, out_dir=tmp_path / "o2", executor="thread"
        )


def test_cli_workers_flag_routes_to_parallel(tmp_path, monkeypatch, capsys):
    seen = {}
    monkeypatch.setattr("fraudmon.runtime.run_parallel",
                        lambda fn, cfg, **kw: seen.update(cfg=cfg, **kw) or tmp_path)
    rc = cli(toy_run, description="d", default_config="x.yaml",
             argv=["--workers", "4", "--seed", "1", "2", "--smoke"])
    assert rc == 0 and seen["workers"] == 4 and seen["seeds"] == [1, 2] and seen["smoke"] is True


TINY = {
    "name": "gaussian_scaling", "seeds": [0],
    "generator": {"mimicry_m": 0.35, "train_n": 5000, "train_pi": 0.1},
    "reference_n": 5000, "prevalence": [0.1, 0.2], "window_sizes": [200, 800],
    "windows": {"per_cell": 12, "min_per_cell": 10, "row_budget_per_cell": None},
    "n_bins": 10, "pseudocount": 0.5, "fwdt_bins": 20, "alert_fpr": 0.05, "false_alarm": 0.05,
    "power_target": 0.8, "detectors": ["psi_x1", "alert_rate", "fwdt_static"], "theory_feature": 0,
}


def test_real_process_pool_matches_a_sequential_run(tmp_path):
    cfg = tmp_path / "g.yaml"
    cfg.write_text(yaml.safe_dump(TINY), encoding="utf-8")
    seq = gs.run(cfg, seeds=[0, 1], out_dir=tmp_path / "seq")
    par = run_parallel(gs.run, cfg, seeds=[0, 1], workers=2, out_dir=tmp_path / "par")
    pd.testing.assert_frame_equal(
        pd.read_csv(seq / "gaussian_scaling_power.csv"),
        pd.read_csv(par / "gaussian_scaling_power.csv"),
    )
