from pathlib import Path

import numpy as np
import pytest
import yaml

from fraudmon.runtime import Run, cli, deep_merge, load_config, make_key


def _write_cfg(tmp_path: Path) -> Path:
    cfg = {
        "name": "demo",
        "grid": {"pi": [0.01, 0.02], "n": [1000, 5000]},
        "smoke": {"seeds": [0], "grid": {"pi": [0.02], "n": [1000]}},
    }
    path = tmp_path / "demo.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_deep_merge_replaces_lists_and_keeps_other_keys():
    base = {"a": {"x": [1, 2], "y": 1}, "b": 2}
    merged = deep_merge(base, {"a": {"x": [9]}})
    assert merged == {"a": {"x": [9], "y": 1}, "b": 2}
    assert base["a"]["x"] == [1, 2]  # input untouched


def test_load_config_full_and_smoke(tmp_path):
    path = _write_cfg(tmp_path)
    full = load_config(path)
    assert full["grid"]["pi"] == [0.01, 0.02]
    assert full["seeds"] == [0, 1, 2, 3, 4]
    assert full["smoke_mode"] is False
    assert "smoke" not in full

    small = load_config(path, smoke=True)
    assert small["grid"] == {"pi": [0.02], "n": [1000]}
    assert small["seeds"] == [0]
    assert small["smoke_mode"] is True


def test_load_config_seed_override_wins(tmp_path):
    cfg = load_config(_write_cfg(tmp_path), smoke=True, seeds=[7, 8])
    assert cfg["seeds"] == [7, 8]


def test_make_key_is_order_independent():
    assert make_key(b=1, a=2) == make_key(a=2, b=1) == "a=2|b=1"


def test_run_writes_resolved_config_and_resumes(tmp_path):
    cfg = load_config(_write_cfg(tmp_path))
    out = tmp_path / "out"
    run = Run("demo", cfg, out_dir=out)
    assert (out / "config.resolved.yaml").exists()
    keys = [make_key(seed=s) for s in range(4)]
    for key in run.cells(keys):
        run.save(key, {"v": np.float64(1.5), "arr": np.arange(2)})
        if key == keys[1]:
            break  # simulate an interrupted run after two finished cells
    assert run.is_done(keys[0]) and run.is_done(keys[1]) and not run.is_done(keys[2])

    resumed = Run("demo", cfg, out_dir=out)
    assert resumed.is_done(keys[1])
    assert resumed.get(keys[1]) == {"v": 1.5, "arr": [0, 1]}
    assert list(resumed.cells(keys)) == keys[2:]


def test_run_tolerates_truncated_checkpoint_line(tmp_path):
    cfg = load_config(_write_cfg(tmp_path))
    run = Run("demo", cfg, out_dir=tmp_path / "out")
    run.save("a", 1)
    with run.checkpoint_path.open("a", encoding="utf-8") as fh:
        fh.write('{"key": "b", "val')  # cut mid-write
    assert Run("demo", cfg, out_dir=tmp_path / "out").is_done("a")


def test_run_refuses_to_resume_with_different_config(tmp_path):
    cfg = load_config(_write_cfg(tmp_path))
    out = tmp_path / "out"
    Run("demo", cfg, out_dir=out).save("a", 1)
    changed = {**cfg, "grid": {"pi": [0.5], "n": [1]}}
    with pytest.raises(ValueError, match="Config differs"):
        Run("demo", changed, out_dir=out)
    fresh = Run("demo", changed, out_dir=out, resume=False)
    assert not fresh.is_done("a")


def test_run_allows_extending_the_seed_list_on_resume(tmp_path):
    cfg = {**load_config(_write_cfg(tmp_path)), "seeds": [0]}
    out = tmp_path / "out"
    Run("demo", cfg, out_dir=out).save("seed=0", 1)
    more = Run("demo", {**cfg, "seeds": [0, 1, 2]}, out_dir=out)
    assert more.is_done("seed=0")
    saved = yaml.safe_load((out / "config.resolved.yaml").read_text(encoding="utf-8"))
    assert saved["seeds"] == [0, 1, 2]  # resolved config records the latest seed list


def test_smoke_runs_go_under_results_smoke(tmp_path):
    cfg = load_config(_write_cfg(tmp_path), smoke=True)
    run = Run("demo", cfg)
    try:
        assert run.out_dir.parts[-3:] == ("results", "smoke", "demo")
    finally:
        for f in run.out_dir.iterdir():
            f.unlink()
        run.out_dir.rmdir()


def test_finish_writes_run_info(tmp_path):
    run = Run("demo", load_config(_write_cfg(tmp_path)), out_dir=tmp_path / "out")
    run.save("a", 1)
    info = yaml.safe_load(run.finish().read_text(encoding="utf-8"))
    assert info["status"] == "complete" and info["cells_recorded"] == 1


def test_cli_passes_arguments_to_run_fn(tmp_path, capsys):
    seen = {}

    def fake_run(config, *, smoke, seeds, resume, out_dir):
        seen.update(config=config, smoke=smoke, seeds=seeds, resume=resume, out_dir=out_dir)
        return tmp_path

    rc = cli(
        fake_run,
        description="d",
        default_config="configs/x.yaml",
        argv=["--smoke", "--seed", "1", "2", "--fresh"],
    )
    assert rc == 0
    assert seen == {
        "config": "configs/x.yaml",
        "smoke": True,
        "seeds": [1, 2],
        "resume": False,
        "out_dir": None,
    }
    assert "Results written to" in capsys.readouterr().out
