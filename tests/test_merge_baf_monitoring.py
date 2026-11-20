"""Tests for scripts/03b_merge_baf_monitoring.py (merge + completeness check)."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "03b_merge_baf_monitoring.py"
spec = importlib.util.spec_from_file_location("merge_script", SCRIPT)
merge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(merge)

CFG = {
    "variants": ["Base", "IV"],
    "seeds": [0, 1],
    "prevalence": [0.01, 0.03],
    "window_sizes": [1000, 2000],
}


def test_expected_keys_count_and_unique() -> None:
    keys = merge.expected_keys(CFG)
    # per (variant, seed): 2 pi x 2 n cells + 1 harm row
    assert len(keys) == 2 * 2 * (4 + 1)
    assert len(set(keys)) == len(keys)


def test_recorded_keys_skips_truncated_lines(tmp_path: Path) -> None:
    good = json.dumps({"key": "cell|a", "value": 1})
    (tmp_path / "checkpoint.jsonl").write_text(good + '\n{"key": "cell|b", "val', encoding="utf-8")
    assert merge.recorded_keys(tmp_path) == {"cell|a"}
    assert merge.recorded_keys(tmp_path / "missing") == set()


def test_incomplete_merge_is_reported(tmp_path: Path) -> None:
    keys = merge.expected_keys(CFG)
    src, target = tmp_path / "src", tmp_path / "target"
    src.mkdir()
    (src / "checkpoint.jsonl").write_text(
        "\n".join(json.dumps({"key": k, "value": 0}) for k in keys[:-1]) + "\n", encoding="utf-8"
    )
    from fraudmon.runtime import merge_checkpoints

    assert merge_checkpoints(target, [src]) == len(keys) - 1
    assert merge_checkpoints(target, [src]) == 0  # idempotent
    missing = [k for k in keys if k not in merge.recorded_keys(target)]
    assert missing == [keys[-1]]


CONFIG = SCRIPT.parent.parent / "configs" / "baf_monitoring.yaml"


@pytest.mark.skipif(not CONFIG.exists(), reason="no config")
def test_real_config_has_expected_size() -> None:
    from fraudmon.runtime import load_config

    cfg = load_config(CONFIG)
    # 3 variants x 5 seeds x (4 pi x 6 n cells + 1 harm row)
    assert len(merge.expected_keys(cfg)) == 3 * 5 * 25
