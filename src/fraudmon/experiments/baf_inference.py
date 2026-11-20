"""Seed-level inference on saved BAF results (desk re-analysis; no model is fitted or re-run).

Reads the per-seed tables of the monitoring, adaptive-attacker and cost/fairness experiments and
writes, under ``results/baf_inference/``:

* ``monitoring_power_mc.csv`` and ``adaptive_power_mc.csv``: mean power with Monte-Carlo error;
* ``monitoring_nstar_interval.csv``: n* with grid bracket and seed-based "sure" bounds;
* ``monitoring_paired_power.csv`` and ``adaptive_paired_power.csv``: matched-seed power
  differences between detector pairs, with bootstrap interval, sign test and Holm adjustment;
* ``headline_paired_power.csv``: the headline cells of the two tables above;
* ``cost_paired.csv`` (cost ratio against fixed and against retrain-always) and
  ``fairness_seed_ci.csv``.

See :mod:`fraudmon.inference` for the caveats (five seeds, shared fraud pools).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from fraudmon.inference import (
    cost_paired_table,
    nstar_interval_table,
    paired_power_table,
    power_mc_table,
    relative_cost_by_seed,
    seed_mean_table,
)
from fraudmon.runtime import Run, load_config, repo_root
from fraudmon.seeding import set_global_seed

MONITOR_CELL = ["variant", "scenario", "pi", "n"]
ADAPTIVE_CELL = ["variant", "attacker", "k", "scenario", "pi", "n"]


def _read(cfg: dict[str, Any], key: str) -> pd.DataFrame:
    path = Path(cfg["inputs"][key])
    path = path if path.is_absolute() else repo_root() / path
    return pd.read_csv(path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(
    config_path: str | Path,
    *,
    seed: int | None = None,
    out_dir: str | Path | None = None,
) -> Path:
    """Write the inference tables; returns the output folder. ``seed`` drives the bootstrap."""
    cfg = load_config(config_path if Path(config_path).exists() else repo_root() / config_path)
    if seed is not None:
        cfg["seed"] = int(seed)
    rng = set_global_seed(int(cfg["seed"]))
    n_boot = int(cfg["n_boot"])
    target = float(cfg["power_target"])
    pairs = [tuple(p) for p in cfg["pairs"]]

    run_ = Run(cfg["name"], cfg, out_dir=out_dir, resume=False)
    out = run_.out_dir

    monitor = _read(cfg, "monitoring_power")
    adaptive = _read(cfg, "adaptive_power")

    power_mc_table(monitor, MONITOR_CELL).to_csv(out / "monitoring_power_mc.csv", index=False)
    power_mc_table(adaptive, ADAPTIVE_CELL).to_csv(out / "adaptive_power_mc.csv", index=False)

    nstar_interval_table(monitor, ["variant", "scenario"], target).to_csv(
        out / "monitoring_nstar_interval.csv", index=False
    )

    scen = monitor[monitor["scenario"].isin(cfg["monitoring_scenarios"])]
    mon_paired = paired_power_table(scen, pairs, MONITOR_CELL, n_boot, rng)
    ada_paired = paired_power_table(adaptive, pairs, ADAPTIVE_CELL, n_boot, rng)
    mon_paired.to_csv(out / "monitoring_paired_power.csv", index=False)
    ada_paired.to_csv(out / "adaptive_paired_power.csv", index=False)

    head = cfg["headline"]
    mon_head = mon_paired[
        (mon_paired["scenario"] == head["scenario"])
        & (mon_paired["pi"] == head["pi"])
        & (mon_paired["n"] == head["n"])
    ].assign(source="monitoring_headline")
    ada_head = ada_paired[
        (ada_paired["pi"] == head["adaptive_pi"])
        & (ada_paired["n"] == head["adaptive_n"])
        & (ada_paired["k"] == head["adaptive_k"])
    ].assign(source="adaptive")
    pd.concat([mon_head, ada_head], ignore_index=True).to_csv(
        out / "headline_paired_power.csv", index=False
    )

    cost = _read(cfg, "cost_records")
    keys = list(cfg["cost"]["setting_keys"])
    cost_tables = []
    for baseline in (cfg["cost"]["baseline"], cfg["cost"]["extra_baseline"]):
        ratios = relative_cost_by_seed(cost, baseline, keys)
        cost_tables.append(cost_paired_table(ratios, keys, baseline, n_boot, rng))
    pd.concat(cost_tables, ignore_index=True).to_csv(out / "cost_paired.csv", index=False)

    fair = _read(cfg, "fairness_delta")
    seed_mean_table(fair, ["variant", "policy"], list(cfg["fairness"]["value_cols"]), n_boot, rng
                    ).to_csv(out / "fairness_seed_ci.csv", index=False)

    inputs = {}
    for key, rel in cfg["inputs"].items():
        path = Path(rel) if Path(rel).is_absolute() else repo_root() / rel
        inputs[key] = {"path": str(rel), "sha256": _sha256(path)}
    (out / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n", encoding="utf-8")
    run_.finish()
    return out
