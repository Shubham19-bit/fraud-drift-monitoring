"""Phase 2c: scaling of the minimum detectable window size n* with fraud prevalence.

For every (seed, pi, n) cell, null windows and mimicry windows are drawn from the Gaussian
generator, each detector's threshold is the (1 - false_alarm) quantile of its null statistics,
and power is the share of mimicry windows above that threshold. Notebook use::

    from fraudmon.experiments.gaussian_scaling import run
    out = run("configs/gaussian.yaml", smoke=True)   # then smoke=False for the full run
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from fraudmon.data.gaussian import sample_gaussian
from fraudmon.detectors import registry
from fraudmon.detectors.base import Detector
from fraudmon.plotting import fig_scaling, save_figure
from fraudmon.runtime import Run, cli, load_config, make_key, repo_root, results_root
from fraudmon.scaling import (
    gaussian_psi_D,
    nstar_table,
    pooled_nstar_table,
    psi_nstar_theory,
    slope_table,
)
from fraudmon.seeding import set_global_seed

SCENARIOS = ("null", "mimicry")


def build_detectors(cfg: dict[str, Any]) -> list[Detector]:
    """Instantiate the detectors named in ``cfg['detectors']`` (see detectors/registry.py)."""
    return registry.build_detectors(cfg["detectors"], cfg)


def windows_for(n: int, wcfg: dict[str, Any]) -> int:
    """Windows per scenario for window size ``n`` under the per-cell row budget."""
    count = int(wcfg["per_cell"])
    budget = wcfg.get("row_budget_per_cell")
    if budget:
        count = min(count, max(int(wcfg["min_per_cell"]), int(budget) // n))
    return count


def _fit_model(cfg: dict[str, Any], seed: int) -> tuple[np.ndarray, float]:
    """Logistic scoring model fit once per seed on a prevalence-balanced training sample."""
    gen = cfg["generator"]
    rng = np.random.default_rng([seed, 1])
    X, y = sample_gaussian(gen["train_n"], gen["train_pi"], rng)
    model = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X, y)
    return model.coef_[0], float(model.intercept_[0])


def _run_cell(
    cfg: dict[str, Any], seed: int, pi: float, n: int, coef: np.ndarray, b: float, ref: dict
) -> dict[str, Any]:
    detectors = ref["detectors"]
    n_windows = windows_for(n, cfg["windows"])
    stats: dict[str, dict[str, np.ndarray]] = {}
    for code, scenario in enumerate(SCENARIOS):
        m = 1.0 if scenario == "null" else cfg["generator"]["mimicry_m"]
        rng = np.random.default_rng([seed, 3, int(round(pi * 1e6)), n, code])
        values = {d.name: np.empty(n_windows) for d in detectors}
        for w in range(n_windows):
            X, _ = sample_gaussian(n, pi, rng, m=m)
            scores = X @ coef + b
            for d in detectors:
                values[d.name][w] = d.statistic(X, scores)
        stats[scenario] = values
    out = {}
    for d in detectors:
        thr = float(np.quantile(stats["null"][d.name], 1.0 - cfg["false_alarm"]))
        out[d.name] = {
            "threshold": thr,
            "power": float(np.mean(stats["mimicry"][d.name] > thr)),
            "null_mean": float(np.mean(stats["null"][d.name])),
            "alt_mean": float(np.mean(stats["mimicry"][d.name])),
        }
    return {"seed": seed, "pi": pi, "n": n, "windows": n_windows, "detectors": out}


def _reference(cfg: dict[str, Any], seed: int, pi: float, coef: np.ndarray, b: float) -> dict:
    rng = np.random.default_rng([seed, 2, int(round(pi * 1e6))])
    X, y = sample_gaussian(cfg["reference_n"], pi, rng)
    scores = X @ coef + b
    detectors = build_detectors(cfg)
    for d in detectors:
        d.fit(X, scores, y)
    return {"detectors": detectors, "n_fraud": int(y.sum())}


def power_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten cell records into one row per (seed, pi, n, detector)."""
    rows = []
    for rec in records:
        for det, vals in rec["detectors"].items():
            rows.append(
                {"seed": rec["seed"], "pi": rec["pi"], "n": rec["n"], "windows": rec["windows"],
                 "detector": det, **vals}
            )
    return pd.DataFrame(rows).sort_values(["detector", "pi", "n", "seed"]).reset_index(drop=True)


def summarize(run: Run, cfg: dict[str, Any]) -> dict[str, Path]:
    """Write power/n*/slope tables and the scaling figure from the recorded cells."""
    power = power_frame(run.values())
    target = cfg["power_target"]
    nstar_seed = nstar_table(power, target)
    nstar_pooled = pooled_nstar_table(power, target)
    slopes = slope_table(nstar_seed, nstar_pooled)

    # Theory line for PSI on the chosen feature (known reference, see docs/theory.md).
    feat, m = cfg["theory_feature"], cfg["generator"]["mimicry_m"]
    theory_rows = []
    for pi in sorted(power["pi"].unique()):
        D = gaussian_psi_D(feat, pi, m, cfg["n_bins"])
        theory_rows.append(
            {"pi": pi, "D": D, "nstar_theory": float(
                psi_nstar_theory(pi, D, cfg["n_bins"], cfg["false_alarm"], target))}
        )
    theory = pd.DataFrame(theory_rows)
    compare = nstar_pooled[nstar_pooled["detector"] == f"psi_x{feat + 1}"].merge(theory, on="pi")
    compare["ratio_empirical_to_theory"] = compare["nstar"] / compare["nstar_theory"]

    paths = {
        "power": run.path("gaussian_scaling_power.csv"),
        "nstar": run.path("gaussian_scaling.csv"),
        "nstar_pooled": run.path("gaussian_scaling_pooled.csv"),
        "slopes": run.path("gaussian_scaling_slopes.csv"),
        "theory": run.path("gaussian_scaling_theory.csv"),
    }
    power.to_csv(paths["power"], index=False)
    nstar_seed.to_csv(paths["nstar"], index=False)
    nstar_pooled.to_csv(paths["nstar_pooled"], index=False)
    slopes.to_csv(paths["slopes"], index=False)
    compare.to_csv(paths["theory"], index=False)

    fig = fig_scaling(
        nstar_pooled,
        (theory["pi"].to_numpy(), theory["nstar_theory"].to_numpy()),
        n_max=float(max(cfg["window_sizes"])),
    )
    # Only a default full run publishes to results/figures; smoke/custom runs keep their own.
    is_default = run.out_dir == results_root() / run.name
    fig_dir = None if is_default else run.out_dir / "figures"
    paths["figure"] = save_figure(fig, "fig_scaling_gaussian", fig_dir)[0]
    return paths


def run(
    config_path: str | Path = "configs/gaussian.yaml",
    *,
    smoke: bool = False,
    seeds: list[int] | None = None,
    resume: bool = True,
    out_dir: str | Path | None = None,
) -> Path:
    """Run (or resume) the Gaussian scaling experiment; returns the output folder."""
    path = Path(config_path)
    if not path.exists():
        path = repo_root() / config_path
    cfg = load_config(path, smoke=smoke, seeds=seeds)
    run_ = Run(cfg["name"], cfg, out_dir=out_dir, resume=resume)

    cells = [
        (seed, pi, n)
        for seed in cfg["seeds"]
        for pi in cfg["prevalence"]
        for n in cfg["window_sizes"]
    ]
    key_of = {c: make_key(seed=c[0], pi=c[1], n=c[2]) for c in cells}
    models: dict[int, tuple[np.ndarray, float]] = {}
    refs: dict[tuple[int, float], dict] = {}
    for cell in run_.cells([key_of[c] for c in cells], desc=cfg["name"]):
        seed, pi, n = next(c for c in cells if key_of[c] == cell)
        set_global_seed(seed)
        if seed not in models:
            models[seed] = _fit_model(cfg, seed)
        coef, b = models[seed]
        if (seed, pi) not in refs:
            refs[(seed, pi)] = _reference(cfg, seed, pi, coef, b)
        run_.save(cell, _run_cell(cfg, seed, pi, n, coef, b, refs[(seed, pi)]))
    summarize(run_, cfg)
    run_.finish()
    return run_.out_dir


def main(argv: list[str] | None = None) -> int:
    return cli(
        run,
        description="Gaussian scaling experiment (PLAN.md Phase 2c)",
        default_config="configs/gaussian.yaml",
        argv=argv,
    )
