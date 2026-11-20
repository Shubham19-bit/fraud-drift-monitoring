"""Phase 5: detector power on BAF under natural drift, fraud mimicry and benign shift.

For each (variant, seed, pi, n) cell, null windows from the month-5 calibration pool set each
detector's threshold (false alarm 5%). ``natural`` windows come from the untouched test pool
(months 6-7), i.e. real temporal drift. ``mimicry_*`` windows transform fraud rows only and
``benign_*`` windows legitimate rows only. With ``scenario_source: calibration`` (default) they
are injected into the *same* month-5 windows as the null, so a scenario window differs from its
null window only by the injected change and natural drift cannot be mistaken for the attack;
``scenario_source: test`` injects into the test pool instead (natural drift is then included).
Power is the share of windows above the null threshold. Notebook use::

    from fraudmon.experiments.baf_monitoring import run
    out = run("configs/baf_monitoring.yaml", smoke=True)

Decisions that depart from or interpret PLAN.md are listed in results/OPEN_QUESTIONS.md.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraudmon.attacks import QuantileMimicry, top_features
from fraudmon.data import baf, ulb
from fraudmon.detectors import LabelAwareDetector, registry
from fraudmon.metrics import fpr_at_threshold, recall_at_threshold, threshold_at_fpr
from fraudmon.models import FittedModel, fit_lightgbm
from fraudmon.plotting import (
    fig_benign_false_alarm,
    fig_nstar_vs_prevalence,
    fig_power_vs_harm,
    fig_power_vs_window,
    save_figure,
)
from fraudmon.runtime import Run, cli, load_config, make_key, repo_root, results_root
from fraudmon.scaling import nstar_table, pooled_nstar_table, slope_table
from fraudmon.seeding import set_global_seed
from fraudmon.streams import Pool, assemble, assemble_scores, draw_window, sample_window


@dataclass
class Context:
    """Everything one (variant, seed) needs: model, reference, pools and attack harm."""

    model: FittedModel
    ref_pool: Pool  # month-5 half A: the detector reference, resampled at each cell's prevalence
    calib: Pool
    scenario_pools: dict[str, Pool]  # "natural" plus the injected scenarios
    harm: dict[str, dict[str, float]] = field(default_factory=dict)
    source: str = "calibration"  # where injected scenarios live: "calibration" or "test"
    # extras used by the adaptive-attacker experiment (additive; the monitoring run ignores them)
    pre: baf.BAFPreprocessor | None = None
    train: pd.DataFrame | None = None
    calib_df: pd.DataFrame | None = None
    thr5: float = float("nan")


def _pool_from(df: pd.DataFrame, pre: baf.BAFPreprocessor, model: FittedModel) -> Pool:
    X, _ = pre.monitoring_matrix(df)
    s = model.score(df)
    y = df[baf.TARGET].to_numpy()
    return Pool(X[y == 1], s[y == 1], X[y == 0], s[y == 0])


def _lightgbm_params(cfg: dict[str, Any], variant: str) -> dict[str, Any]:
    src = cfg["model"].get("params_from")
    if not src:
        return {}
    path = Path(src) if Path(src).is_absolute() else repo_root() / src
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get(variant, {}).get("best_params", {})


def build_context(cfg: dict[str, Any], variant: str, seed: int) -> Context:
    """Fit the monitored model and prepare reference, calibration and scenario pools."""
    if cfg.get("dataset", "baf") == "ulb":  # second dataset; same columns and splits as BAF
        df = ulb.load_ulb(raw_dir=cfg.get("raw_dir"))
    else:
        df = baf.load_baf(variant, raw_dir=cfg.get("raw_dir"), cache_dir=cfg.get("cache_dir"))
    train, val, test = baf.split_by_month(df)
    pre = baf.BAFPreprocessor().fit(train)
    model = fit_lightgbm(
        train, pre, seed, _lightgbm_params(cfg, variant), int(cfg["model"]["num_threads"])
    )

    rng = np.random.default_rng([seed, 11])
    in_ref = rng.random(len(val)) < cfg["calibration_split"]
    ref_df, calib_df = val[in_ref], val[~in_ref]
    ref_pool = _pool_from(ref_df, pre, model)
    calib = _pool_from(calib_df, pre, model)

    test_pool = _pool_from(test, pre, model)
    source = cfg.get("scenario_source", "calibration")
    if source not in ("calibration", "test"):
        raise ValueError("scenario_source must be 'calibration' or 'test'")
    inj_df, inj_pool = (calib_df, calib) if source == "calibration" else (test, test_pool)

    thr5 = threshold_at_fpr(val[baf.TARGET].to_numpy(), model.score(val), 0.05)

    def _recall(sc: np.ndarray) -> float:
        return recall_at_threshold(np.ones(len(sc)), sc, thr5)

    def _fpr(sc: np.ndarray) -> float:
        return fpr_at_threshold(np.zeros(len(sc)), sc, thr5)

    base = {"recall": _recall(inj_pool.s_fraud), "fpr": _fpr(inj_pool.s_legit)}
    scenario_pools = {"natural": test_pool}
    harm: dict[str, dict[str, float]] = {
        "base": base,  # untouched injection pool: the reference for every recall drop
        "natural": {"recall": _recall(test_pool.s_fraud), "fpr": _fpr(test_pool.s_legit)},
    }

    importance = model.feature_importance()
    inj_fraud = inj_df[inj_df[baf.TARGET] == 1]
    inj_legit = inj_df[inj_df[baf.TARGET] == 0]
    mcfg, bcfg = cfg["scenarios"]["mimicry"], cfg["scenarios"]["benign"]
    for k in mcfg["k"]:
        mimic = QuantileMimicry(top_features(importance, k), "to_legit").fit(train)
        for alpha in mcfg["alpha"]:
            name = f"mimicry_a{alpha}_k{k}"
            r = np.random.default_rng([seed, 12, k, int(alpha * 100)])
            moved = mimic.apply(inj_fraud, alpha, r)
            X, _ = pre.monitoring_matrix(moved)
            s = model.score(moved)
            scenario_pools[name] = inj_pool.replace(X_fraud=X, s_fraud=s)
            harm[name] = {"recall": _recall(s), "fpr": base["fpr"]}
    shift = QuantileMimicry(
        top_features(importance, bcfg["k"]), bcfg.get("direction", "to_fraud")
    ).fit(train)
    for delta in bcfg["delta"]:
        name = f"benign_d{delta}"
        r = np.random.default_rng([seed, 13, int(delta * 100)])
        moved = shift.apply(inj_legit, delta, r)
        X, _ = pre.monitoring_matrix(moved)
        s = model.score(moved)
        scenario_pools[name] = inj_pool.replace(X_legit=X, s_legit=s)
        harm[name] = {"recall": base["recall"], "fpr": _fpr(s)}
    return Context(
        model, ref_pool, calib, scenario_pools, harm, source,
        pre=pre, train=train, calib_df=calib_df, thr5=thr5,
    )


def _detector_specs(
    cfg: dict[str, Any], ctx: Context, pi: float | None = None, seed: int = 0
) -> list[tuple[str, Any, str, str | None]]:
    """Fit detectors on the reference; returns ``(name, detector, kind, label_source)``.

    With ``reference_at: window`` (default) the reference is month-5 half A resampled at the
    window prevalence ``pi``, so prevalence itself is not mistaken for drift (a two-sided
    statistic such as the alert-rate z would otherwise move *toward* the reference under an
    attack when ``pi`` exceeds the reference prevalence). ``reference_at: natural`` keeps half A
    at its own prevalence.
    """
    specs: list[tuple[str, Any, str, str | None]] = []
    for det in registry.build_detectors(cfg["detectors"], cfg):
        if getattr(det, "window_labels", False):
            specs.append((det.name, det, "window", None))
        elif isinstance(det, LabelAwareDetector):
            for src in cfg["label_sources"]:
                clone = copy.deepcopy(det)
                clone.name = f"{det.name}:{src}"
                specs.append((clone.name, clone, "delayed", src))
        else:
            specs.append((det.name, det, "plain", None))
    if cfg.get("reference_at", "window") == "window" and pi is not None:
        rng = np.random.default_rng([seed, 7, int(round(pi * 1e6))])
        X_ref, s_ref, y_ref = sample_window(ctx.ref_pool, int(cfg["reference_n"]), pi, rng)
    else:
        p = ctx.ref_pool
        X_ref = np.concatenate([p.X_fraud, p.X_legit])
        s_ref = np.concatenate([p.s_fraud, p.s_legit])
        y_ref = np.r_[np.ones(len(p.s_fraud)), np.zeros(len(p.s_legit))].astype(np.int8)
    for _, det, _, _ in specs:
        det.fit(X_ref, s_ref, y_ref)
        if hasattr(det, "n_ref_fraud"):  # resampled frauds are duplicates of half A's distinct ones
            det.n_ref_fraud = min(det.n_ref_fraud, len(ctx.ref_pool.s_fraud))
    return specs


def windows_for(n: int, cfg: dict[str, Any]) -> int:
    """Windows per scenario for window size ``n`` under the optional row budget."""
    count = int(cfg["windows_per_cell"])
    budget = cfg.get("row_budget_per_scenario")
    if budget:
        count = min(count, max(int(cfg.get("min_windows", 1)), int(budget) // n))
    return count


def _skip(cfg: dict[str, Any], base_name: str, scenario: str) -> bool:
    """Expensive detectors (those with a window cap) skip non-headline mimicry scenarios."""
    heavy = base_name in cfg.get("detector_max_windows", {})
    return (
        heavy
        and cfg.get("heavy_scope", "headline") == "headline"
        and scenario.startswith("mimicry")
        and scenario != cfg["headline_scenario"]
    )


def run_cell(
    cfg: dict[str, Any], ctx: Context, variant: str, seed: int, pi: float, n: int
) -> dict[str, Any]:
    """All scenarios and detectors for one (variant, seed, pi, n) cell."""
    specs = _detector_specs(cfg, ctx, pi, seed)
    W = windows_for(n, cfg)
    caps = cfg.get("detector_max_windows", {})
    scenarios = {"null": ctx.calib, **ctx.scenario_pools}
    test_pool = ctx.scenario_pools["natural"]
    stats = {s: {name: np.full(W, np.nan) for name, *_ in specs} for s in scenarios}
    pi_key = int(round(pi * 1e6))
    calib_sizes = (len(ctx.calib.s_fraud), len(ctx.calib.s_legit))
    test_sizes = (len(test_pool.s_fraud), len(test_pool.s_legit))
    for w in range(W):
        rng = np.random.default_rng([seed, 6, pi_key, n, w])
        d_null = draw_window(*calib_sizes, n, pi, rng)
        d_test = draw_window(*test_sizes, n, pi, rng)
        r_calib = draw_window(*calib_sizes, cfg["recent_n"], pi, rng)
        r_test = draw_window(*test_sizes, cfg["recent_n"], pi, rng)
        for scn, pool in scenarios.items():
            # rows come from the pool the scenario lives in; injected scenarios reuse the null
            # draw when they live in the calibration pool (paired with their null window)
            in_test = scn == "natural" or (scn != "null" and ctx.source == "test")
            draw, recent = (d_test, r_test) if in_test else (d_null, r_calib)
            X, s, y = assemble(pool, draw)
            for name, det, kind, src in specs:
                if w >= caps.get(name.split(":")[0], W) or _skip(cfg, name.split(":")[0], scn):
                    continue
                if kind == "window":
                    det.update_labels(s, y)
                elif kind == "delayed":
                    if src == "fresh" and scn != "null":
                        det.update_labels(*assemble_scores(pool, recent))
                    else:
                        det.update_labels(*assemble_scores(ctx.calib, r_calib))
                stats[scn][name][w] = det.statistic(X, s)

    out: dict[str, Any] = {}
    for name, *_ in specs:
        null = stats["null"][name]
        valid = null[~np.isnan(null)]
        n_thr = max(int(cfg["threshold_share"] * len(valid)), 1)
        thr = float(np.quantile(valid[:n_thr], 1.0 - cfg["false_alarm"]))
        held = valid[n_thr:]
        entry: dict[str, Any] = {
            "threshold": thr,
            "windows": int(len(valid)),
            "fa_holdout": float(np.mean(held > thr)) if len(held) else None,
            "null_mean": float(np.mean(valid)),
            "scenarios": {},
        }
        for scn in ctx.scenario_pools:
            v = stats[scn][name]
            v = v[~np.isnan(v)]
            if len(v) == 0:
                continue  # detector not evaluated on this scenario (see _skip)
            entry["scenarios"][scn] = {
                "power": float(np.mean(v > thr)), "mean": float(np.mean(v))
            }
        out[name] = entry
    return {"variant": variant, "seed": seed, "pi": pi, "n": n, "detectors": out}


def power_frame(run: Run) -> pd.DataFrame:
    rows = []
    for key, rec in run.items():
        if not key.startswith("cell|"):
            continue
        for det, d in rec["detectors"].items():
            for scn, vals in d["scenarios"].items():
                rows.append({
                    "variant": rec["variant"], "seed": rec["seed"], "scenario": scn,
                    "pi": rec["pi"], "n": rec["n"], "detector": det, "power": vals["power"],
                    "stat_mean": vals["mean"], "threshold": d["threshold"],
                    "windows": d["windows"], "fa_holdout": d["fa_holdout"],
                })
    return pd.DataFrame(rows)


def harm_frame(run: Run) -> pd.DataFrame:
    rows = []
    for key, harm in run.items():
        if not key.startswith("harm|"):
            continue
        fields = dict(p.split("=", 1) for p in key.removeprefix("harm|").split("|"))
        base = harm["base"]
        for scn, h in harm.items():
            rows.append({
                "variant": fields["variant"], "seed": int(fields["seed"]), "scenario": scn,
                "recall": h["recall"], "fpr": h["fpr"],
                "recall_drop": base["recall"] - h["recall"], "fpr_rise": h["fpr"] - base["fpr"],
            })
    return pd.DataFrame(rows)


def summarize(run: Run, cfg: dict[str, Any]) -> dict[str, Path]:
    """Write power, n*, slope and harm tables plus the four headline figures."""
    power = power_frame(run)
    harm = harm_frame(run)
    by = ("variant", "scenario")
    target = cfg["power_target"]
    nstar_seed = nstar_table(power, target, by)
    nstar_pooled = pooled_nstar_table(power, target, by)
    slopes = slope_table(nstar_seed, nstar_pooled, by)
    paths = {
        "power": run.path("baf_monitoring_power.csv"),
        "nstar": run.path("baf_nstar.csv"),
        "nstar_seed": run.path("baf_nstar_by_seed.csv"),
        "slopes": run.path("baf_nstar_slopes.csv"),
        "harm": run.path("baf_monitoring_harm.csv"),
    }
    power.to_csv(paths["power"], index=False)
    nstar_pooled.to_csv(paths["nstar"], index=False)
    nstar_seed.to_csv(paths["nstar_seed"], index=False)
    slopes.to_csv(paths["slopes"], index=False)
    harm.to_csv(paths["harm"], index=False)

    # Only the BAF run writes to results/figures; other datasets keep theirs in their own folder
    # so the paper's BAF figures are never overwritten.
    default = run.out_dir == results_root() / run.name and cfg.get("dataset", "baf") == "baf"
    fig_dir = None if default else run.out_dir / "figures"
    head = cfg["headline_scenario"]
    n_max = float(max(cfg["window_sizes"]))
    figs = {
        "fig_nstar_vs_prevalence_baf": fig_nstar_vs_prevalence(nstar_pooled, head, n_max),
        "fig_power_vs_window": fig_power_vs_window(power, head, _closest(cfg["prevalence"], 0.01)),
        "fig_benign_false_alarm": fig_benign_false_alarm(power),
        "fig_power_vs_harm": fig_power_vs_harm(
            power, harm, _closest(cfg["prevalence"], 0.01), _closest(cfg["window_sizes"], 20000)
        ),
    }
    for name, fig in figs.items():
        save_figure(fig, name, fig_dir)
    return paths


def _closest(values: list[float], target: float) -> float:
    return min(values, key=lambda v: abs(np.log(v) - np.log(target)))


def run(
    config_path: str | Path = "configs/baf_monitoring.yaml",
    *,
    smoke: bool = False,
    seeds: list[int] | None = None,
    resume: bool = True,
    out_dir: str | Path | None = None,
) -> Path:
    """Run (or resume) the BAF monitoring experiment; returns the output folder."""
    path = Path(config_path)
    if not path.exists():
        path = repo_root() / config_path
    cfg = load_config(path, smoke=smoke, seeds=seeds)
    run_ = Run(cfg["name"], cfg, out_dir=out_dir, resume=resume)

    for variant in cfg["variants"]:
        for seed in cfg["seeds"]:
            keys = [
                "cell|" + make_key(variant=variant, seed=seed, pi=pi, n=n)
                for pi in cfg["prevalence"]
                for n in cfg["window_sizes"]
            ]
            harm_key = "harm|" + make_key(variant=variant, seed=seed)
            if all(run_.is_done(k) for k in keys) and run_.is_done(harm_key):
                continue
            set_global_seed(seed)
            ctx = build_context(cfg, variant, seed)
            if not run_.is_done(harm_key):
                run_.save(harm_key, ctx.harm)
            for key in run_.cells(keys, desc=f"{cfg['name']}:{variant}:seed{seed}"):
                fields = dict(p.split("=", 1) for p in key.removeprefix("cell|").split("|"))
                pi, n = float(fields["pi"]), int(fields["n"])
                run_.save(key, run_cell(cfg, ctx, variant, seed, pi, n))
    summarize(run_, cfg)
    run_.finish()
    return run_.out_dir


def main(argv: list[str] | None = None) -> int:
    return cli(
        run,
        description="BAF monitoring experiment (PLAN.md Phase 5)",
        default_config="configs/baf_monitoring.yaml",
        argv=argv,
    )
