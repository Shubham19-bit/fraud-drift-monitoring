"""Phase 6: do detectors catch attackers that know the monitors and the model?

Attackers (PLAN.md Phase 6), all injected into the month-5 calibration pool and compared with the
plain mimicry attacker of the same feature budget ``k``:

* ``mimicry_a1.0_k*``  naive: top-k features by importance moved fully toward legitimate values;
* ``adaptA_cov*_k*``   monitor-aware: knows the monitored set and keeps each monitored feature's
  PSI under the alarm threshold (see :mod:`fraudmon.adaptive`);
* ``adaptB_k*``        model-aware: greedy per-row substitutions that lower the LightGBM score.

For each attacker the run records the recall drop and the evasion rate (share of frauds that were
caught at the 5%-FPR threshold and are now missed), and every detector's power at pi = 0.01,
n in {5k, 20k}. The expected story is a hypothesis to *test*: input monitors may be evaded
while score-based monitors cannot be evaded without also giving up the recall the attacker
wants. Notebook use::

    from fraudmon.experiments.baf_adaptive import run
    out = run("configs/baf_adaptive.yaml", smoke=True)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraudmon.adaptive import apply_monitor_aware, choose_monitored, fit_bands
from fraudmon.attacks import GreedyModelAttack, top_features
from fraudmon.data import baf
from fraudmon.experiments.baf_monitoring import Context, build_context, power_frame, run_cell
from fraudmon.metrics import recall_at_threshold
from fraudmon.plotting import fig_adaptive_detection, save_figure
from fraudmon.runtime import Run, cli, load_config, make_key, repo_root, results_root
from fraudmon.seeding import set_global_seed


def attacker_label(scenario: str) -> str:
    """Human-readable attacker name from a scenario name."""
    if scenario.startswith("mimicry"):
        return "naive mimicry"
    if scenario.startswith("adaptA"):
        cov = re.search(r"cov([0-9.]+)", scenario)
        if cov is None:
            return "monitor-aware"
        return f"monitor-aware ({float(cov.group(1)) * 100:.0f}% monitored)"
    if scenario.startswith("adaptB"):
        return "model-aware"
    return scenario


def build_attacks(cfg: dict[str, Any], ctx: Context, seed: int) -> dict[str, dict[str, Any]]:
    """Add adaptive scenario pools to ``ctx`` and return per-scenario harm records.

    Each record has ``recall``, ``recall_drop``, ``evasion`` (share of originally caught frauds
    now below the 5%-FPR threshold), the attacked ``features`` and, for attacker A, ``alphas``.
    """
    if ctx.source != "calibration" or ctx.pre is None or ctx.train is None or ctx.calib_df is None:
        raise ValueError("adaptive experiment needs scenario_source: calibration")
    acfg = cfg["attack"]
    model, pre, train, calib_df, thr5 = ctx.model, ctx.pre, ctx.train, ctx.calib_df, ctx.thr5
    fraud_df = calib_df[calib_df[baf.TARGET] == 1].reset_index(drop=True)
    s0 = ctx.calib.s_fraud  # scores of the same fraud rows, same order
    caught = s0 >= thr5
    base_recall = recall_at_threshold(np.ones(len(s0)), s0, thr5)
    importance = model.feature_importance()
    order = top_features(importance, 10_000)  # every base column, by importance
    ks = list(acfg["k"])
    records: dict[str, dict[str, Any]] = {}

    def register(name: str, attacked: pd.DataFrame, features: list[str], extra: dict | None = None):
        X, _ = pre.monitoring_matrix(attacked)
        s = model.score(attacked)
        ctx.scenario_pools[name] = ctx.calib.replace(X_fraud=X, s_fraud=s)
        recall = recall_at_threshold(np.ones(len(s)), s, thr5)
        records[name] = {
            "recall": recall,
            "recall_drop": base_recall - recall,
            "evasion": float(np.mean(s[caught] < thr5)) if caught.any() else float("nan"),
            "features": features,
            **(extra or {}),
        }

    design = acfg["band_design"]
    search = acfg["band_search"]
    for cov in acfg["coverage"]:
        rng = np.random.default_rng([seed, 21, int(round(cov * 100))])
        monitored = choose_monitored(order, cov, rng)
        bands = fit_bands(
            pre=pre, train=train, calib_df=calib_df, ref_pool=ctx.ref_pool, calib_pool=ctx.calib,
            order=order, monitored=monitored, max_k=max(ks), pi=design["pi"], n=design["n"],
            rng=rng, safety=acfg["safety"], ref_n=search["ref_n"],
            null_windows=search["null_windows"], probe_windows=search["probe_windows"],
            bisection_steps=search["bisection_steps"],
        )
        for k in ks:
            r = np.random.default_rng([seed, 22, int(round(cov * 100)), k])
            attacked, chosen = apply_monitor_aware(fraud_df, train, bands, k, r)
            register(
                f"adaptA_cov{cov}_k{k}", attacked, list(chosen),
                {"alphas": chosen, "psi_threshold": bands.threshold,
                 "n_monitored": len(monitored)},
            )

    candidates = order[: int(acfg["candidate_features"])]
    for k in ks:
        attack = GreedyModelAttack(model.score, candidates, k, int(acfg["n_quantiles"])).fit(train)
        attacked = attack.apply(fraud_df)
        changed = [c for c in candidates if not attacked[c].astype(object).equals(
            fraud_df[c].astype(object))]
        register(f"adaptB_k{k}", attacked, changed)
    return records


def harm_frame(run: Run) -> pd.DataFrame:
    """One row per (variant, seed, scenario): recall drop, evasion rate, attacked features.

    ``n_features_changed`` counts distinct features changed in any row; the per-row budget is
    ``k``.
    """
    rows = []
    for key, rec in run.items():
        if not key.startswith("attack|"):
            continue
        fields = dict(p.split("=", 1) for p in key.removeprefix("attack|").split("|"))
        for scn, r in rec.items():
            rows.append({
                "variant": fields["variant"], "seed": int(fields["seed"]), "scenario": scn,
                "attacker": attacker_label(scn),
                "k": int(re.search(r"_k(\d+)$", scn).group(1)),
                "recall": r["recall"], "recall_drop": r["recall_drop"], "evasion": r["evasion"],
                "n_features_changed": len(r["features"]), "features": ";".join(r["features"]),
            })
    return pd.DataFrame(rows)


def summarize(run: Run, cfg: dict[str, Any]) -> dict[str, Path]:
    """Write harm, power and summary tables and the detection figure."""
    power = power_frame(run)
    harm = harm_frame(run)
    power = power[~power["scenario"].eq("natural")].copy()
    power["attacker"] = power["scenario"].map(attacker_label)
    power["k"] = power["scenario"].str.extract(r"_k(\d+)$", expand=False).astype(int)

    summary = (
        power.groupby(["variant", "attacker", "k", "n", "detector"])["power"]
        .agg(power_mean="mean", power_sd=lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
        .reset_index()
        .merge(
            harm.groupby(["variant", "attacker", "k"])[["recall_drop", "evasion"]]
            .mean().reset_index().rename(
                columns={"recall_drop": "recall_drop_mean", "evasion": "evasion_mean"}),
            on=["variant", "attacker", "k"], how="left",
        )
    )
    paths = {
        "power": run.path("baf_adaptive_power.csv"),
        "harm": run.path("baf_adaptive_harm.csv"),
        "summary": run.path("baf_adaptive_summary.csv"),
    }
    power.to_csv(paths["power"], index=False)
    harm.to_csv(paths["harm"], index=False)
    summary.to_csv(paths["summary"], index=False)

    default = run.out_dir == results_root() / run.name
    k_head = int(re.search(r"_k(\d+)$", cfg["headline_scenario"]).group(1))
    n_head = max(cfg["window_sizes"])
    fig = fig_adaptive_detection(summary, k_head, n_head)
    save_figure(fig, "fig_adaptive_detection", None if default else run.out_dir / "figures")
    return paths


def run(
    config_path: str | Path = "configs/baf_adaptive.yaml",
    *,
    smoke: bool = False,
    seeds: list[int] | None = None,
    resume: bool = True,
    out_dir: str | Path | None = None,
) -> Path:
    """Run (or resume) the adaptive-attacker experiment; returns the output folder."""
    path = Path(config_path)
    if not path.exists():
        path = repo_root() / config_path
    cfg = load_config(path, smoke=smoke, seeds=seeds)
    if sorted(cfg["attack"]["k"]) != sorted(cfg["scenarios"]["mimicry"]["k"]):
        raise ValueError("attack.k must equal scenarios.mimicry.k (naive comparison attacker)")
    run_ = Run(cfg["name"], cfg, out_dir=out_dir, resume=resume)

    for variant in cfg["variants"]:
        for seed in cfg["seeds"]:
            keys = [
                "cell|" + make_key(variant=variant, seed=seed, pi=pi, n=n)
                for pi in cfg["prevalence"]
                for n in cfg["window_sizes"]
            ]
            attack_key = "attack|" + make_key(variant=variant, seed=seed)
            if all(run_.is_done(k) for k in keys) and run_.is_done(attack_key):
                continue
            set_global_seed(seed)
            ctx = build_context(cfg, variant, seed)
            records = build_attacks(cfg, ctx, seed)
            if not run_.is_done(attack_key):
                naive = {k: v for k, v in ctx.harm.items() if k.startswith("mimicry")}
                s0 = ctx.calib.s_fraud
                caught = s0 >= ctx.thr5
                for name, h in naive.items():
                    pool = ctx.scenario_pools[name]
                    records[name] = {
                        "recall": h["recall"],
                        "recall_drop": ctx.harm["base"]["recall"] - h["recall"],
                        "evasion": float(np.mean(pool.s_fraud[caught] < ctx.thr5)),
                        "features": top_features(
                            ctx.model.feature_importance(), int(name.rsplit("_k", 1)[1])
                        ),
                    }
                run_.save(attack_key, records)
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
        description="Adaptive attacker experiment (PLAN.md Phase 6)",
        default_config="configs/baf_adaptive.yaml",
        argv=argv,
    )
