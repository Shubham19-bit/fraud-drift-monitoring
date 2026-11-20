"""Angle between FWDT's weights and the real score-bin shift (explains natural-drift blindness).

For each (variant, seed) the monitored LightGBM model, detector reference (month-5 half A) and
pools are built exactly as in ``baf_monitoring``. FWDT-static is fitted on the reference resampled
at each prevalence ``pi`` (same random stream as the monitoring harness), so its edges, ``p`` and
weights are the detector's own. For a scenario pool S and the null (calibration) pool C, the
expected shift of the window bin proportions at prevalence ``pi`` is

    delta = (1 - pi) (f0_S - f0_C) + pi (f1_S - f1_C),

where f0, f1 are the class-conditional bin proportions. ``fraudmon.angle.shift_efficiency`` turns
``delta`` into the alarm cosine, ``cos^2`` and a predicted n*. The mimicry scenario checks the
method (predicted n* against the observed one); ``null_halfA`` (reference half against the
calibration half, no drift) gives the sampling-noise floor of every quantity.

No labels or pools beyond months 0-5 and the test pool already used by the monitoring run are
touched; nothing here tunes anything on the test months. Notebook use::

    from fraudmon.experiments.baf_fwdt_angle import run
    out = run("configs/baf_fwdt_angle.yaml", smoke=True)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from fraudmon.angle import bin_proportions, shift_efficiency
from fraudmon.detectors.fwdt import FWDTStatic
from fraudmon.experiments.baf_monitoring import Context, build_context
from fraudmon.plotting import fig_fwdt_angle, save_figure
from fraudmon.runtime import Run, cli, load_config, make_key, repo_root, results_root
from fraudmon.seeding import set_global_seed
from fraudmon.streams import Pool, sample_window

NULL_SCENARIO = "null_halfA"


def _scenario_pools(ctx: Context, names: list[str]) -> dict[str, Pool]:
    pools = {NULL_SCENARIO: ctx.ref_pool, **ctx.scenario_pools}
    missing = [n for n in names if n not in pools]
    if missing:
        raise KeyError(f"scenarios not built: {missing}; available {sorted(pools)}")
    return {NULL_SCENARIO: pools[NULL_SCENARIO], **{n: pools[n] for n in names}}


def angle_rows(
    cfg: dict[str, Any], ctx: Context, variant: str, seed: int
) -> list[dict[str, Any]]:
    """One row per (scenario, pi) for a built context."""
    pools = _scenario_pools(ctx, list(cfg["angle_scenarios"]))
    rows: list[dict[str, Any]] = []
    for pi in cfg["prevalence"]:
        rng = np.random.default_rng([seed, 7, int(round(pi * 1e6))])  # as in _detector_specs
        X_ref, s_ref, y_ref = sample_window(ctx.ref_pool, int(cfg["reference_n"]), pi, rng)
        det = FWDTStatic(n_bins=int(cfg["fwdt_bins"]), pseudocount=float(cfg["pseudocount"]))
        det.fit(X_ref, s_ref, y_ref)
        f0c = bin_proportions(ctx.calib.s_legit, det.edges)
        f1c = bin_proportions(ctx.calib.s_fraud, det.edges)
        for name, pool in pools.items():
            d0 = bin_proportions(pool.s_legit, det.edges) - f0c
            d1 = bin_proportions(pool.s_fraud, det.edges) - f1c
            delta = (1.0 - pi) * d0 + pi * d1
            eff = shift_efficiency(det.w, det.p, delta, float(cfg["false_alarm"]),
                                   float(cfg["power_target"]))
            sigma = float(np.sqrt(det.var_unit))
            rows.append({
                "variant": variant, "seed": seed, "scenario": name, "pi": pi, **eff,
                # signal split: legitimate-row part and fraud-row part of -sum(w * delta) / sigma
                "snr_legit": float(-np.sum(det.w * (1.0 - pi) * d0) / sigma),
                "snr_fraud": float(-np.sum(det.w * pi * d1) / sigma),
            })
    return rows


def summarize(run_: Run, cfg: dict[str, Any]) -> None:
    """Write per-seed rows and a mean / SD summary over seeds."""
    rows = [r for rec in run_.values() for r in rec]
    df = pd.DataFrame(rows)
    # n* a two-sided FWDT would need (|z| test; derived from the SNR, not simulated)
    z2 = norm.ppf(1 - cfg["false_alarm"] / 2) + norm.ppf(cfg["power_target"])
    with np.errstate(divide="ignore"):
        df["n_pred_two_sided"] = (z2 / df["snr_unit"].abs()) ** 2
    df.to_csv(run_.path("fwdt_angle.csv"), index=False)
    value_cols = ["cos_alarm", "cos2", "snr_unit", "delta_norm", "snr_legit", "snr_fraud"]
    g = df.groupby(["variant", "scenario", "pi"])
    out = g[value_cols].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["n_pred_median"] = g["n_pred"].median()
    out["n_pred_two_sided_median"] = g["n_pred_two_sided"].median()
    out["n_seeds"] = g["seed"].nunique()
    out = out.reset_index()
    out.to_csv(run_.path("fwdt_angle_summary.csv"), index=False)
    default = run_.out_dir == results_root() / run_.name
    folder = None if default else run_.out_dir / "figures"
    save_figure(fig_fwdt_angle(out), "fig_fwdt_angle", folder)


def run(
    config_path: str | Path = "configs/baf_fwdt_angle.yaml",
    *,
    smoke: bool = False,
    seeds: list[int] | None = None,
    resume: bool = True,
    out_dir: str | Path | None = None,
) -> Path:
    """Run (or resume) the angle analysis; returns the output folder."""
    path = Path(config_path)
    if not path.exists():
        path = repo_root() / config_path
    cfg = load_config(path, smoke=smoke, seeds=seeds)
    run_ = Run(cfg["name"], cfg, out_dir=out_dir, resume=resume)
    keys = [make_key(variant=v, seed=s) for v in cfg["variants"] for s in cfg["seeds"]]
    for key in run_.cells(keys, desc=cfg["name"]):
        fields = dict(p.split("=", 1) for p in key.split("|"))
        variant, seed = fields["variant"], int(fields["seed"])
        set_global_seed(seed)
        ctx = build_context(cfg, variant, seed)
        run_.save(key, angle_rows(cfg, ctx, variant, seed))
    summarize(run_, cfg)
    run_.finish()
    return run_.out_dir


def main(argv: list[str] | None = None) -> int:
    return cli(
        run,
        description="Angle between FWDT weights and the real score-bin shift",
        default_config="configs/baf_fwdt_angle.yaml",
        argv=argv,
    )
