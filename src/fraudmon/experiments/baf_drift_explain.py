"""Which features move between the reference month and the test months, and for whom?

For each (variant, seed): per-feature PSI of the test months (6-7) against the reference month (5),
the same PSI split into legitimate-only and fraud-only rows, the typical month-to-month PSI over
months 0-5 as a yardstick, and the model's recall, false-positive rate and mean score by month at
the validation-month 5% FPR threshold. This describes *what* moved; it does not establish a cause.
Notebook use::

    from fraudmon.experiments.baf_drift_explain import run
    out = run("configs/baf_drift_explain.yaml", smoke=True)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from fraudmon.data import baf
from fraudmon.detectors.psi import bin_counts, psi, quantile_edges, smoothed_proportions
from fraudmon.metrics import fpr_at_threshold, mean_sd, recall_at_threshold, threshold_at_fpr
from fraudmon.models import fit_lightgbm
from fraudmon.plotting import PALETTE, save_figure
from fraudmon.runtime import Run, cli, load_config, make_key, repo_root
from fraudmon.seeding import set_global_seed


def feature_shift(
    ref: np.ndarray, new: np.ndarray, n_bins: int = 10, pseudocount: float = 0.5
) -> dict[str, Any]:
    """PSI of ``new`` against ``ref`` on the reference's quantile bins, plus its noise floor.

    ``noise_floor`` is the expected PSI when nothing changed, ``(bins - 1)(1/n_new + 1/n_ref)``
    (docs/theory.md section 4), so a PSI far above it is a real shift and not sampling noise.
    """
    if len(ref) == 0 or len(new) == 0:
        return {"psi": float("nan"), "ref_prop": [], "new_prop": [], "noise_floor": float("nan")}
    edges = quantile_edges(ref, n_bins)
    p = smoothed_proportions(bin_counts(ref, edges), pseudocount)
    q = smoothed_proportions(bin_counts(new, edges), pseudocount)
    floor = (len(p) - 1) * (1.0 / len(new) + 1.0 / len(ref))
    return {
        "psi": psi(p, q),
        "ref_prop": p.tolist(),
        "new_prop": q.tolist(),
        "noise_floor": float(floor),
    }


def _params(cfg: dict[str, Any], variant: str) -> dict[str, Any]:
    src = cfg["model"].get("params_from")
    path = (Path(src) if Path(src).is_absolute() else repo_root() / src) if src else None
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get(variant, {}).get("best_params", {})


def explain_for(df: pd.DataFrame, cfg: dict[str, Any], variant: str, seed: int) -> dict[str, Any]:
    """Feature shifts and per-month model behaviour for one variant and seed."""
    train, _, _ = baf.split_by_month(df)
    pre = baf.BAFPreprocessor().fit(train)
    X, names = pre.monitoring_matrix(df)
    month = df[baf.MONTH].to_numpy()
    y = df[baf.TARGET].to_numpy()
    ref_month = int(cfg["reference_month"])
    test_months = [int(m) for m in cfg["test_months"]]
    n_bins, pc = int(cfg["n_bins"]), float(cfg["pseudocount"])
    ref = month == ref_month
    test = np.isin(month, test_months)

    shifts = []
    for j, name in enumerate(names):
        x = X[:, j]
        main = feature_shift(x[ref], x[test], n_bins, pc)
        typical = [
            feature_shift(x[month == m - 1], x[month == m], n_bins, pc)["psi"]
            for m in range(1, ref_month + 1)
        ]
        legit = feature_shift(x[ref & (y == 0)], x[test & (y == 0)], n_bins, pc)
        fraud = feature_shift(x[ref & (y == 1)], x[test & (y == 1)], n_bins, pc)
        shifts.append(
            {
                "feature": name,
                "psi_test": main["psi"],
                "noise_floor": main["noise_floor"],
                "psi_typical_mean": float(np.mean(typical)),
                "psi_typical_max": float(np.max(typical)),
                "psi_legit": legit["psi"],
                "psi_fraud": fraud["psi"],
                "noise_floor_fraud": fraud["noise_floor"],
                "ref_prop": main["ref_prop"],
                "new_prop": main["new_prop"],
                "ref_prop_fraud": fraud["ref_prop"],
                "new_prop_fraud": fraud["new_prop"],
            }
        )

    frac = cfg.get("train_subsample")
    fit_df = train.sample(frac=frac, random_state=0).reset_index(drop=True) if frac else train
    model = fit_lightgbm(
        fit_df, pre, seed, _params(cfg, variant), int(cfg["model"]["num_threads"])
    )
    top_gain = [str(f) for f in model.feature_importance().index[: int(cfg["top_gain_k"])]]

    def rows_of(m: int) -> pd.DataFrame:
        return df[month == m]

    ref_rows = rows_of(ref_month)
    thr = threshold_at_fpr(ref_rows[baf.TARGET].to_numpy(), model.score(ref_rows), 0.05)
    monthly = {}
    for m in [ref_month, *test_months]:
        rows = rows_of(m)
        yy, ss = rows[baf.TARGET].to_numpy(), model.score(rows)
        monthly[str(m)] = {
            "fraud_rate": float(yy.mean()),
            "age_ge50_share": float(baf.age_group(rows).mean()),
            "recall": recall_at_threshold(yy, ss, thr),
            "fpr": fpr_at_threshold(yy, ss, thr),
            "mean_score_legit": float(ss[yy == 0].mean()),
            "mean_score_fraud": float(ss[yy == 1].mean()),
        }
    return {"shifts": shifts, "monthly": monthly, "top_gain": top_gain}


def _fig_top_features(feat: pd.DataFrame, gain: dict[str, set[str]], k: int) -> Figure:
    variants = list(feat["variant"].unique())
    fig = Figure(figsize=(4.6 * len(variants), 3.8), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, len(variants)))
    for ax, variant in zip(axes, variants, strict=True):
        top = feat[feat["variant"] == variant].nlargest(k, "psi_test").iloc[::-1]
        colors = [PALETTE[1] if f in gain[variant] else PALETTE[0] for f in top["feature"]]
        ax.barh(top["feature"], top["psi_test"], color=colors)
        ax.plot(top["psi_typical_mean"], top["feature"], "|", color="black", ms=14, mew=2)
        ax.set_xlabel("PSI against month 5 (unitless)")
        ax.tick_params(axis="y", labelsize=8)
    handles = [
        Patch(color=PALETTE[0], label="months 6\u20137 vs month 5"),
        Patch(color=PALETTE[1], label="same, and a top-5 model feature"),
        Line2D([], [], marker="|", ls="", color="black", ms=12, mew=2,
               label="typical month-to-month PSI (months 0\u20135)"),
    ]
    axes[-1].legend(handles=handles, frameon=False, fontsize=7, loc="lower right")
    return fig


def _bars(ax: Any, ref: list[float], new: list[float], xlabel: str, legend: bool) -> None:
    x = np.arange(1, len(ref) + 1)
    ax.bar(x - 0.2, ref, 0.4, color=PALETTE[5], label="month 5 (reference)")
    ax.bar(x + 0.2, new, 0.4, color=PALETTE[1], label="months 6\u20137")
    ax.set_xticks(x)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel("Share of rows (fraction)")
    if legend:
        ax.legend(frameon=False, fontsize=7)


def _fig_example(feat: pd.DataFrame, hidden_psi_max: float) -> Figure:
    """Three panels: a population-wide shift, a feature that looks stable overall, and the
    same feature among fraud rows only (the one with the largest fraud-only PSI whose
    all-rows PSI is below ``hidden_psi_max``; variant V when it is present)."""
    base = feat[feat["variant"] == feat["variant"].iloc[0]].nlargest(1, "psi_test").iloc[0]
    hidden_pool = feat[feat["variant"] == ("V" if "V" in set(feat["variant"]) else
                                           feat["variant"].iloc[-1])]
    hidden = hidden_pool[hidden_pool["psi_test"] < hidden_psi_max].nlargest(1, "psi_fraud").iloc[0]
    fig = Figure(figsize=(13, 3.6), layout="constrained")
    ax1, ax2, ax3 = fig.subplots(1, 3)
    _bars(ax1, base["ref_prop"], base["new_prop"],
          f"{base['feature']}, all rows (value band; 1 = lowest)", True)
    _bars(ax2, hidden["ref_prop"], hidden["new_prop"],
          f"{hidden['feature']}, all rows (value band; 1 = lowest)", False)
    _bars(ax3, hidden["ref_prop_fraud"], hidden["new_prop_fraud"],
          f"{hidden['feature']}, fraud rows only (value band; 1 = lowest)", False)
    return fig


def summarize(run: Run, cfg: dict[str, Any]) -> dict[str, Path]:
    feat_rows, month_rows, gain_rows = [], [], []
    for key, rec in run.items():
        fields = dict(p.split("=", 1) for p in key.split("|"))
        variant, seed = fields["variant"], int(fields["seed"])
        for s in rec["shifts"]:
            feat_rows.append({"variant": variant, "seed": seed, **s})
        for m, vals in rec["monthly"].items():
            month_rows.append({"variant": variant, "seed": seed, "month": int(m), **vals})
        for rank, f in enumerate(rec["top_gain"], 1):
            gain_rows.append({"variant": variant, "seed": seed, "rank": rank, "feature": f})
    feat = pd.DataFrame(feat_rows)
    skip = ("variant", "seed", "feature", "ref_prop", "new_prop",
            "ref_prop_fraud", "new_prop_fraud")
    num = [c for c in feat.columns if c not in skip]
    # PSI does not depend on the model seed, so the seed mean is the single data-only value.
    feat_mean = feat.groupby(["variant", "feature"], sort=False)[num].mean().reset_index()
    props = feat.drop_duplicates(["variant", "feature"])[
        ["variant", "feature", "ref_prop", "new_prop", "ref_prop_fraud", "new_prop_fraud"]
    ]
    feat_mean = feat_mean.merge(props, on=["variant", "feature"])
    months = pd.DataFrame(month_rows)
    month_summary = []
    for (variant, m), grp in months.groupby(["variant", "month"], sort=False):
        row: dict[str, Any] = {"variant": variant, "month": m, "n_seeds": len(grp)}
        for c in ("fraud_rate", "age_ge50_share", "recall", "fpr",
                  "mean_score_legit", "mean_score_fraud"):
            row[f"{c}_mean"], row[f"{c}_sd"] = mean_sd(grp[c].to_numpy())
        month_summary.append(row)
    gain = pd.DataFrame(gain_rows)
    n_seeds = gain["seed"].nunique()
    gain_sets = {
        v: set(g.groupby("feature").size().loc[lambda s: s * 2 >= n_seeds].index)
        for v, g in gain.groupby("variant")
    }
    paths = {
        "features": run.path("baf_drift_features.csv"),
        "months": run.path("baf_drift_months.csv"),
        "top_gain": run.path("baf_drift_top_gain.csv"),
    }
    feat_mean.drop(
        columns=["ref_prop", "new_prop", "ref_prop_fraud", "new_prop_fraud"]
    ).sort_values(
        ["variant", "psi_test"], ascending=[True, False]
    ).to_csv(paths["features"], index=False)
    pd.DataFrame(month_summary).to_csv(paths["months"], index=False)
    gain.to_csv(paths["top_gain"], index=False)
    if not run.smoke:
        save_figure(_fig_top_features(feat_mean, gain_sets, int(cfg["top_features_plot"])),
                    "fig_drift_top_features")
        save_figure(_fig_example(feat_mean, float(cfg["hidden_psi_max"])),
                    "fig_drift_example")
    return paths


def run(
    config_path: str | Path = "configs/baf_drift_explain.yaml",
    *,
    smoke: bool = False,
    seeds: list[int] | None = None,
    resume: bool = True,
    out_dir: str | Path | None = None,
) -> Path:
    """Run (or resume) the drift-explanation analysis; returns the output folder."""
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
        df = baf.load_baf(variant, raw_dir=cfg.get("raw_dir"), cache_dir=cfg.get("cache_dir"))
        run_.save(key, explain_for(df, cfg, variant, seed))
    summarize(run_, cfg)
    run_.finish()
    return run_.out_dir


def main(argv: list[str] | None = None) -> int:
    return cli(
        run,
        description="Which features drift between month 5 and months 6-7 (explanatory)",
        default_config="configs/baf_drift_explain.yaml",
        argv=argv,
    )
