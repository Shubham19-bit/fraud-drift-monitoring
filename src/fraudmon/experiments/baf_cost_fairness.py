"""Phase 7a/7b: expected cost and age-group fairness of drift-triggered retraining policies.

Simulates ``fixed``, ``cost_opt``, ``retrain_always`` and ``retrain_on_alarm:<detector>`` policies
month by month with delayed labels (see :mod:`fraudmon.policies`) and records, for every cost
setting, the window cost and the FPR/recall of both age groups. Notebook use::

    from fraudmon.experiments.baf_cost_fairness import run
    out = run("configs/baf_cost_fairness.yaml", smoke=True)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraudmon.data import baf
from fraudmon.metrics import mean_sd
from fraudmon.plotting import fig_cost_by_policy, fig_cost_sensitivity, save_figure
from fraudmon.policies import simulate
from fraudmon.runtime import Run, cli, load_config, make_key, repo_root, results_root
from fraudmon.seeding import set_global_seed

SETTING = ["loss", "cf", "K"]


def _model_params(cfg: dict[str, Any], variant: str) -> dict[str, Any]:
    src = cfg["model"].get("params_from")
    if not src:
        return {}
    path = Path(src) if Path(src).is_absolute() else repo_root() / src
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get(variant, {}).get("best_params", {})


def records_frame(run: Run) -> pd.DataFrame:
    rows = []
    for key, recs in run.items():
        if not key.startswith("sim|"):
            continue
        fields = dict(p.split("=", 1) for p in key.removeprefix("sim|").split("|"))
        for r in recs:
            rows.append({"variant": fields["variant"], "seed": int(fields["seed"]), **r})
    return pd.DataFrame(rows)


def cost_summary(records: pd.DataFrame) -> pd.DataFrame:
    """Total cost over the evaluation months per (variant, policy, setting), mean/SD over seeds.

    ``rel_cost`` divides each seed's total by the ``fixed`` policy's total for the same
    variant, seed and setting (paired), so ``rel_cost < 1`` means cheaper than never retraining.
    """
    per_seed = (
        records.groupby(["variant", "seed", "policy", *SETTING])[
            ["total", "fn_loss", "fp_cost", "backlog_cost", "n_alerts"]
        ]
        .sum()
        .reset_index()
    )
    fixed = per_seed[per_seed["policy"] == "fixed"].rename(columns={"total": "fixed_total"})
    per_seed = per_seed.merge(
        fixed[["variant", "seed", *SETTING, "fixed_total"]],
        on=["variant", "seed", *SETTING], how="left",
    )
    per_seed["rel_cost"] = per_seed["total"] / per_seed["fixed_total"]
    out = []
    for keys, grp in per_seed.groupby(["variant", "policy", *SETTING]):
        total_m, total_sd = mean_sd(grp["total"].to_numpy())
        rel_m, rel_sd = mean_sd(grp["rel_cost"].to_numpy())
        out.append({
            "variant": keys[0], "policy": keys[1], "loss": keys[2], "cf": keys[3], "K": keys[4],
            "n_seeds": len(grp), "total_mean": total_m, "total_sd": total_sd,
            "rel_cost_mean": rel_m, "rel_cost_sd": rel_sd,
            "fn_loss_mean": grp["fn_loss"].mean(), "fp_cost_mean": grp["fp_cost"].mean(),
            "backlog_cost_mean": grp["backlog_cost"].mean(),
        })
    return pd.DataFrame(out)


def fairness_delta(records: pd.DataFrame, headline: dict[str, Any]) -> pd.DataFrame:
    """Paired fairness change of each policy against ``fixed``, by month, at the headline setting.

    Compares the same variant/seed/month, so the difference isolates what retraining (or a
    different threshold) does to the age-group gap. ``fpr_gap`` is FPR(>=50) - FPR(<50).
    """
    sel = records[
        (records["loss"] == headline["loss"]) & np.isclose(records["cf"], headline["cf"])
        & np.isclose(records["K"], headline["K"])
    ]
    cols = ["fpr_ratio", "fpr_gap", "recall_gap", "fpr_g0", "fpr_g1", "recall_g0", "recall_g1"]
    base = sel[sel["policy"] == "fixed"].set_index(["variant", "seed", "month"])[cols]
    rows = []
    for _, r in sel[sel["policy"] != "fixed"].iterrows():
        ref = base.loc[(r["variant"], r["seed"], r["month"])]
        rows.append({
            "variant": r["variant"], "seed": r["seed"], "month": r["month"],
            "policy": r["policy"], "deployed_from": r["deployed_from"],
            **{f"{c}_policy": r[c] for c in cols},
            **{f"{c}_fixed": ref[c] for c in cols},
            **{f"{c}_diff": r[c] - ref[c] for c in cols},
            "abs_fpr_gap_diff": abs(r["fpr_gap"]) - abs(ref["fpr_gap"]),
        })
    return pd.DataFrame(rows)


def summarize(run: Run, cfg: dict[str, Any]) -> dict[str, Path]:
    records = records_frame(run)
    report = cfg["protocol"].get("report_months")
    if report:  # simulate all eval months, report only the main protocol's test months
        records = records[records["month"].isin(report)]
    summary = cost_summary(records)
    delta = fairness_delta(records, cfg["headline_cost"])
    decisions = (
        records[records["retrain_after"].notna()]
        .drop_duplicates(["variant", "seed", "policy", "month"])[
            ["variant", "seed", "policy", "month", "model", "deployed_from", "alarm",
             "retrain_after"]
        ]
    )
    paths = {
        "records": run.path("baf_cost_fairness_records.csv"),
        "summary": run.path("baf_cost_summary.csv"),
        "fairness": run.path("baf_fairness_delta.csv"),
        "decisions": run.path("baf_retrain_decisions.csv"),
    }
    records.to_csv(paths["records"], index=False)
    summary.to_csv(paths["summary"], index=False)
    delta.to_csv(paths["fairness"], index=False)
    decisions.to_csv(paths["decisions"], index=False)

    default = run.out_dir == results_root() / run.name
    fig_dir = None if default else run.out_dir / "figures"
    save_figure(fig_cost_by_policy(summary, cfg["headline_cost"]), "fig_cost_by_policy", fig_dir)
    save_figure(fig_cost_sensitivity(summary), "fig_cost_sensitivity", fig_dir)
    return paths


def run(
    config_path: str | Path = "configs/baf_cost_fairness.yaml",
    *,
    smoke: bool = False,
    seeds: list[int] | None = None,
    resume: bool = True,
    out_dir: str | Path | None = None,
) -> Path:
    """Run (or resume) the cost and fairness simulation; returns the output folder."""
    path = Path(config_path)
    if not path.exists():
        path = repo_root() / config_path
    cfg = load_config(path, smoke=smoke, seeds=seeds)
    run_ = Run(cfg["name"], cfg, out_dir=out_dir, resume=resume)

    keys = [
        "sim|" + make_key(variant=v, seed=s) for v in cfg["variants"] for s in cfg["seeds"]
    ]
    for key in run_.cells(keys, desc=cfg["name"]):
        fields = dict(p.split("=", 1) for p in key.removeprefix("sim|").split("|"))
        variant, seed = fields["variant"], int(fields["seed"])
        set_global_seed(seed)
        df = baf.load_baf(variant, raw_dir=cfg.get("raw_dir"), cache_dir=cfg.get("cache_dir"))
        sim_cfg = {**cfg, "model_params": _model_params(cfg, variant)}
        run_.save(key, simulate(df, sim_cfg, seed))
    summarize(run_, cfg)
    run_.finish()
    return run_.out_dir


def main(argv: list[str] | None = None) -> int:
    return cli(
        run,
        description="BAF cost and fairness policies (PLAN.md Phase 7a/7b)",
        default_config="configs/baf_cost_fairness.yaml",
        argv=argv,
    )
