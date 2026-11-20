"""Phase 7d: does a cheap gate in front of LightGBM save time, and at what recall cost?

Per (variant, seed): train the full model and a logistic gate on months 0-4, set the gate and
alert thresholds on month 5, then on the test months record end-to-end recall at a 5% cascade FPR,
the share of rows that reach stage 2, and the wall-clock time per 100,000 rows of the full model
alone vs the cascade (median of ``runs`` runs after ``warmup``; CPU model and versions in
``baf_cascade_env.json``). Timings depend on the machine. Notebook use::

    from fraudmon.experiments.baf_cascade import run
    out = run("configs/baf_cascade.yaml", smoke=True)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraudmon.cascade import Cascade, Gate, environment_info, time_per_100k
from fraudmon.data import baf
from fraudmon.metrics import fpr_at_threshold, mean_sd, recall_at_threshold, threshold_at_fpr
from fraudmon.models import fit_lightgbm
from fraudmon.runtime import Run, cli, load_config, make_key, repo_root
from fraudmon.seeding import set_global_seed


def _params(cfg: dict[str, Any], variant: str) -> dict[str, Any]:
    src = cfg["model"].get("params_from")
    path = (Path(src) if Path(src).is_absolute() else repo_root() / src) if src else None
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get(variant, {}).get("best_params", {})


def evaluate_cascade(
    df: pd.DataFrame, cfg: dict[str, Any], variant: str, seed: int
) -> list[dict[str, Any]]:
    """One record per gate retention level for a (variant, seed)."""
    train, val, test = baf.split_by_month(df)
    pre = baf.BAFPreprocessor().fit(train)
    if cfg.get("train_subsample"):
        train = train.sample(frac=cfg["train_subsample"], random_state=0).reset_index(drop=True)
    model = fit_lightgbm(
        train, pre, seed, _params(cfg, variant), int(cfg["model"]["num_threads"])
    )
    gate = Gate(cfg["gate_features"], seed).fit(train)
    y_test = test[baf.TARGET].to_numpy()
    fpr = float(cfg["alert_fpr"])

    # full model alone, threshold on validation
    thr_full = threshold_at_fpr(val[baf.TARGET].to_numpy(), model.score(val), fpr)
    s_full = model.score(test)
    recall_full = recall_at_threshold(y_test, s_full, thr_full)
    fpr_full = fpr_at_threshold(y_test, s_full, thr_full)

    tcfg = cfg["timing"]
    rows = int(tcfg["rows"])
    pool = test.sample(n=rows, replace=len(test) < rows, random_state=0).reset_index(drop=True)
    t_full = time_per_100k(model.score, pool, int(tcfg["warmup"]), int(tcfg["runs"]))

    records = []
    for retention in cfg["gate_retention"]:
        cascade = Cascade(gate, model)
        cascade.fit_thresholds(val, float(retention), fpr)
        alert, share = cascade.alerts(test)
        g_test = gate.score(test)
        t_casc = time_per_100k(
            lambda d, c=cascade: c.alerts(d), pool, int(tcfg["warmup"]), int(tcfg["runs"])
        )
        records.append({
            "variant": variant, "seed": seed, "retention_target": float(retention),
            "gate_threshold": cascade.gate_threshold, "share_to_stage2": share,
            "gate_fraud_retention_test": float(
                np.mean(g_test[y_test == 1] >= cascade.gate_threshold)
            ),
            "recall_full": recall_full, "test_fpr_full": fpr_full,
            "recall_cascade": float(np.mean(alert[y_test == 1])),
            "test_fpr_cascade": float(np.mean(alert[y_test == 0])),
            "ms_per_100k_full": t_full["median_ms"], "ms_per_100k_cascade": t_casc["median_ms"],
            "speedup": t_full["median_ms"] / t_casc["median_ms"],
            "ms_full_p25": t_full["p25_ms"], "ms_full_p75": t_full["p75_ms"],
            "ms_cascade_p25": t_casc["p25_ms"], "ms_cascade_p75": t_casc["p75_ms"],
        })
    return records


def summarize(run: Run, cfg: dict[str, Any]) -> dict[str, Path]:
    rows = [r for _, recs in run.items() for r in recs]
    frame = pd.DataFrame(rows).sort_values(["variant", "retention_target", "seed"])
    cols = [c for c in frame.columns if c not in ("variant", "seed", "retention_target")]
    summary = []
    for (variant, retention), grp in frame.groupby(["variant", "retention_target"]):
        row: dict[str, Any] = {
            "variant": variant, "retention_target": retention, "n_seeds": len(grp)
        }
        for c in cols:
            row[f"{c}_mean"], row[f"{c}_sd"] = mean_sd(grp[c].to_numpy())
        row["recall_loss_mean"] = row["recall_full_mean"] - row["recall_cascade_mean"]
        summary.append(row)
    paths = {
        "rows": run.path("baf_cascade.csv"),
        "summary": run.path("baf_cascade_summary.csv"),
        "env": run.path("baf_cascade_env.json"),
    }
    frame.to_csv(paths["rows"], index=False)
    pd.DataFrame(summary).to_csv(paths["summary"], index=False)
    paths["env"].write_text(json.dumps(environment_info(), indent=2) + "\n", encoding="utf-8")
    return paths


def run(
    config_path: str | Path = "configs/baf_cascade.yaml",
    *,
    smoke: bool = False,
    seeds: list[int] | None = None,
    resume: bool = True,
    out_dir: str | Path | None = None,
) -> Path:
    """Run (or resume) the cascade experiment; returns the output folder."""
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
        run_.save(key, evaluate_cascade(df, cfg, variant, seed))
    summarize(run_, cfg)
    run_.finish()
    return run_.out_dir


def main(argv: list[str] | None = None) -> int:
    return cli(
        run,
        description="Cascade cost (PLAN.md Phase 7d)",
        default_config="configs/baf_cascade.yaml",
        argv=argv,
    )
