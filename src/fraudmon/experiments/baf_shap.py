"""Phase 7c: how stable are TreeSHAP explanations of the fraud model on BAF?

For each (variant, seed): ``n_boot`` LightGBM retrains on bootstrap resamples of the training
months (0-4); TreeSHAP on one fixed sample of ``n_explain`` test rows (explanations are not used to
tune anything, so test rows are fine). Reports top-k Jaccard and Kendall tau across retrains, and
per-row attribution change when numeric inputs move +/- 1% in quantile rank. Notebook use::

    from fraudmon.experiments.baf_shap import run
    out = run("configs/baf_shap.yaml", smoke=True)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraudmon.data import baf
from fraudmon.explain import (
    attribution_change,
    global_importance,
    pairwise_stability,
    quantile_shift,
    shap_values,
)
from fraudmon.metrics import mean_sd
from fraudmon.models import fit_lightgbm
from fraudmon.runtime import Run, cli, load_config, make_key, repo_root
from fraudmon.seeding import set_global_seed


def _params(cfg: dict[str, Any], variant: str) -> dict[str, Any]:
    src = cfg["model"].get("params_from")
    path = (Path(src) if Path(src).is_absolute() else repo_root() / src) if src else None
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get(variant, {}).get("best_params", {})


def stability_for(df: pd.DataFrame, cfg: dict[str, Any], variant: str, seed: int) -> dict[str, Any]:
    """Bootstrap retrains, TreeSHAP on a fixed test sample, and the perturbation analysis."""
    train, _, test = baf.split_by_month(df)
    pre = baf.BAFPreprocessor().fit(train)
    frac = cfg.get("train_subsample")
    if frac:
        train = train.sample(frac=frac, random_state=0).reset_index(drop=True)
    sample = test.sample(n=min(int(cfg["n_explain"]), len(test)), random_state=seed)
    sample = sample.reset_index(drop=True)
    params = _params(cfg, variant)
    threads = int(cfg["model"]["num_threads"])

    importances, names, base_model, base_phi = [], [], None, None
    for b in range(int(cfg["n_boot"])):
        rng = np.random.default_rng([seed, 41, b])
        boot = train.iloc[rng.integers(0, len(train), len(train))]
        model = fit_lightgbm(boot, pre, seed * 1000 + b, params, threads)
        phi, names = shap_values(model, sample)
        importances.append(global_importance(phi))
        if b == 0:
            base_model, base_phi = model, phi
    out: dict[str, Any] = {
        **pairwise_stability(importances, int(cfg["top_k"])),
        "n_boot": int(cfg["n_boot"]),
        "n_features": len(names),
        "top_features_retrain0": [
            names[i] for i in np.argsort(-importances[0], kind="stable")[: int(cfg["top_k"])]
        ],
        "importance": {n: [float(v[i]) for v in importances] for i, n in enumerate(names)},
    }
    numeric = [
        c for c in pre.numeric_columns_ if train[c].nunique() > 10  # skip flags / coded levels
    ]
    assert base_model is not None and base_phi is not None
    for delta in cfg["perturb_deltas"]:
        moved = quantile_shift(sample, train, numeric, float(delta))
        phi_moved, _ = shap_values(base_model, moved)
        score_change = np.abs(base_model.score(moved) - base_model.score(sample))
        out[f"perturb_{delta:+g}"] = {
            **attribution_change(base_phi, phi_moved, int(cfg["row_top_k"])),
            "mean_abs_score_change": float(np.mean(score_change)),
            "n_perturbed_features": len(numeric),
        }
    return out


def summarize(run: Run, cfg: dict[str, Any]) -> dict[str, Path]:
    rows, imp_rows = [], []
    for key, rec in run.items():
        fields = dict(p.split("=", 1) for p in key.split("|"))
        row = {"variant": fields["variant"], "seed": int(fields["seed"])}
        for k, v in rec.items():
            if k in ("importance", "top_features_retrain0"):
                continue
            if isinstance(v, dict):
                row.update({f"{k}_{m}": x for m, x in v.items()})
            else:
                row[k] = v
        rows.append(row)
        for feat, vals in rec["importance"].items():
            for b, val in enumerate(vals):
                imp_rows.append({**{"variant": fields["variant"], "seed": int(fields["seed"])},
                                 "boot": b, "feature": feat, "mean_abs_shap": val})
    frame = pd.DataFrame(rows).sort_values(["variant", "seed"])
    metric_cols = [c for c in frame.columns if c not in ("variant", "seed", "n_boot", "n_features",
                                                         "n_pairs")]
    summary = []
    for variant, grp in frame.groupby("variant"):
        row: dict[str, Any] = {"variant": variant, "n_seeds": len(grp)}
        for c in metric_cols:
            row[f"{c}_mean"], row[f"{c}_sd"] = mean_sd(grp[c].to_numpy())
        summary.append(row)
    paths = {
        "stability": run.path("baf_shap_stability.csv"),
        "summary": run.path("baf_shap_summary.csv"),
        "importance": run.path("baf_shap_importance.csv"),
    }
    frame.to_csv(paths["stability"], index=False)
    pd.DataFrame(summary).to_csv(paths["summary"], index=False)
    pd.DataFrame(imp_rows).to_csv(paths["importance"], index=False)
    return paths


def run(
    config_path: str | Path = "configs/baf_shap.yaml",
    *,
    smoke: bool = False,
    seeds: list[int] | None = None,
    resume: bool = True,
    out_dir: str | Path | None = None,
) -> Path:
    """Run (or resume) the SHAP-stability experiment; returns the output folder."""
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
        run_.save(key, stability_for(df, cfg, variant, seed))
    summarize(run_, cfg)
    run_.finish()
    return run_.out_dir


def main(argv: list[str] | None = None) -> int:
    return cli(
        run,
        description="SHAP stability (PLAN.md Phase 7c)",
        default_config="configs/baf_shap.yaml",
        argv=argv,
    )
