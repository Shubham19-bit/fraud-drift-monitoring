"""Phase 4a: baseline fraud models on BAF (logistic regression and LightGBM).

Thresholds are set on the validation month (5); the test months (6-7) are used only to
report. Notebook use::

    from fraudmon.experiments.baf_baseline import run
    out = run("configs/baf_baseline.yaml", smoke=True)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from fraudmon.data import baf
from fraudmon.metrics import (
    average_precision,
    fpr_at_threshold,
    group_rates,
    mean_sd,
    recall_at_fpr,
    recall_at_threshold,
    threshold_at_fpr,
)
from fraudmon.models import FittedModel, fit_lightgbm, fit_logistic, random_search_lightgbm
from fraudmon.runtime import Run, cli, load_config, make_key, repo_root, results_root
from fraudmon.seeding import set_global_seed

REPORT_METRICS = ["recall_at_1fpr", "recall_at_5fpr", "average_precision", "fpr_ratio_5fpr"]


def _pct_label(fpr: float) -> str:
    return f"{int(round(fpr * 100))}fpr"


def evaluate(
    model: FittedModel, val: pd.DataFrame, test: pd.DataFrame, fpr_points: list[float]
) -> dict[str, float]:
    """Test metrics with thresholds fixed on validation negatives."""
    s_val, s_test = model.score(val), model.score(test)
    y_val, y_test = val[baf.TARGET].to_numpy(), test[baf.TARGET].to_numpy()
    group = baf.age_group(test)
    out: dict[str, float] = {"average_precision": average_precision(y_test, s_test)}
    for fpr in fpr_points:
        tag = _pct_label(fpr)
        thr = threshold_at_fpr(y_val, s_val, fpr)
        out[f"threshold_{tag}"] = thr
        out[f"recall_at_{tag}"] = recall_at_threshold(y_test, s_test, thr)
        out[f"test_fpr_at_{tag}"] = fpr_at_threshold(y_test, s_test, thr)
        out[f"recall_at_{tag}_oracle"] = recall_at_fpr(y_test, s_test, fpr)
        for key, value in group_rates(y_test, s_test, group, thr).items():
            out[f"{key}_{tag}"] = value
    return out


def _load(cfg: dict[str, Any], variant: str):
    df = baf.load_baf(variant, raw_dir=cfg.get("raw_dir"), cache_dir=cfg.get("cache_dir"))
    if cfg.get("subsample_frac"):
        df = df.sample(frac=cfg["subsample_frac"], random_state=0).reset_index(drop=True)
    return baf.split_by_month(df)


def summarize(run: Run, cfg: dict[str, Any]) -> dict[str, Path]:
    """Write per-seed rows, mean/SD summary, chosen hyperparameters and the LaTeX table."""
    rows = [v for k, v in run.items() if k.startswith("eval|")]
    frame = pd.DataFrame(rows).sort_values(["variant", "model", "seed"]).reset_index(drop=True)
    metric_cols = [c for c in frame.columns if c not in ("variant", "model", "seed")]
    summary_rows = []
    for (variant, model), grp in frame.groupby(["variant", "model"]):
        row: dict[str, Any] = {"variant": variant, "model": model, "n_seeds": len(grp)}
        for col in metric_cols:
            mean, sd = mean_sd(grp[col].to_numpy())
            row[f"{col}_mean"], row[f"{col}_sd"] = mean, sd
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    params = {k.split("=", 1)[1]: v for k, v in run.items() if k.startswith("tune|")}

    default = run.out_dir == results_root() / run.name
    table_dir = (results_root() if default else run.out_dir) / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "rows": run.path("baf_baseline.csv"),
        "summary": run.path("baf_baseline_summary.csv"),
        "params": run.path("baf_baseline_params.json"),
        "latex": table_dir / "baseline.tex",
    }
    frame.to_csv(paths["rows"], index=False)
    summary.to_csv(paths["summary"], index=False)
    paths["params"].write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
    paths["latex"].write_text(_latex_table(summary), encoding="utf-8")
    return paths


def _latex_table(summary: pd.DataFrame) -> str:
    def fmt(row: pd.Series, col: str) -> str:
        return f"{row[f'{col}_mean']:.3f} $\\pm$ {row[f'{col}_sd']:.3f}"

    cols = [("recall_at_1fpr", "Recall@1\\%FPR"), ("recall_at_5fpr", "Recall@5\\%FPR"),
            ("average_precision", "AP"), ("fpr_ratio_5fpr", "FPR ratio")]
    lines = [
        "\\begin{tabular}{llcccc}", "\\toprule",
        "Variant & Model & " + " & ".join(label for _, label in cols) + " \\\\", "\\midrule",
    ]
    for _, row in summary.iterrows():
        cells = [fmt(row, c) for c, _ in cols]
        lines.append(f"{row['variant']} & {row['model']} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def run(
    config_path: str | Path = "configs/baf_baseline.yaml",
    *,
    smoke: bool = False,
    seeds: list[int] | None = None,
    resume: bool = True,
    out_dir: str | Path | None = None,
) -> Path:
    """Run (or resume) the baseline experiment; returns the output folder."""
    path = Path(config_path)
    if not path.exists():
        path = repo_root() / config_path
    cfg = load_config(path, smoke=smoke, seeds=seeds)
    run_ = Run(cfg["name"], cfg, out_dir=out_dir, resume=resume)
    tune = cfg["tune"]
    threads = int(cfg.get("num_threads", 1))

    for variant in cfg["variants"]:
        keys = [
            "eval|" + make_key(variant=variant, model=m, seed=sd)
            for m in cfg["models"]
            for sd in cfg["seeds"]
        ]
        if all(run_.is_done(k) for k in keys):
            continue
        train, val, test = _load(cfg, variant)  # test is only used inside evaluate()
        pre = baf.BAFPreprocessor().fit(train)
        best_params: dict[str, Any] = {}
        if "lightgbm" in cfg["models"]:
            tune_key = f"tune|variant={variant}"
            if not run_.is_done(tune_key):
                set_global_seed(cfg["seeds"][0])
                best, log = random_search_lightgbm(
                    train, val, pre, n_trials=tune["trials"], seed=cfg["seeds"][0],
                    metric=tune["metric"], num_threads=threads,
                )
                run_.save(tune_key, {"best_params": best, "trials": log})
            best_params = run_.get(tune_key)["best_params"]
        for key in run_.cells(keys, desc=f"{cfg['name']}:{variant}"):
            fields = dict(p.split("=", 1) for p in key.removeprefix("eval|").split("|"))
            model_name, seed = fields["model"], int(fields["seed"])
            set_global_seed(seed)
            if model_name == "logistic":
                fitted = fit_logistic(train, pre, seed)
            else:
                fitted = fit_lightgbm(train, pre, seed, best_params, threads)
            metrics = evaluate(fitted, val, test, cfg["fpr_points"])
            run_.save(key, {"variant": variant, "model": model_name, "seed": seed, **metrics})
    summarize(run_, cfg)
    run_.finish()
    return run_.out_dir


def main(argv: list[str] | None = None) -> int:
    return cli(
        run,
        description="BAF baseline models (PLAN.md Phase 4a)",
        default_config="configs/baf_baseline.yaml",
        argv=argv,
    )
