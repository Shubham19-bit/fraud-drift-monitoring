"""Phase 3: describe every BAF variant and write ``results/data_card.json``.

Records rows, columns, monthly fraud rate, age-group shares, the share of -1 values per
column (to confirm which columns use -1 as a missing sentinel) and category levels. Nothing is
assumed: whatever the files contain is what gets written. Surprises go to OPEN_QUESTIONS.md.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraudmon.data import baf
from fraudmon.runtime import Run, cli, load_config, repo_root, results_root


def describe_variant(df: pd.DataFrame) -> dict[str, Any]:
    """Summary statistics of one variant (JSON-serializable)."""
    by_month = df.groupby(baf.MONTH)[baf.TARGET].agg(["size", "mean"])
    age_ge50 = baf.age_group(df)
    numeric = df.select_dtypes("number").drop(columns=[baf.TARGET, baf.MONTH], errors="ignore")
    minus_one = (numeric == -1).mean()
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "months": sorted(int(m) for m in df[baf.MONTH].unique()),
        "fraud_rate_overall": float(df[baf.TARGET].mean()),
        "monthly": {
            int(m): {"rows": int(r["size"]), "fraud_rate": float(r["mean"])}
            for m, r in by_month.iterrows()
        },
        "age_ge50_share_overall": float(age_ge50.mean()),
        "age_ge50_share_by_month": {
            int(m): float(age_ge50[(df[baf.MONTH] == m).to_numpy()].mean())
            for m in sorted(df[baf.MONTH].unique())
        },
        "fraud_rate_by_age_group": {
            "lt50": float(df.loc[age_ge50 == 0, baf.TARGET].mean()),
            "ge50": float(df.loc[age_ge50 == 1, baf.TARGET].mean()),
        },
        "share_equal_minus_one": {
            c: float(v) for c, v in minus_one.items() if v > 0
        },
        "categorical_levels": {
            c: {str(k): int(v) for k, v in df[c].value_counts(dropna=False).items()}
            for c in baf.CATEGORICAL
            if c in df.columns
        },
        "missing_values_nan": {
            c: int(v) for c, v in df.isna().sum().items() if v > 0
        },
        "expected_sentinel_columns_missing_from_data": [
            c for c in baf.SENTINEL_COLUMNS if c not in df.columns
        ],
        "sentinel_columns_without_minus_one": [
            c for c in baf.SENTINEL_COLUMNS if c in df.columns and c not in minus_one[minus_one > 0]
        ],
    }


def run(
    config_path: str | Path = "configs/check_data.yaml",
    *,
    smoke: bool = False,
    seeds: list[int] | None = None,
    resume: bool = True,
    out_dir: str | Path | None = None,
) -> Path:
    """Write ``data_card.json`` (and print a short table) for every configured variant."""
    path = Path(config_path)
    if not path.exists():
        path = repo_root() / config_path
    cfg = load_config(path, smoke=smoke, seeds=seeds)
    run_ = Run(cfg["name"], cfg, out_dir=out_dir, resume=resume)
    raw_dir = cfg.get("raw_dir")
    card: dict[str, Any] = {"variants": {}}
    for key in run_.cells(cfg["variants"], desc="check_data"):
        df = baf.load_baf(key, raw_dir=raw_dir, cache_dir=cfg.get("cache_dir"))
        run_.save(key, describe_variant(df))
    for variant in cfg["variants"]:
        card["variants"][variant] = run_.get(variant)
    card["splits"] = {
        "train_months": list(baf.TRAIN_MONTHS),
        "val_months": list(baf.VAL_MONTHS),
        "test_months": list(baf.TEST_MONTHS),
    }
    target = run_.path("data_card.json")
    text = json.dumps(card, indent=2, default=_json_default) + "\n"
    target.write_text(text, encoding="utf-8")
    if not run_.smoke and out_dir is None:  # PLAN.md: the card lives at results/data_card.json
        (results_root() / "data_card.json").write_text(text, encoding="utf-8")
    _print_table(card)
    run_.finish()
    return run_.out_dir


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj).__name__)


def _print_table(card: dict[str, Any]) -> None:
    rows = []
    for variant, d in card["variants"].items():
        rows.append(
            {
                "variant": variant,
                "rows": d["rows"],
                "cols": d["columns"],
                "months": f"{min(d['months'])}-{max(d['months'])}",
                "fraud_rate": round(d["fraud_rate_overall"], 5),
                "age>=50": round(d["age_ge50_share_overall"], 4),
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    return cli(
        run,
        description="Describe BAF variants and write data_card.json (PLAN.md Phase 3)",
        default_config="configs/check_data.yaml",
        argv=argv,
    )
