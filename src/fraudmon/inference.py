"""Seed-level inference on saved results: paired differences, Monte-Carlo error and n* intervals.

Everything here works on tables that earlier runs already wrote (per-seed power, per-seed cost and
fairness records), so no experiment is re-run. The unit of replication is the **seed**: with five
seeds a bootstrap or a sign test has very little resolution (the smallest two-sided exact sign-test
p-value is 2/2^5 = 0.0625), and windows inside one seed share a finite fraud pool, so none of these
intervals accounts for pool-size uncertainty. Read them as "consistent direction or not", not as
precise error bars.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from fraudmon.scaling import nstar_from_power

SUMMARY_COLUMNS = (
    "n_seeds", "mean_diff", "sd_diff", "ci_lo", "ci_hi", "n_pos", "n_neg", "sign_p", "t_p",
)


def binomial_mc_se(p: np.ndarray | float, windows: np.ndarray | float) -> np.ndarray | float:
    """Monte-Carlo standard error of a power estimate ``p`` from ``windows`` independent windows."""
    p = np.clip(p, 0.0, 1.0)
    return np.sqrt(p * (1.0 - p) / np.maximum(windows, 1))


def holm_adjust(pvalues: Sequence[float]) -> np.ndarray:
    """Holm step-down adjusted p-values (NaN inputs stay NaN and do not count as tests)."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    valid = np.flatnonzero(~np.isnan(p))
    if valid.size == 0:
        return out
    order = valid[np.argsort(p[valid])]
    m = valid.size
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        out[idx] = running
    return out


def seed_bootstrap_ci(
    values: np.ndarray, n_boot: int, rng: np.random.Generator, level: float = 0.95
) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean, resampling seeds with replacement."""
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        return float("nan"), float("nan")
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[idx].mean(axis=1)
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(means, [tail, 1.0 - tail])
    return float(lo), float(hi)


def paired_summary(
    a: np.ndarray, b: np.ndarray, n_boot: int, rng: np.random.Generator
) -> dict[str, float]:
    """Summarise per-seed differences ``a - b``.

    Returns the mean and SD of the differences, a seed-bootstrap 95% interval of the mean, the
    number of seeds with a positive / negative difference, the exact two-sided sign-test p-value
    (ties dropped) and the paired-t p-value (1.0 when every difference is zero, NaN when the
    differences are constant and non-zero).
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[~np.isnan(d)]
    n = int(d.size)
    out = {"n_seeds": float(n), "mean_diff": float("nan"), "sd_diff": float("nan"),
           "ci_lo": float("nan"), "ci_hi": float("nan"), "n_pos": 0.0, "n_neg": 0.0,
           "sign_p": float("nan"), "t_p": float("nan")}
    if n == 0:
        return out
    n_pos, n_neg = int(np.sum(d > 0)), int(np.sum(d < 0))
    out.update(mean_diff=float(d.mean()), n_pos=float(n_pos), n_neg=float(n_neg))
    out["sign_p"] = (
        1.0 if n_pos + n_neg == 0
        else float(stats.binomtest(n_pos, n_pos + n_neg, 0.5).pvalue)
    )
    if n >= 2:
        out["sd_diff"] = float(d.std(ddof=1))
        out["ci_lo"], out["ci_hi"] = seed_bootstrap_ci(d, n_boot, rng)
        if np.allclose(d, 0.0):
            out["t_p"] = 1.0
        elif np.ptp(d) > 1e-12:  # constant non-zero differences: the t statistic is undefined
            out["t_p"] = float(stats.ttest_1samp(d, 0.0).pvalue)
    return out


def paired_power_table(
    power_df: pd.DataFrame,
    pairs: Sequence[tuple[str, str]],
    cell_keys: Sequence[str],
    n_boot: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Per-cell paired power difference ``a - b`` over seeds, for each detector pair.

    ``cell_keys`` identify a cell (for example variant, scenario, pi, n). Seeds are matched, so
    both detectors saw the same seed's model and windows. ``sign_p_holm`` and ``t_p_holm`` are
    adjusted within each (pair, scenario) family over every cell in the table. Cells are
    different window sizes and prevalences of the same data, so the adjusted values are
    conservative guides, not a formal familywise guarantee.
    """
    keys = [*cell_keys, "seed"]
    rows = []
    for det_a, det_b in pairs:
        pa = power_df.loc[power_df["detector"] == det_a, [*keys, "power"]]
        pb = power_df.loc[power_df["detector"] == det_b, [*keys, "power"]]
        merged = pa.merge(pb, on=keys, suffixes=("_a", "_b"))
        for cell, grp in merged.groupby(list(cell_keys), sort=True):
            cell = cell if isinstance(cell, tuple) else (cell,)
            summ = paired_summary(grp["power_a"].to_numpy(), grp["power_b"].to_numpy(), n_boot, rng)
            rows.append({**dict(zip(cell_keys, cell, strict=True)), "detector_a": det_a,
                         "detector_b": det_b, "power_a": float(grp["power_a"].mean()),
                         "power_b": float(grp["power_b"].mean()), **summ})
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    family = ["detector_a", "detector_b", *(["scenario"] if "scenario" in table else [])]
    for col in ("sign_p", "t_p"):
        table[f"{col}_holm"] = np.nan
        for _, idx in table.groupby(family).groups.items():
            table.loc[idx, f"{col}_holm"] = holm_adjust(table.loc[idx, col].to_numpy())
    return table


def power_mc_table(power_df: pd.DataFrame, cell_keys: Sequence[str]) -> pd.DataFrame:
    """Mean power per cell and detector with the Monte-Carlo error implied by the window count.

    ``mc_se_mean`` is the standard error of the seed-mean power if windows were independent
    Bernoulli draws; it is a lower bound because windows within a seed share a finite fraud pool.
    ``seed_sd`` is the SD of the per-seed power (it contains the Monte-Carlo error and genuine
    seed-to-seed variation). ``mc_halfwidth_at_half`` is the 95% half-width at power 0.5.
    """
    keys = [*cell_keys, "detector"]
    rows = []
    for cell, grp in power_df.groupby(keys, sort=True):
        s = len(grp)
        p = grp["power"].to_numpy()
        w = grp["windows"].to_numpy()
        mc_var = binomial_mc_se(p, w) ** 2
        rows.append({
            **dict(zip(keys, cell, strict=True)),
            "n_seeds": s,
            "windows": int(w.min()),
            "power_mean": float(p.mean()),
            "seed_sd": float(p.std(ddof=1)) if s > 1 else float("nan"),
            "mc_se_mean": float(np.sqrt(mc_var.sum()) / s),
            "mc_halfwidth_at_half": float(1.96 * binomial_mc_se(0.5, w.min())),
        })
    return pd.DataFrame(rows)


def nstar_interval_table(
    power_df: pd.DataFrame, cell_keys: Sequence[str], target: float = 0.8
) -> pd.DataFrame:
    """n* with an interval that says what the grid and the seed spread actually pin down.

    ``cell_keys`` identify a power curve up to the window size (variant, scenario, pi, ...); the
    curve runs over ``n`` and is averaged over seeds, as in ``pooled_nstar_table``. Columns:

    * ``nstar_interp``: the log-interpolated value (identical to ``baf_nstar.csv``);
    * ``grid_below`` / ``grid_above``: the grid sizes either side of the first crossing of the
      seed-mean curve (the interpolation only picks a point inside this bracket);
    * ``sure_below``: largest n whose upper 95% bound (t interval over seeds) is below the
      target, searched below ``sure_above``; ``sure_above``: smallest n whose lower bound is at
      or above the target. n* lies in ``(sure_below, sure_above]`` if the curve is monotone.
    """
    keys = [*cell_keys, "detector", "pi"] if "pi" not in cell_keys else [*cell_keys, "detector"]
    rows = []
    for cell, grp in power_df.groupby(keys, sort=True):
        per_n = grp.groupby("n")["power"].agg(["mean", "std", "count"]).sort_index()
        ns = per_n.index.to_numpy(dtype=float)
        mean = per_n["mean"].to_numpy()
        count = per_n["count"].to_numpy()
        sd = per_n["std"].fillna(0.0).to_numpy()
        tcrit = np.where(count > 1, stats.t.ppf(0.975, np.maximum(count - 1, 1)), np.nan)
        half = tcrit * sd / np.sqrt(count)
        nstar, status = nstar_from_power(ns, mean, target)
        hit = np.flatnonzero(mean >= target)
        first = int(hit[0]) if hit.size else None
        grid_below = float(ns[first - 1]) if first not in (None, 0) else float("nan")
        grid_above = float(ns[first]) if first is not None else float("nan")
        sure_hit = np.flatnonzero(mean - half >= target)
        sure_above_i = int(sure_hit[0]) if sure_hit.size else None
        limit = sure_above_i if sure_above_i is not None else len(ns)
        below = np.flatnonzero(mean[:limit] + half[:limit] < target)
        rows.append({
            **dict(zip(keys, cell, strict=True)),
            "status": status,
            "nstar_interp": nstar,
            "grid_below": grid_below,
            "grid_above": grid_above,
            "sure_below": float(ns[below[-1]]) if below.size else float("nan"),
            "sure_above": float(ns[sure_above_i]) if sure_above_i is not None else float("nan"),
        })
    return pd.DataFrame(rows)


def relative_cost_by_seed(
    records: pd.DataFrame, baseline: str, setting_keys: Sequence[str]
) -> pd.DataFrame:
    """Per-seed total cost of every policy divided by that seed's ``baseline`` policy total.

    ``records`` is the month-level cost table; totals are summed over months within
    (``setting_keys``, seed, policy) before the ratio is taken.
    """
    keys = [*setting_keys, "seed", "policy"]
    totals = records.groupby(keys, as_index=False)["total"].sum()
    base = totals[totals["policy"] == baseline].drop(columns="policy")
    merged = totals.merge(base, on=[*setting_keys, "seed"], suffixes=("", "_base"))
    merged["ratio"] = merged["total"] / merged["total_base"]
    return merged.drop(columns=["total", "total_base"])


def cost_paired_table(
    ratios: pd.DataFrame, setting_keys: Sequence[str], baseline: str, n_boot: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Mean per-seed cost ratio against ``baseline`` with a seed interval and sign tests.

    ``rel_cost`` is the mean ratio (below 1 = cheaper than the baseline); ``ci_lo``/``ci_hi``
    bracket it; ``n_pos`` counts seeds where the policy is dearer than the baseline.
    """
    rows = []
    for cell, grp in ratios[ratios["policy"] != baseline].groupby([*setting_keys, "policy"]):
        r = grp["ratio"].to_numpy()
        summ = paired_summary(r, np.ones_like(r), n_boot, rng)
        rows.append({**dict(zip([*setting_keys, "policy"], cell, strict=True)),
                     "baseline": baseline, "rel_cost": 1.0 + summ["mean_diff"],
                     **{k: summ[k] for k in SUMMARY_COLUMNS if k != "mean_diff"}})
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    for col in ("ci_lo", "ci_hi"):
        table[col] = 1.0 + table[col]
    table["sign_p_holm"] = holm_adjust(table["sign_p"].to_numpy())
    table["t_p_holm"] = holm_adjust(table["t_p"].to_numpy())
    return table


def seed_mean_table(
    df: pd.DataFrame, group_keys: Sequence[str], value_cols: Sequence[str], n_boot: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Average month-level values within seed, then summarise the per-seed means against zero.

    Used for the fairness deltas, which are already differences to the fixed policy.
    """
    per_seed = df.groupby([*group_keys, "seed"], as_index=False)[list(value_cols)].mean()
    rows = []
    for col in value_cols:
        for cell, grp in per_seed.groupby(list(group_keys)):
            cell = cell if isinstance(cell, tuple) else (cell,)
            v = grp[col].to_numpy()
            summ = paired_summary(v, np.zeros_like(v), n_boot, rng)
            rows.append({**dict(zip(group_keys, cell, strict=True)), "metric": col, **summ})
    return pd.DataFrame(rows)
