"""Scaling-law helpers: minimum detectable window size n*, log-log slopes, PSI theory.

Theory (docs/theory.md): for a fraud-only shift the PSI signal is pi^2 * D, so
``n* = lambda* / (pi^2 * D)`` where ``lambda*`` is the non-centrality at which a chi-square
test with ``B - 1`` degrees of freedom reaches the target power at the target false-alarm rate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, stats

from fraudmon.data.gaussian import feature_marginals


def lambda_star(df: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Non-centrality for which a level-``alpha`` chi-square(df) test has the given power."""
    crit = stats.chi2.ppf(1.0 - alpha, df)
    return float(
        optimize.brentq(lambda lam: stats.ncx2.sf(crit, df, lam) - power, 1e-6, 1e4)
    )


def psi_nstar_theory(
    pi: float | np.ndarray, D: float, n_bins: int = 10, alpha: float = 0.05, power: float = 0.8
) -> float | np.ndarray:
    """Theoretical n* for PSI under a fraud-only shift with signal constant ``D``."""
    return lambda_star(n_bins - 1, alpha, power) / (np.asarray(pi) ** 2 * D)


def gaussian_psi_D(feature: int, pi: float, m: float, n_bins: int = 10) -> float:
    """Exact D = sum_b (f1'_b - f1_b)^2 / p_b for one Gaussian-generator feature.

    Bins are the population deciles of the mixture at prevalence ``pi`` under m = 1; f1 is the
    stable fraud density and f1' the mimicry fraud density (mean scaled by ``m``).
    """
    mu0, mu1, sd = feature_marginals(feature, 1.0)
    _, mu1_shift, _ = feature_marginals(feature, m)

    def mixture_cdf(x: float) -> float:
        return float((1 - pi) * stats.norm.cdf(x, mu0, sd) + pi * stats.norm.cdf(x, mu1, sd))

    probs = np.arange(1, n_bins) / n_bins
    edges = np.array(
        [optimize.brentq(lambda x, p=p: mixture_cdf(x) - p, -20, 20) for p in probs]
    )
    cuts = np.concatenate([[-np.inf], edges, [np.inf]])
    p_b = np.diff((1 - pi) * stats.norm.cdf(cuts, mu0, sd) + pi * stats.norm.cdf(cuts, mu1, sd))
    f1 = np.diff(stats.norm.cdf(cuts, mu1, sd))
    f1_shift = np.diff(stats.norm.cdf(cuts, mu1_shift, sd))
    return float(np.sum((f1_shift - f1) ** 2 / p_b))


def nstar_from_power(
    ns: np.ndarray, power: np.ndarray, target: float = 0.8
) -> tuple[float, str]:
    """Smallest window size reaching ``target`` power, log-interpolated between grid points.

    Returns ``(n_star, status)``. ``status`` is ``"ok"``, ``"left_censored"`` (target already
    met at the smallest n; n* is then reported as that n, an upper bound) or
    ``"right_censored"`` (target not met on the grid; n* is NaN).
    """
    ns = np.asarray(ns, dtype=float)
    power = np.asarray(power, dtype=float)
    order = np.argsort(ns)
    ns, power = ns[order], power[order]
    hit = np.flatnonzero(power >= target)
    if hit.size == 0:
        return float("nan"), "right_censored"
    i = int(hit[0])
    if i == 0:
        return float(ns[0]), "left_censored"
    frac = (target - power[i - 1]) / (power[i] - power[i - 1])
    log_n = np.log(ns[i - 1]) + frac * (np.log(ns[i]) - np.log(ns[i - 1]))
    return float(np.exp(log_n)), "ok"


def fit_loglog_slope(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """OLS slope of log10(y) on log10(x): ``(slope, intercept, stderr)``."""
    res = stats.linregress(np.log10(x), np.log10(y))
    return float(res.slope), float(res.intercept), float(res.stderr)


def _as_list(by: str | list[str] | tuple[str, ...]) -> list[str]:
    return [by] if isinstance(by, str) else list(by)


def nstar_table(
    power_df: pd.DataFrame, target: float = 0.8, by: tuple[str, ...] = ()
) -> pd.DataFrame:
    """n* per (``by`` keys, seed, detector, pi) from a power table (seed/detector/pi/n/power)."""
    keys = [*_as_list(by), "seed", "detector", "pi"]
    rows = []
    for group, grp in power_df.groupby(keys):
        nstar, status = nstar_from_power(grp["n"].to_numpy(), grp["power"].to_numpy(), target)
        rows.append({**dict(zip(keys, group, strict=True)), "nstar": nstar, "status": status})
    return pd.DataFrame(rows)


def pooled_nstar_table(
    power_df: pd.DataFrame, target: float = 0.8, by: tuple[str, ...] = ()
) -> pd.DataFrame:
    """n* from the seed-averaged power curve, one row per (``by`` keys, detector, pi)."""
    keys = [*_as_list(by), "detector", "pi"]
    pooled = power_df.groupby([*keys, "n"], as_index=False)["power"].mean()
    rows = []
    for group, grp in pooled.groupby(keys):
        nstar, status = nstar_from_power(grp["n"].to_numpy(), grp["power"].to_numpy(), target)
        rows.append({**dict(zip(keys, group, strict=True)), "nstar": nstar, "status": status})
    return pd.DataFrame(rows)


def slope_table(
    nstar_seed: pd.DataFrame, nstar_pooled: pd.DataFrame, by: tuple[str, ...] = ()
) -> pd.DataFrame:
    """Log-log slope of n* against pi per (``by`` keys, detector); uncensored levels only.

    ``slope_pooled`` uses the seed-averaged power curves; ``slope_seed_mean``/``_sd`` are the
    mean and SD of the per-seed slopes (seeds with fewer than 3 uncensored levels are skipped).
    """
    keys = [*_as_list(by), "detector"]
    rows = []
    for group, grp in nstar_pooled.groupby(keys):
        group = group if isinstance(group, tuple) else (group,)
        ident = dict(zip(keys, group, strict=True))
        ok = grp[grp["status"] == "ok"]
        row = {**ident, "n_points_pooled": len(ok)}
        if len(ok) >= 3:
            slope, intercept, se = fit_loglog_slope(ok["pi"].to_numpy(), ok["nstar"].to_numpy())
            row.update(slope_pooled=slope, intercept_pooled=intercept, slope_pooled_se=se)
        mask = np.ones(len(nstar_seed), dtype=bool)
        for key, value in ident.items():
            mask &= (nstar_seed[key] == value).to_numpy()
        seed_slopes = []
        for _, sg in nstar_seed[mask].groupby("seed"):
            sg = sg[sg["status"] == "ok"]
            if len(sg) >= 3:
                seed_slopes.append(fit_loglog_slope(sg["pi"].to_numpy(), sg["nstar"].to_numpy())[0])
        if seed_slopes:
            row.update(
                slope_seed_mean=float(np.mean(seed_slopes)),
                slope_seed_sd=float(np.std(seed_slopes, ddof=1)) if len(seed_slopes) > 1 else 0.0,
                n_seeds_fitted=len(seed_slopes),
            )
        rows.append(row)
    return pd.DataFrame(rows)
