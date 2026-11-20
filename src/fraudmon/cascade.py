"""Two-stage cascade: a cheap gate in front of the LightGBM model (PLAN.md Phase 7d).

Stage 1 is a logistic regression on a few cheap-to-obtain features. Applications whose gate score
falls below a threshold are cleared without running stage 2; the threshold keeps a target share
(``retention``, e.g. 99%) of the validation frauds. Stage 2 (the full model) scores only the rows
that pass, and its alert threshold is set on validation so that the *whole cascade* has a 5% FPR.
"""

from __future__ import annotations

import os
import platform
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import lightgbm
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression

from fraudmon.data import baf
from fraudmon.models import FittedModel


def _threshold_at_most(sorted_scores: np.ndarray, k: int) -> float:
    """Smallest threshold ``t`` with at most ``k`` of the ascending ``sorted_scores`` >= ``t``.

    Tied scores are never split: if the ``k``-th highest value is shared with lower-ranked rows
    the threshold moves up to the next distinct value (``inf`` when even the top value ties past k).
    """
    n = len(sorted_scores)
    for value in np.unique(sorted_scores):
        if n - np.searchsorted(sorted_scores, value, side="left") <= k:
            return float(value)
    return float("inf")


class Gate:
    """Logistic regression on a feature subset (numerics standardized, categoricals one-hot)."""

    def __init__(self, features: list[str], seed: int = 0) -> None:
        self.features = list(features)
        self.seed = seed

    def _design(self, df: pd.DataFrame) -> np.ndarray:
        parts = []
        for col in self.features:
            if col in self.categories_:
                cats = self.categories_[col]
                codes = pd.Categorical(df[col].astype(object), categories=cats).codes
                onehot = np.zeros((len(df), len(cats)))
                valid = codes >= 0
                onehot[np.flatnonzero(valid), codes[valid]] = 1.0
                parts.append(onehot)
            else:
                x = df[col].to_numpy(dtype=float)
                if col in baf.SENTINEL_COLUMNS:
                    x = np.where(x == -1.0, self.medians_[col], x)
                parts.append(((x - self.means_[col]) / self.stds_[col])[:, None])
        return np.hstack(parts)

    def fit(self, train: pd.DataFrame) -> Gate:
        self.categories_ = {
            c: sorted(train[c].dropna().unique().tolist())
            for c in self.features
            if isinstance(train[c].dtype, pd.CategoricalDtype) or train[c].dtype == object
        }
        self.medians_, self.means_, self.stds_ = {}, {}, {}
        for col in self.features:
            if col in self.categories_:
                continue
            x = train[col].to_numpy(dtype=float)
            if col in baf.SENTINEL_COLUMNS:
                x = np.where(x == -1.0, np.nan, x)
            self.medians_[col] = float(np.nanmedian(x))
            x = np.where(np.isnan(x), self.medians_[col], x)
            self.means_[col] = float(x.mean())
            self.stds_[col] = float(x.std()) or 1.0
        self.clf_ = LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=self.seed
        )
        self.clf_.fit(self._design(train), train[baf.TARGET].to_numpy())
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        """Gate log-odds (higher = more suspicious)."""
        return self.clf_.decision_function(self._design(df))


@dataclass
class Cascade:
    """Gate + full model with thresholds set on validation data only."""

    gate: Gate
    model: FittedModel
    gate_threshold: float = float("nan")
    alert_threshold: float = float("nan")
    retention: float = float("nan")
    fpr: float = float("nan")
    info: dict[str, Any] = field(default_factory=dict)

    def fit_thresholds(
        self, val: pd.DataFrame, retention: float = 0.99, fpr: float = 0.05
    ) -> None:
        """Set both thresholds on validation data.

        The gate keeps ``retention`` of the validation frauds. The stage-2 alert threshold is the
        smallest score such that at most ``floor(fpr * n_legit)`` legitimate validation rows of the
        *cascade* alert (rows the gate clears never alert; ties are not split), so the cascade FPR
        on validation is at most ``fpr``.
        """
        y = val[baf.TARGET].to_numpy()
        g = self.gate.score(val)
        # lower order statistic: at least ``retention`` of validation frauds score >= threshold
        self.gate_threshold = float(np.quantile(g[y == 1], 1.0 - retention, method="lower"))
        passed = g >= self.gate_threshold
        s2 = np.full(len(val), -np.inf)
        s2[passed] = self.model.score(val[passed])
        legit = np.sort(s2[y == 0])
        self.alert_threshold = _threshold_at_most(legit, int(np.floor(fpr * len(legit))))
        self.retention, self.fpr = retention, fpr

    def alerts(self, df: pd.DataFrame) -> tuple[np.ndarray, float]:
        """Boolean alerts for ``df`` and the share of rows that reached stage 2."""
        passed = self.gate.score(df) >= self.gate_threshold
        alert = np.zeros(len(df), dtype=bool)
        if passed.any():
            alert[passed] = self.model.score(df[passed]) >= self.alert_threshold
        return alert, float(passed.mean())


def time_per_100k(
    fn: Callable[[pd.DataFrame], Any],
    df: pd.DataFrame,
    n_warmup: int = 5,
    n_runs: int = 20,
) -> dict[str, float]:
    """Wall-clock milliseconds to process 100k rows: median and spread over ``n_runs`` runs.

    ``df`` must contain 100,000 rows; the first ``n_warmup`` runs are discarded.
    """
    if len(df) != 100_000:
        raise ValueError("time_per_100k expects exactly 100,000 rows")
    for _ in range(n_warmup):
        fn(df)
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn(df)
        times.append((time.perf_counter() - t0) * 1000.0)
    t = np.asarray(times)
    return {
        "median_ms": float(np.median(t)),
        "p25_ms": float(np.percentile(t, 25)),
        "p75_ms": float(np.percentile(t, 75)),
        "n_runs": n_runs,
        "n_warmup": n_warmup,
    }


def environment_info() -> dict[str, str]:
    """CPU model and library versions to report next to any timing."""
    cpu = platform.processor() or "unknown"
    try:  # readable CPU name on Windows
        import winreg

        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        )
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except Exception:  # noqa: BLE001 - not Windows or registry unreadable: keep the fallback
        pass
    return {
        "cpu": cpu,
        "logical_cpus": str(os.cpu_count()),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "lightgbm": lightgbm.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }
