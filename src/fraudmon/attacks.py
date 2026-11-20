"""Mimicry and benign-shift transforms for BAF-shaped frames (PLAN.md Phase 5, scenarios 3-4).

``QuantileMimicry`` moves chosen features of a set of rows toward another class's distribution:

* numeric feature: ``x' = x + alpha * (Q_dst(u) - x)`` where ``u`` is the row's own quantile rank
  among the *source* class in the training months and ``Q_dst`` the destination-class quantile
  function;
* categorical-like feature (category dtype, or at most ``max_unique`` distinct training values,
  e.g. 0/1 flags): with probability ``alpha`` the value is replaced by a draw from the destination
  class's training distribution.

``direction="to_legit"`` is fraud mimicry (source = fraud). ``direction="to_fraud"`` moves
legitimate rows toward fraud-like values: one reading of PLAN.md's "benign(delta)" scenario,
which is ambiguous (see results/OPEN_QUESTIONS.md).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd

from fraudmon.data.baf import TARGET


def top_features(importance: pd.Series, k: int) -> list[str]:
    """Top-``k`` base column names by importance (``<col>_missing`` indicators map to ``<col>``)."""
    seen: list[str] = []
    for name in importance.sort_values(ascending=False).index:
        base = name.removesuffix("_missing")
        if base not in seen:
            seen.append(base)
        if len(seen) == k:
            break
    return seen


class QuantileMimicry:
    """Fit class distributions on training rows, then transform rows toward the other class."""

    def __init__(
        self, features: list[str], direction: str = "to_legit", max_unique: int = 10
    ) -> None:
        if direction not in ("to_legit", "to_fraud"):
            raise ValueError("direction must be 'to_legit' or 'to_fraud'")
        self.features = list(features)
        self.direction = direction
        self.max_unique = max_unique
        self._numeric: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._categorical: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def fit(self, train: pd.DataFrame) -> QuantileMimicry:
        fraud = train[train[TARGET] == 1]
        legit = train[train[TARGET] == 0]
        src, dst = (fraud, legit) if self.direction == "to_legit" else (legit, fraud)
        for col in self.features:
            if self._is_categorical(train[col]):
                counts = dst[col].astype(object).value_counts(normalize=True)
                self._categorical[col] = (counts.index.to_numpy(dtype=object), counts.to_numpy())
            else:
                self._numeric[col] = (
                    np.sort(src[col].to_numpy(dtype=float)),
                    np.sort(dst[col].to_numpy(dtype=float)),
                )
        return self

    def _is_categorical(self, col: pd.Series) -> bool:
        return isinstance(col.dtype, pd.CategoricalDtype) or col.nunique() <= self.max_unique

    def apply(
        self, df: pd.DataFrame, alpha: float | Mapping[str, float], rng: np.random.Generator
    ) -> pd.DataFrame:
        """Return a copy of ``df`` with rows moved by strength ``alpha`` in [0, 1].

        ``alpha`` is one strength for every fitted feature, or a mapping ``{column: strength}``;
        with a mapping only the listed columns are changed.
        """
        alphas = (
            dict(alpha)
            if isinstance(alpha, Mapping)
            else {c: float(alpha) for c in [*self._numeric, *self._categorical]}
        )
        if any(not 0.0 <= a <= 1.0 for a in alphas.values()):
            raise ValueError("alpha must be in [0, 1]")
        out = df.copy()
        n = len(out)
        for col, (src_sorted, dst_sorted) in self._numeric.items():
            if col not in alphas:
                continue
            x = out[col].to_numpy(dtype=float)
            lo = np.searchsorted(src_sorted, x, side="left")
            hi = np.searchsorted(src_sorted, x, side="right")
            u = (lo + hi) / (2.0 * len(src_sorted))
            q = np.quantile(dst_sorted, np.clip(u, 0.0, 1.0))
            out[col] = x + alphas[col] * (q - x)
        for col, (values, probs) in self._categorical.items():
            if col not in alphas:
                continue
            replace = rng.random(n) < alphas[col]
            if not replace.any():
                continue
            draws = rng.choice(values, size=int(replace.sum()), p=probs)
            current = out[col]
            if isinstance(current.dtype, pd.CategoricalDtype):
                cats = current.cat.categories
                merged = current.astype(object).to_numpy().copy()
                merged[replace] = draws
                out[col] = pd.Categorical(merged, categories=cats)
            else:
                merged = current.to_numpy().copy()
                merged[replace] = draws.astype(current.dtype)
                out[col] = merged
        return out


class GreedyModelAttack:
    """Model-aware attacker (PLAN.md Phase 6, attacker B): greedy per-row feature substitution.

    The attacker can query the deployed scoring function. For every fraudulent row it repeats up
    to ``k`` times: try replacing each not-yet-changed feature by each candidate legitimate value
    (legitimate quantiles for numeric features, all legitimate levels for categorical-like ones)
    and keep the single substitution that lowers the row's score most; a row stops when no
    substitution lowers its score. At most ``k`` features change per row.
    """

    def __init__(
        self,
        score_fn: Callable[[pd.DataFrame], np.ndarray],
        features: list[str],
        k: int,
        n_quantiles: int = 11,
        max_unique: int = 10,
    ) -> None:
        self.score_fn = score_fn
        self.features = list(features)
        self.k = k
        self.n_quantiles = n_quantiles
        self.max_unique = max_unique
        self._candidates: dict[str, np.ndarray] = {}

    def fit(self, train: pd.DataFrame) -> GreedyModelAttack:
        legit = train[train[TARGET] == 0]
        for col in self.features:
            values = legit[col]
            if isinstance(values.dtype, pd.CategoricalDtype) or values.nunique() <= self.max_unique:
                self._candidates[col] = values.astype(object).dropna().unique()
            else:
                qs = np.linspace(0.0, 1.0, self.n_quantiles)
                self._candidates[col] = np.unique(np.quantile(values.to_numpy(float), qs))
        return self

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return an attacked copy of ``df`` (rows are the fraudulent applications)."""
        out = df.copy().reset_index(drop=True)
        n = len(out)
        used = np.zeros((n, len(self.features)), dtype=bool)
        current = np.asarray(self.score_fn(out), dtype=float)
        for _ in range(self.k):
            best = current.copy()
            best_j = np.full(n, -1)
            best_c = np.full(n, -1)
            for j, col in enumerate(self.features):
                for ci, value in enumerate(self._candidates[col]):
                    trial = out.assign(**{col: self._as_column(out[col], value)})
                    s = np.asarray(self.score_fn(trial), dtype=float)
                    better = (s < best) & ~used[:, j]
                    best = np.where(better, s, best)
                    best_j[better] = j
                    best_c[better] = ci
            changed = best_j >= 0
            if not changed.any():
                break
            for j, col in enumerate(self.features):
                for ci, value in enumerate(self._candidates[col]):
                    rows = np.flatnonzero((best_j == j) & (best_c == ci))
                    if rows.size == 0:
                        continue
                    out[col] = self._set_rows(out[col], rows, value)
                    used[rows, j] = True
            current = best
        return out

    @staticmethod
    def _as_column(column: pd.Series, value) -> pd.Series | object:
        if isinstance(column.dtype, pd.CategoricalDtype):
            return pd.Categorical([value] * len(column), categories=column.cat.categories)
        return value

    @staticmethod
    def _set_rows(column: pd.Series, rows: np.ndarray, value) -> pd.Series:
        if isinstance(column.dtype, pd.CategoricalDtype):
            values = column.astype(object).to_numpy().copy()
            values[rows] = value
            return pd.Categorical(values, categories=column.cat.categories)
        values = column.to_numpy(dtype=float).copy()
        values[rows] = float(value)
        return pd.Series(values, index=column.index)
