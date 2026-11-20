"""Kernel two-sample statistic (MMD^2, RBF kernel, median heuristic) in plain numpy."""

from __future__ import annotations

import numpy as np


def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.maximum(
        (a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2.0 * a @ b.T, 0.0
    )


class MMDDetector:
    """Unbiased MMD^2 between a standardized window subsample and a reference subsample.

    Features are standardized with the reference mean/SD. The RBF kernel is
    ``exp(-d^2 / m)`` with ``m`` the median squared pairwise distance within the reference
    subsample. Window and reference are each capped at ``max_samples`` rows; the subsample draw
    uses a generator seeded once, so a detector instance is deterministic given its call order.
    """

    name = "mmd"

    def __init__(self, max_samples: int = 2000, seed: int = 0, name: str | None = None) -> None:
        self.max_samples = max_samples
        self.seed = seed
        if name:
            self.name = name

    def fit(self, ref_X: np.ndarray, ref_scores: np.ndarray, ref_y: np.ndarray | None) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._mean = ref_X.mean(axis=0)
        self._sd = np.where(ref_X.std(axis=0) > 0, ref_X.std(axis=0), 1.0)
        idx = self._rng.choice(len(ref_X), min(self.max_samples, len(ref_X)), replace=False)
        self._ref = (ref_X[idx] - self._mean) / self._sd
        d2 = _sq_dists(self._ref, self._ref)
        self._scale = float(np.median(d2[np.triu_indices_from(d2, k=1)])) or 1.0
        self._kxx = np.exp(-d2 / self._scale)
        m = len(self._ref)
        self._kxx_mean = (self._kxx.sum() - np.trace(self._kxx)) / (m * (m - 1))

    def statistic(self, win_X: np.ndarray, win_scores: np.ndarray) -> float:
        n = min(self.max_samples, len(win_X))
        idx = self._rng.choice(len(win_X), n, replace=False)
        y = (win_X[idx] - self._mean) / self._sd
        kyy = np.exp(-_sq_dists(y, y) / self._scale)
        kxy = np.exp(-_sq_dists(self._ref, y) / self._scale)
        kyy_mean = (kyy.sum() - np.trace(kyy)) / (n * (n - 1))
        return float(self._kxx_mean + kyy_mean - 2.0 * kxy.mean())
