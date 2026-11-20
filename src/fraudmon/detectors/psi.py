"""Population Stability Index detectors (decile bins of the reference)."""

from __future__ import annotations

import numpy as np


def psi(p: np.ndarray, q: np.ndarray) -> float:
    """PSI between reference proportions ``p`` and window proportions ``q`` (both > 0)."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    return float(np.sum((q - p) * np.log(q / p)))


def quantile_edges(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Interior bin edges at the reference quantiles k/n_bins (duplicates collapsed)."""
    edges = np.quantile(x, np.arange(1, n_bins) / n_bins)
    return np.unique(edges)


def bin_counts(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Counts of ``x`` in the ``len(edges) + 1`` bins defined by ``edges``."""
    return np.bincount(np.searchsorted(edges, x), minlength=len(edges) + 1)


def smoothed_proportions(counts: np.ndarray, pseudocount: float) -> np.ndarray:
    """Proportions with ``pseudocount`` added to every bin (avoids log(0))."""
    return (counts + pseudocount) / (counts.sum() + pseudocount * len(counts))


class PSIDetector:
    """PSI of one feature, or the maximum PSI over all features (``feature=None``)."""

    def __init__(
        self,
        feature: int | None = None,
        n_bins: int = 10,
        pseudocount: float = 0.5,
        name: str | None = None,
    ) -> None:
        self.feature = feature
        self.n_bins = n_bins
        self.pseudocount = pseudocount
        self.name = name or (f"psi_x{feature + 1}" if feature is not None else "psi_max")
        self._edges: dict[int, np.ndarray] = {}
        self._ref_prop: dict[int, np.ndarray] = {}

    def _features(self, X: np.ndarray) -> list[int]:
        return [self.feature] if self.feature is not None else list(range(X.shape[1]))

    def fit(self, ref_X: np.ndarray, ref_scores: np.ndarray, ref_y: np.ndarray | None) -> None:
        for j in self._features(ref_X):
            edges = quantile_edges(ref_X[:, j], self.n_bins)
            self._edges[j] = edges
            counts = bin_counts(ref_X[:, j], edges)
            self._ref_prop[j] = smoothed_proportions(counts, self.pseudocount)

    def statistic(self, win_X: np.ndarray, win_scores: np.ndarray) -> float:
        values = []
        for j in self._features(win_X):
            counts = bin_counts(win_X[:, j], self._edges[j])
            q = smoothed_proportions(counts, self.pseudocount)
            values.append(psi(self._ref_prop[j], q))
        return max(values)
