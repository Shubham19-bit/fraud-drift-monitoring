"""Kolmogorov-Smirnov detectors: one feature, model scores (BBSD), and Bonferroni over features."""

from __future__ import annotations

import numpy as np
from scipy import special


def ks_to_reference(x: np.ndarray, ref_sorted: np.ndarray) -> float:
    """D = sup |F_window - F_reference| with the reference ECDF held fixed.

    Exact for data with ties: the upward gap uses the right-continuous reference ECDF
    ``F_ref(x)`` and the downward gap its left limit ``F_ref(x-)``. (Using ``F_ref(x)`` for both
    is only valid for continuous data and overstates D by the size of the largest atom, which
    for a feature with a dominant sentinel value gives D near that share for a null window.)
    Costs O(n log n) for a window of size n instead of re-sorting the reference.
    """
    x = np.sort(x)
    n = len(x)
    n_ref = len(ref_sorted)
    f_right = np.searchsorted(ref_sorted, x, side="right") / n_ref
    f_left = np.searchsorted(ref_sorted, x, side="left") / n_ref
    upper = np.arange(1, n + 1) / n
    lower = np.arange(0, n) / n
    return float(max(np.max(upper - f_right), np.max(f_left - lower)))


def neg_log_kolmogorov_p(t: np.ndarray) -> np.ndarray:
    """-log of the asymptotic Kolmogorov p-value at ``t = sqrt(n_eff) * D``, without underflow.

    ``scipy.special.kolmogorov`` underflows to 0 for large ``t``; there the leading term of the
    series, ``p ~ 2 exp(-2 t^2)``, is used (error far below float precision of the result).
    """
    t = np.asarray(t, dtype=float)
    p = special.kolmogorov(t)
    with np.errstate(divide="ignore"):
        direct = -np.log(p)
    asymptotic = 2.0 * t**2 - np.log(2.0)
    return np.where(p > 1e-290, direct, asymptotic)


class KSDetector:
    """KS distance of one feature to the reference. Thresholds come from null windows."""

    def __init__(self, feature: int = 0, name: str | None = None) -> None:
        self.feature = feature
        self.name = name or f"ks_x{feature + 1}"
        self._ref_sorted = np.empty(0)

    def fit(self, ref_X: np.ndarray, ref_scores: np.ndarray, ref_y: np.ndarray | None) -> None:
        self._ref_sorted = np.sort(ref_X[:, self.feature])

    def statistic(self, win_X: np.ndarray, win_scores: np.ndarray) -> float:
        return ks_to_reference(win_X[:, self.feature], self._ref_sorted)


class BBSDKSDetector:
    """Black-box shift detection: KS distance on the model score (Rabanser et al. 2019)."""

    name = "bbsd_ks"

    def __init__(self, name: str | None = None) -> None:
        if name:
            self.name = name
        self._ref_sorted = np.empty(0)

    def fit(self, ref_X: np.ndarray, ref_scores: np.ndarray, ref_y: np.ndarray | None) -> None:
        self._ref_sorted = np.sort(ref_scores)

    def statistic(self, win_X: np.ndarray, win_scores: np.ndarray) -> float:
        return ks_to_reference(win_scores, self._ref_sorted)


class KSBonferroniDetector:
    """-log(min(1, m * p_min)): Bonferroni-corrected smallest asymptotic KS p-value over features.

    Thresholds are calibrated on null windows, not taken from this p-value.
    """

    name = "ks_bonf"

    def __init__(self, name: str | None = None) -> None:
        if name:
            self.name = name
        self._ref_sorted: list[np.ndarray] = []

    def fit(self, ref_X: np.ndarray, ref_scores: np.ndarray, ref_y: np.ndarray | None) -> None:
        self._ref_sorted = [np.sort(ref_X[:, j]) for j in range(ref_X.shape[1])]

    def statistic(self, win_X: np.ndarray, win_scores: np.ndarray) -> float:
        n = len(win_X)
        N = len(self._ref_sorted[0])
        n_eff = n * N / (n + N)
        d = np.array(
            [ks_to_reference(win_X[:, j], ref) for j, ref in enumerate(self._ref_sorted)]
        )
        m = len(self._ref_sorted)
        neg_log_p_min = float(np.max(neg_log_kolmogorov_p(np.sqrt(n_eff) * d)))
        return max(neg_log_p_min - np.log(m), 0.0)  # -log(min(1, m * p_min))
