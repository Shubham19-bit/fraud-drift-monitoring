"""Fraud-Weighted Drift Test (FWDT), PLAN.md Phase 4c and docs/theory.md section 7.

Both variants work on K quantile bins of the model score. With reference class-conditional bin
proportions ``f0`` (legitimate) and ``f1`` (fraud) and prevalence ``pi``, the mixture is
``p = (1 - pi) f0 + pi f1`` and the weights are ``w_b = (f1_b - f0_b) / p_b`` scaled so that
``sum_b w_b^2 p_b = 1``. They point in the direction "fraud mass moves toward legitimate-looking
scores", and the statistic is ``T = sum_b w_b (q_b - p_b)`` for window proportions ``q``.

* :class:`FWDTStatic` needs no labels at detection time;
  ``Var(T) = (1/n)[sum w^2 p - (sum w p)^2]``.
* :class:`FWDTDelayed` replaces ``f0`` and ``pi`` by estimates from an earlier window whose labels
  have arrived, so benign legitimate-customer shift is absorbed, and adds the estimation
  variance of those quantities (derivation: theory.md 7b).

``statistic`` returns the one-sided score ``-z`` (mimicry lowers fraud scores, so larger = more
drift) or ``|z|`` with ``sided="two"``. ``z`` is exposed separately for z-calibration checks.
"""

from __future__ import annotations

import numpy as np


def _proportions(scores: np.ndarray, edges: np.ndarray, pseudocount: float) -> np.ndarray:
    counts = np.bincount(np.searchsorted(edges, scores), minlength=len(edges) + 1)
    return (counts + pseudocount) / (counts.sum() + pseudocount * len(counts))


def _weights(f0: np.ndarray, f1: np.ndarray, p: np.ndarray) -> np.ndarray:
    w = (f1 - f0) / p
    return w / np.sqrt(np.sum(w**2 * p))


def _score(z: float, sided: str) -> float:
    return abs(z) if sided == "two" else -z


class FWDTStatic:
    """Label-free FWDT using reference weights (labels are needed only to fit the reference)."""

    def __init__(
        self,
        n_bins: int = 20,
        pseudocount: float = 0.5,
        sided: str = "one",
        name: str | None = None,
    ) -> None:
        if sided not in ("one", "two"):
            raise ValueError("sided must be 'one' or 'two'")
        self.n_bins = n_bins
        self.pseudocount = pseudocount
        self.sided = sided
        self.name = name or ("fwdt_static" if sided == "one" else "fwdt_static_2s")

    def fit(self, ref_X: np.ndarray, ref_scores: np.ndarray, ref_y: np.ndarray | None) -> None:
        if ref_y is None:
            raise ValueError("FWDT needs reference labels to estimate f0, f1 and the prevalence")
        edges = np.unique(np.quantile(ref_scores, np.arange(1, self.n_bins) / self.n_bins))
        f0 = _proportions(ref_scores[ref_y == 0], edges, self.pseudocount)
        f1 = _proportions(ref_scores[ref_y == 1], edges, self.pseudocount)
        self.set_reference(edges, f0, f1, float(np.mean(ref_y)))

    def set_reference(
        self, edges: np.ndarray, f0: np.ndarray, f1: np.ndarray, pi: float
    ) -> None:
        """Set the reference directly (used by tests that know the exact distribution)."""
        self.edges, self.f0, self.f1, self.pi = edges, f0, f1, pi
        self.p = (1 - pi) * f0 + pi * f1
        self.w = _weights(f0, f1, self.p)
        self.var_unit = float(np.sum(self.w**2 * self.p) - np.sum(self.w * self.p) ** 2)

    def z(self, win_scores: np.ndarray) -> float:
        """Standardized statistic; ~ N(0, 1) when the window comes from the reference."""
        n = len(win_scores)
        q = np.bincount(np.searchsorted(self.edges, win_scores), minlength=len(self.p)) / n
        t = float(np.sum(self.w * (q - self.p)))
        return t / np.sqrt(self.var_unit / n)

    def statistic(self, win_X: np.ndarray, win_scores: np.ndarray) -> float:
        return _score(self.z(win_scores), self.sided)


class FWDTDelayed(FWDTStatic):
    """FWDT with the legitimate distribution and prevalence re-estimated from labelled traffic.

    Call :meth:`update_labels` with an earlier window whose labels have arrived (scores and
    verified labels) before :meth:`statistic`. If the labelled window is itself drawn after a
    benign legitimate-customer shift, ``f0`` already reflects it and the test does not alarm;
    a change in the fraud distribution relative to the reference ``f1`` still does.
    """

    def __init__(
        self,
        n_bins: int = 20,
        pseudocount: float = 0.5,
        sided: str = "one",
        name: str | None = None,
    ) -> None:
        super().__init__(n_bins, pseudocount, sided, name or f"fwdt_delayed_{sided}")
        if name is None and sided == "one":
            self.name = "fwdt_delayed"
        self._recent: tuple[np.ndarray, float, int, int] | None = None
        self.n_ref_fraud = 0

    def fit(self, ref_X: np.ndarray, ref_scores: np.ndarray, ref_y: np.ndarray | None) -> None:
        super().fit(ref_X, ref_scores, ref_y)
        self.n_ref_fraud = int(np.sum(ref_y == 1))

    def update_labels(self, scores: np.ndarray, y: np.ndarray) -> None:
        f0_recent = _proportions(scores[y == 0], self.edges, self.pseudocount)
        self._recent = (f0_recent, float(np.mean(y)), int(np.sum(y == 0)), len(y))

    def z(self, win_scores: np.ndarray) -> float:
        if self._recent is None:
            raise RuntimeError("call update_labels() with a labelled window first")
        f0r, pi_hat, m0, m = self._recent
        n = len(win_scores)
        p = (1 - pi_hat) * f0r + pi_hat * self.f1
        w = _weights(f0r, self.f1, p)
        q = np.bincount(np.searchsorted(self.edges, win_scores), minlength=len(p)) / n
        t = float(np.sum(w * (q - p)))

        var_win = (np.sum(w**2 * p) - np.sum(w * p) ** 2) / n
        v0 = np.sum(w**2 * f0r) - np.sum(w * f0r) ** 2
        v1 = np.sum(w**2 * self.f1) - np.sum(w * self.f1) ** 2
        slope_pi = np.sum(w * (self.f1 - f0r))
        var_est = (
            (1 - pi_hat) ** 2 * v0 / max(m0, 1)
            + pi_hat**2 * v1 / max(self.n_ref_fraud, 1)
            + slope_pi**2 * pi_hat * (1 - pi_hat) / max(m, 1)
        )
        return t / np.sqrt(var_win + var_est)

    def statistic(self, win_X: np.ndarray, win_scores: np.ndarray) -> float:
        return _score(self.z(win_scores), self.sided)
