"""Alert-rate monitor: two-sided binomial z-test on the share of scores above a threshold."""

from __future__ import annotations

import numpy as np


class AlertRateDetector:
    """|z| of the window alert rate against the reference alert rate.

    The alert threshold is the ``1 - fpr`` quantile of the legitimate reference scores (the
    operating point of the deployed model); it needs reference labels.
    """

    name = "alert_rate"

    def __init__(self, fpr: float = 0.05, name: str | None = None) -> None:
        if not 0.0 < fpr < 1.0:
            raise ValueError("fpr must be in (0, 1)")
        self.fpr = fpr
        if name:
            self.name = name
        self.threshold = float("nan")
        self.rate = float("nan")

    def fit(self, ref_X: np.ndarray, ref_scores: np.ndarray, ref_y: np.ndarray | None) -> None:
        if ref_y is None:
            raise ValueError("AlertRateDetector needs reference labels to set its threshold")
        self.threshold = float(np.quantile(ref_scores[ref_y == 0], 1.0 - self.fpr))
        self.rate = float(np.mean(ref_scores >= self.threshold))
        if not 0.0 < self.rate < 1.0:
            raise ValueError("reference alert rate must be strictly between 0 and 1")

    def statistic(self, win_X: np.ndarray, win_scores: np.ndarray) -> float:
        n = len(win_scores)
        observed = float(np.mean(win_scores >= self.threshold))
        return abs(observed - self.rate) / np.sqrt(self.rate * (1.0 - self.rate) / n)
