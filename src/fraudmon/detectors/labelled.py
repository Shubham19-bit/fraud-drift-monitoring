"""Delayed-label performance monitor: one-sided z-test for a drop in recall."""

from __future__ import annotations

import numpy as np


class LabelledRecallDetector:
    """z-score of the recall drop at the alert threshold once the window's labels arrive.

    The alert threshold is the ``1 - fpr`` quantile of legitimate reference scores. The harness
    calls :meth:`update_labels` with the window under test and its (late) labels, which models
    the label delay ``d``; ``statistic`` then ignores the unlabelled arguments. With no frauds in
    the labelled window the statistic is 0 (no evidence).
    """

    name = "labelled"
    window_labels = True  # labels belong to the window under test (not an earlier window)

    def __init__(self, fpr: float = 0.05, name: str | None = None) -> None:
        self.fpr = fpr
        if name:
            self.name = name
        self._labelled: tuple[np.ndarray, np.ndarray] | None = None

    def fit(self, ref_X: np.ndarray, ref_scores: np.ndarray, ref_y: np.ndarray | None) -> None:
        if ref_y is None:
            raise ValueError("LabelledRecallDetector needs reference labels")
        self.threshold = float(np.quantile(ref_scores[ref_y == 0], 1.0 - self.fpr))
        self.recall = float(np.mean(ref_scores[ref_y == 1] >= self.threshold))

    def update_labels(self, scores: np.ndarray, y: np.ndarray) -> None:
        self._labelled = (np.asarray(scores), np.asarray(y))

    def statistic(self, win_X: np.ndarray, win_scores: np.ndarray) -> float:
        if self._labelled is None:
            raise RuntimeError("call update_labels() with the labelled window first")
        scores, y = self._labelled
        fraud_scores = scores[y == 1]
        if fraud_scores.size == 0:
            return 0.0
        r = float(np.clip(self.recall, 1e-3, 1 - 1e-3))
        observed = float(np.mean(fraud_scores >= self.threshold))
        return (r - observed) / np.sqrt(r * (1 - r) / fraud_scores.size)
