"""Detector interface shared by every drift monitor.

Detectors only produce a statistic (larger means more drift). They never set thresholds:
the monitoring experiment calibrates every detector to the same false-alarm rate on null
windows, so detectors are compared at equal false-alarm rate.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Detector(Protocol):
    """A drift detector fit on a reference sample and evaluated on windows."""

    name: str

    def fit(
        self,
        ref_X: np.ndarray,
        ref_scores: np.ndarray,
        ref_y: np.ndarray | None,
    ) -> None:
        """Learn reference quantities (bins, weights, kernels) from the reference sample.

        ``ref_y`` holds reference labels, or ``None`` for label-free detectors.
        """
        ...

    def statistic(self, win_X: np.ndarray, win_scores: np.ndarray) -> float:
        """Drift statistic of a window against the reference; larger = more drift."""
        ...


@runtime_checkable
class LabelAwareDetector(Detector, Protocol):
    """A detector that also uses outcomes (labels) that have arrived after a delay.

    The monitoring harness decides *which* traffic has verified labels at detection time (the
    label delay) and passes it with ``update_labels`` before calling ``statistic``:

    * ``FWDTDelayed`` receives an earlier window whose labels have arrived (its legitimate
      rows re-estimate the legitimate score distribution);
    * ``LabelledRecallDetector`` receives the window under test once its labels arrive.
    """

    def update_labels(self, scores: np.ndarray, y: np.ndarray) -> None:
        """Provide model scores and verified labels of labelled traffic."""
        ...
