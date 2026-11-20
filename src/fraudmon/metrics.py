"""Fraud-detection metrics at fixed false-positive-rate operating points, plus bootstrap CIs."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import average_precision_score


def threshold_at_fpr(y: np.ndarray, scores: np.ndarray, fpr: float) -> float:
    """Score threshold with the given FPR on the legitimate rows (alert when score >= thr)."""
    if not 0.0 < fpr < 1.0:
        raise ValueError("fpr must be in (0, 1)")
    negatives = scores[np.asarray(y) == 0]
    if negatives.size == 0:
        raise ValueError("need legitimate rows to set an FPR threshold")
    return float(np.quantile(negatives, 1.0 - fpr))


def recall_at_threshold(y: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    positives = scores[np.asarray(y) == 1]
    return float(np.mean(positives >= threshold)) if positives.size else float("nan")


def fpr_at_threshold(y: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    negatives = scores[np.asarray(y) == 0]
    return float(np.mean(negatives >= threshold)) if negatives.size else float("nan")


def recall_at_fpr(y: np.ndarray, scores: np.ndarray, fpr: float) -> float:
    """Recall at the threshold that gives ``fpr`` on the same data (oracle operating point)."""
    return recall_at_threshold(y, scores, threshold_at_fpr(y, scores, fpr))


def average_precision(y: np.ndarray, scores: np.ndarray) -> float:
    return float(average_precision_score(y, scores))


def group_rates(
    y: np.ndarray, scores: np.ndarray, group: np.ndarray, threshold: float
) -> dict[str, float]:
    """FPR and recall per group at a fixed threshold, and the FPR ratio ``group 0 / group 1``.

    For BAF, group 1 = customers aged >= 50, so ``fpr_ratio`` is (age < 50) / (age >= 50)
    and values above 1 mean younger customers are flagged more often.
    """
    out: dict[str, float] = {}
    for g in (0, 1):
        mask = np.asarray(group) == g
        out[f"fpr_g{g}"] = fpr_at_threshold(y[mask], scores[mask], threshold)
        out[f"recall_g{g}"] = recall_at_threshold(y[mask], scores[mask], threshold)
    out["fpr_ratio"] = (
        out["fpr_g0"] / out["fpr_g1"] if out["fpr_g1"] > 0 else float("nan")
    )
    return out


def bootstrap_ci(
    stat: Callable[..., float],
    *arrays: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI of ``stat(*arrays)`` resampling rows jointly with replacement."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    values = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        values[b] = stat(*(a[idx] for a in arrays))
    lo, hi = np.nanquantile(values, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def mean_sd(values: np.ndarray) -> tuple[float, float]:
    """Mean and sample SD (ddof=1; SD is 0 for a single value)."""
    values = np.asarray(values, dtype=float)
    return float(np.mean(values)), float(np.std(values, ddof=1)) if values.size > 1 else 0.0
