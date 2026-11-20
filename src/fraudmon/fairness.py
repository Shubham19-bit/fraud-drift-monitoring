"""Group-fairness summaries for BAF (protected attribute: customer age >= 50, PLAN.md Phase 7b)."""

from __future__ import annotations

import numpy as np

from fraudmon.metrics import group_rates


def fairness_row(
    y: np.ndarray, scores: np.ndarray, group: np.ndarray, threshold: float
) -> dict[str, float]:
    """FPR and recall per group at ``threshold`` plus the predictive-equality summaries.

    Group 1 is customers aged >= 50. ``fpr_ratio`` = FPR(age < 50) / FPR(age >= 50), the BAF paper's
    predictive-equality ratio oriented so that values below 1 mean older customers are flagged
    more often. ``fpr_gap`` = FPR(>= 50) - FPR(< 50) and ``recall_gap`` likewise (positive = the
    older group is treated worse on FPR / better on recall).
    """
    rates = group_rates(np.asarray(y), np.asarray(scores), np.asarray(group), threshold)
    rates["fpr_gap"] = rates["fpr_g1"] - rates["fpr_g0"]
    rates["recall_gap"] = rates["recall_g1"] - rates["recall_g0"]
    return rates


def gap_change(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    """Change in the FPR gap and ratio from ``before`` to ``after`` (rows from ``fairness_row``).

    ``fpr_gap_change < 0`` means the absolute FPR gap narrowed; ``fpr_ratio_change > 0`` means the
    ratio moved toward parity (1).
    """
    return {
        "fpr_gap_change": abs(after["fpr_gap"]) - abs(before["fpr_gap"]),
        "fpr_ratio_change": after["fpr_ratio"] - before["fpr_ratio"]
        if np.isfinite(after["fpr_ratio"]) and np.isfinite(before["fpr_ratio"])
        else float("nan"),
    }
