"""Operational cost of a fraud-control policy (PLAN.md Phase 7a).

For a window of applications:  Cost = sum over missed frauds of L_i  +  c_f * FP
                                      + c_q * max(0, alerts - K)

``L_i`` is the loss of a missed fraud (BAF: ``proposed_credit_limit``, or a constant), ``c_f`` the
friction cost of reviewing/declining a legitimate customer, ``K`` the analyst capacity of the
window and ``c_q`` the backlog penalty per alert above capacity. The cost parameters are
assumptions of the study, swept in the experiment rather than fixed to one value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CostModel:
    """Cost parameters of one window: friction ``c_f``, backlog ``c_q``, capacity ``K``."""

    c_f: float
    c_q: float
    capacity: int

    @classmethod
    def from_ratios(
        cls,
        mean_loss: float,
        cf_over_lbar: float,
        cq_over_cf: float,
        capacity_frac: float,
        n_rows: int,
    ) -> CostModel:
        """``c_f = cf_over_lbar * mean_loss``, ``c_q = cq_over_cf * c_f``, ``K = frac * rows``."""
        c_f = cf_over_lbar * mean_loss
        return cls(c_f, cq_over_cf * c_f, int(round(capacity_frac * n_rows)))


def cost_breakdown(
    y: np.ndarray, alert: np.ndarray, loss: np.ndarray, model: CostModel
) -> dict[str, float]:
    """Cost components for boolean ``alert`` decisions. ``loss`` is per row (used for frauds)."""
    y = np.asarray(y)
    alert = np.asarray(alert, dtype=bool)
    missed = (y == 1) & ~alert
    n_alerts = int(alert.sum())
    fp = int(((y == 0) & alert).sum())
    out = {
        "fn_loss": float(np.sum(np.asarray(loss)[missed])),
        "fp_cost": model.c_f * fp,
        "backlog_cost": model.c_q * max(0, n_alerts - model.capacity),
        "n_alerts": n_alerts,
        "n_fp": fp,
        "n_fn": int(missed.sum()),
    }
    out["total"] = out["fn_loss"] + out["fp_cost"] + out["backlog_cost"]
    return out


def cost_at_threshold(
    y: np.ndarray, scores: np.ndarray, loss: np.ndarray, threshold: float, model: CostModel
) -> dict[str, float]:
    """Cost when every row with ``score >= threshold`` raises an alert."""
    return cost_breakdown(y, np.asarray(scores) >= threshold, loss, model)


def optimal_threshold(
    y: np.ndarray, scores: np.ndarray, loss: np.ndarray, model: CostModel
) -> tuple[float, float]:
    """Alert threshold minimising the window cost; returns ``(threshold, cost)``.

    Exact over all cut points between distinct scores (alert when ``score >= threshold``). The
    threshold is ``inf`` (no alerts) when alerting nothing is cheapest.
    """
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    loss = np.asarray(loss, dtype=float)
    order = np.argsort(-scores, kind="stable")
    s, yy, ll = scores[order], y[order], loss[order]
    n = len(s)
    caught_loss = np.concatenate([[0.0], np.cumsum(np.where(yy == 1, ll, 0.0))])
    frauds = np.concatenate([[0], np.cumsum(yy == 1)])
    a = np.arange(n + 1)  # number of alerts
    total_fraud_loss = caught_loss[-1]
    cost = (
        (total_fraud_loss - caught_loss)
        + model.c_f * (a - frauds)
        + model.c_q * np.maximum(0, a - model.capacity)
    )
    # a cut after position a is only valid between distinct scores (or at the ends)
    valid = np.ones(n + 1, dtype=bool)
    valid[1:n] = s[:-1] > s[1:]
    cost = np.where(valid, cost, np.inf)
    best = int(np.argmin(cost))
    threshold = float("inf") if best == 0 else float(s[best - 1])
    return threshold, float(cost[best])


def fraud_loss(
    proposed_credit_limit: np.ndarray, mode: str, constant: float | None = None
) -> np.ndarray:
    """Per-row loss of a missed fraud: ``limit`` = credit limit, ``constant`` = a fixed value."""
    limit = np.asarray(proposed_credit_limit, dtype=float)
    if mode == "limit":
        return limit
    if mode == "constant":
        value = float(np.mean(limit)) if constant is None else float(constant)
        return np.full(len(limit), value)
    raise ValueError("loss mode must be 'limit' or 'constant'")
