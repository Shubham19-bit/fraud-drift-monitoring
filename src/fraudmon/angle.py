"""Efficiency of a fixed weight vector against a given shift of the score-bin proportions.

For a statistic ``T = sum_b w_b (q_b - p_b)`` on ``K`` score bins with reference proportions ``p``,
a window shifted by ``delta = q - p`` (``sum delta = 0``) has signal ``sum_b w_b delta_b`` and noise
SD ``sigma_w / sqrt(n)`` with ``sigma_w^2 = sum w^2 p - (sum w p)^2``. By Cauchy-Schwarz the best
weights for that shift are ``w* proportional to delta / p`` with ``SNR^2 = n * sum delta^2 / p``, so

    cos(theta) = sum_b w_b delta_b / (sigma_w * sqrt(sum_b delta_b^2 / p_b))

lies in [-1, 1] and ``cos^2(theta)`` is the efficiency of ``w`` against ``delta`` (docs/theory.md
section 7; Section IV of the paper). FWDT alarms on ``-z``, so the *alarm* cosine is
``-cos(theta)``: positive when the shift moves the statistic in the direction that raises an alarm.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def bin_proportions(scores: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Unsmoothed share of ``scores`` in each of the ``len(edges) + 1`` bins."""
    counts = np.bincount(np.searchsorted(edges, scores), minlength=len(edges) + 1)
    return counts / counts.sum()


def shift_efficiency(
    w: np.ndarray, p: np.ndarray, delta: np.ndarray, alpha: float = 0.05, power: float = 0.8
) -> dict[str, float]:
    """Signal, angle and predicted window size of weights ``w`` against the shift ``delta``.

    Returns ``cos_alarm`` (cosine in the alarm direction), ``cos2`` (efficiency ``cos^2``),
    ``snr_unit`` (alarm-direction signal-to-noise ratio per sqrt(n): the z-score is
    ``snr_unit * sqrt(n)``), ``delta_norm`` (``sqrt(sum delta^2 / p)``, the size of the shift) and
    ``n_pred`` (window size at which a one-sided level-``alpha`` z-test reaches ``power``, assuming
    a N(0, 1) null; ``inf`` when the shift points away from the alarm direction).
    """
    w, p, delta = (np.asarray(a, dtype=float) for a in (w, p, delta))
    signal = float(np.sum(w * delta))
    sigma = float(np.sqrt(np.sum(w**2 * p) - np.sum(w * p) ** 2))
    dstar = float(np.sqrt(np.sum(delta**2 / p)))
    if sigma == 0.0 or dstar == 0.0:
        return {"cos_alarm": 0.0, "cos2": 0.0, "snr_unit": 0.0, "delta_norm": dstar,
                "n_pred": float("inf")}
    cos_alarm = -signal / (sigma * dstar)
    snr = -signal / sigma
    z = stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)
    return {
        "cos_alarm": float(cos_alarm),
        "cos2": float(cos_alarm**2),
        "snr_unit": float(snr),
        "delta_norm": dstar,
        "n_pred": float((z / snr) ** 2) if snr > 0 else float("inf"),
    }
