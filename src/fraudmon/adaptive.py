"""Monitor-aware attacker (PLAN.md Phase 6, attacker A).

Threat model: the attacker controls fraudulent applications, knows which input features the
bank monitors with PSI/KS (the *monitored set*), knows the window size and prevalence the monitor
uses, and may change at most ``k`` features per application.

Strategy (greedy over features sorted by model importance): an *unmonitored* feature is moved all
the way toward legitimate behaviour (strength 1). A *monitored* feature is moved by the largest
strength ``alpha_j`` whose per-feature PSI, averaged over probe windows, stays below ``safety``
times the alarm threshold of the max-PSI monitor, so that no single feature trips it. The first
``k`` features with a usable strength (``alpha_j >= min_alpha``) are attacked.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fraudmon.attacks import QuantileMimicry
from fraudmon.data import baf
from fraudmon.detectors.psi import PSIDetector
from fraudmon.streams import Pool, assemble, draw_window, sample_window


def choose_monitored(
    columns: list[str], coverage: float, rng: np.random.Generator
) -> set[str]:
    """Random subset of ``columns`` covering the fraction ``coverage`` (at least one column)."""
    if not 0.0 < coverage <= 1.0:
        raise ValueError("coverage must be in (0, 1]")
    n = max(1, int(round(coverage * len(columns))))
    return set(rng.choice(columns, size=n, replace=False).tolist())


@dataclass
class Bands:
    """Result of the band search for one monitored set."""

    alphas: dict[str, float]  # strength per examined feature, in importance order
    threshold: float  # alarm threshold of the max-PSI monitor at the design point
    monitored: set[str]
    min_alpha: float = 0.05
    order: list[str] = field(default_factory=list)

    def selected(self, k: int) -> dict[str, float]:
        """The first ``k`` features (importance order) with a usable strength."""
        chosen = {c: a for c, a in self.alphas.items() if a >= self.min_alpha}
        return dict(list(chosen.items())[:k])


def fit_bands(
    *,
    pre: baf.BAFPreprocessor,
    train: pd.DataFrame,
    calib_df: pd.DataFrame,
    ref_pool: Pool,
    calib_pool: Pool,
    order: list[str],
    monitored: set[str],
    max_k: int,
    pi: float,
    n: int,
    rng: np.random.Generator,
    safety: float = 0.8,
    ref_n: int = 100_000,
    null_windows: int = 100,
    probe_windows: int = 20,
    bisection_steps: int = 8,
    min_alpha: float = 0.05,
) -> Bands:
    """Search the per-feature strengths for a design point ``(pi, n)``.

    ``order`` lists base column names by importance. Only the first ``max_k`` usable features
    are evaluated (later ones cannot be selected). All data are from months 0-5.
    """
    _, names = pre.monitoring_matrix(calib_df.head(1))
    X_ref, s_ref, y_ref = sample_window(ref_pool, ref_n, pi, rng)

    psi_max = PSIDetector(None)
    psi_max.fit(X_ref, s_ref, y_ref)
    sizes = (len(calib_pool.s_fraud), len(calib_pool.s_legit))
    null_draws = [draw_window(*sizes, n, pi, rng) for _ in range(null_windows)]
    null_stats = [psi_max.statistic(assemble(calib_pool, d)[0], None) for d in null_draws]
    threshold = float(np.quantile(null_stats, 0.95))

    fraud_df = calib_df[calib_df[baf.TARGET] == 1]
    mimic = QuantileMimicry(order).fit(train)
    probe_draws = [draw_window(*sizes, n, pi, rng) for _ in range(probe_windows)]
    attack_seed = int(rng.integers(0, 2**31 - 1))

    def probe(col: str, alpha: float, detector: PSIDetector) -> float:
        moved = mimic.apply(fraud_df, {col: alpha}, np.random.default_rng(attack_seed))
        X_moved, _ = pre.monitoring_matrix(moved)
        pool = calib_pool.replace(X_fraud=X_moved)
        return float(np.mean([detector.statistic(assemble(pool, d)[0], None) for d in probe_draws]))

    budget = safety * threshold
    alphas: dict[str, float] = {}
    for col in order:
        if col not in monitored:
            alphas[col] = 1.0
        else:
            detector = PSIDetector(names.index(col))
            detector.fit(X_ref, s_ref, y_ref)
            if probe(col, 1.0, detector) <= budget:
                alphas[col] = 1.0
            elif probe(col, 0.0, detector) > budget:
                alphas[col] = 0.0  # noise alone is already at the threshold: leave it unchanged
            else:
                lo, hi = 0.0, 1.0
                for _ in range(bisection_steps):
                    mid = (lo + hi) / 2.0
                    lo, hi = (mid, hi) if probe(col, mid, detector) <= budget else (lo, mid)
                alphas[col] = lo
        if sum(a >= min_alpha for a in alphas.values()) >= max_k:
            break
    return Bands(alphas, threshold, set(monitored), min_alpha, list(order))


def apply_monitor_aware(
    fraud_df: pd.DataFrame,
    train: pd.DataFrame,
    bands: Bands,
    k: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Attack ``fraud_df`` with the first ``k`` usable features; returns ``(frame, strengths)``."""
    chosen = bands.selected(k)
    if not chosen:
        return fraud_df.copy(), {}
    mimic = QuantileMimicry(list(chosen)).fit(train)
    return mimic.apply(fraud_df, chosen, rng), chosen
