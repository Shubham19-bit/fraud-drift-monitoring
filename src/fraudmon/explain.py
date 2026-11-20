"""Stability of TreeSHAP explanations (PLAN.md Phase 7c; reviewer 1's SHAP-instability point).

Attributions are LightGBM's exact TreeSHAP values (``predict(..., pred_contrib=True)``), so no
extra package is needed. Three kinds of instability are measured:

* across bootstrap retrains: overlap (Jaccard) of the top-k features and Kendall's tau of the
  global feature rankings (mean absolute SHAP) between every pair of retrains;
* under small input perturbations: numeric features move to the training value at quantile rank
  ``u +/- delta``; per row, how much the attribution vector changes.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from fraudmon.models import FittedModel


def shap_values(model: FittedModel, df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """TreeSHAP attributions ``(n_rows, n_features)`` in log-odds, and the feature names.

    The expected-value column LightGBM appends is dropped; rows sum to ``score - base value``.
    """
    X = model.pre.transform_tree(df)
    contrib = model.estimator.predict(X, pred_contrib=True)
    return np.asarray(contrib)[:, :-1], list(model.estimator.booster_.feature_name())


def global_importance(phi: np.ndarray) -> np.ndarray:
    """Mean absolute attribution per feature."""
    return np.mean(np.abs(phi), axis=0)


def topk_set(importance: np.ndarray, k: int) -> set[int]:
    """Indices of the ``k`` most important features (ties broken by index)."""
    return set(np.argsort(-importance, kind="stable")[:k].tolist())


def jaccard(a: set[int], b: set[int]) -> float:
    return len(a & b) / len(a | b) if (a | b) else 1.0


def pairwise_stability(importances: list[np.ndarray], k: int = 10) -> dict[str, float]:
    """Top-``k`` Jaccard and Kendall tau of global rankings over all pairs of retrains."""
    if len(importances) < 2:
        raise ValueError("need at least two retrains to measure stability")
    jac, tau = [], []
    for a, b in combinations(importances, 2):
        jac.append(jaccard(topk_set(a, k), topk_set(b, k)))
        tau.append(float(stats.kendalltau(a, b).statistic))
    return {
        "jaccard_topk_mean": float(np.mean(jac)),
        "jaccard_topk_sd": float(np.std(jac, ddof=1)) if len(jac) > 1 else 0.0,
        "kendall_tau_mean": float(np.mean(tau)),
        "kendall_tau_sd": float(np.std(tau, ddof=1)) if len(tau) > 1 else 0.0,
        "n_pairs": len(jac),
    }


def quantile_shift(
    df: pd.DataFrame, reference: pd.DataFrame, columns: list[str], delta: float
) -> pd.DataFrame:
    """Move each numeric ``column`` of ``df`` to the reference value at rank ``u + delta``.

    ``u`` is the value's own rank in the reference distribution (mid-rank for ties) and the new
    rank is clipped to [0, 1]; a perturbation of ``delta = 0.01`` is a 1%-quantile move.
    """
    out = df.copy()
    for col in columns:
        ref_sorted = np.sort(reference[col].to_numpy(dtype=float))
        x = out[col].to_numpy(dtype=float)
        lo = np.searchsorted(ref_sorted, x, side="left")
        hi = np.searchsorted(ref_sorted, x, side="right")
        u = (lo + hi) / (2.0 * len(ref_sorted))
        out[col] = np.quantile(ref_sorted, np.clip(u + delta, 0.0, 1.0))
    return out


def attribution_change(phi_a: np.ndarray, phi_b: np.ndarray, k: int = 5) -> dict[str, float]:
    """Per-row change between two attribution matrices, averaged over rows.

    * ``rel_l1``: ``||b - a||_1 / ||a||_1`` (rows with zero attribution are skipped);
    * ``topk_jaccard``: overlap of each row's top-``k`` features by absolute attribution;
    * ``top1_changed``: share of rows whose most important feature changes.
    """
    num = np.abs(phi_b - phi_a).sum(axis=1)
    den = np.abs(phi_a).sum(axis=1)
    ok = den > 0
    top_a = np.argsort(-np.abs(phi_a), axis=1, kind="stable")[:, :k]
    top_b = np.argsort(-np.abs(phi_b), axis=1, kind="stable")[:, :k]
    jac = [jaccard(set(a.tolist()), set(b.tolist())) for a, b in zip(top_a, top_b, strict=True)]
    return {
        "rel_l1": float(np.mean(num[ok] / den[ok])),
        "topk_jaccard": float(np.mean(jac)),
        "top1_changed": float(np.mean(top_a[:, 0] != top_b[:, 0])),
    }
