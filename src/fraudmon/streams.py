"""Window sampler with controlled fraud prevalence.

A :class:`Pool` holds fraud and legitimate rows separately, so a window of size ``n`` at
prevalence ``pi`` is built by drawing the fraud count from Binomial(n, pi) and sampling each class
with replacement. Keeping the classes apart also lets a scenario transform only the fraud rows
(mimicry) or only the legitimate rows (benign shift) once, instead of per window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Pool:
    """Feature matrices and scores for the fraud and legitimate rows of one data source."""

    X_fraud: np.ndarray
    s_fraud: np.ndarray
    X_legit: np.ndarray
    s_legit: np.ndarray

    def replace(self, **parts: np.ndarray) -> Pool:
        """Copy with some parts swapped (e.g. transformed fraud rows)."""
        return Pool(
            parts.get("X_fraud", self.X_fraud),
            parts.get("s_fraud", self.s_fraud),
            parts.get("X_legit", self.X_legit),
            parts.get("s_legit", self.s_legit),
        )


@dataclass
class Draw:
    """Row indices of one window (``fraud`` rows first, then ``legit`` rows)."""

    fraud: np.ndarray
    legit: np.ndarray


def draw_window(
    n_fraud_rows: int, n_legit_rows: int, n: int, pi: float, rng: np.random.Generator
) -> Draw:
    """Draw row indices for a window of ``n`` rows at prevalence ``pi`` (fraud count ~ Bin)."""
    k = int(rng.binomial(n, pi))
    if k > 0 and n_fraud_rows == 0:
        raise ValueError("pool has no fraud rows but the window needs some")
    return Draw(rng.integers(0, n_fraud_rows, k), rng.integers(0, n_legit_rows, n - k))


def assemble(pool: Pool, draw: Draw) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Materialize ``(X, scores, y)`` of a drawn window from ``pool``.

    The same :class:`Draw` can be assembled from pools that differ only in transformed row
    values (scenarios), giving paired windows.
    """
    X = np.concatenate([pool.X_fraud[draw.fraud], pool.X_legit[draw.legit]])
    s = np.concatenate([pool.s_fraud[draw.fraud], pool.s_legit[draw.legit]])
    y = np.concatenate(
        [np.ones(len(draw.fraud), dtype=np.int8), np.zeros(len(draw.legit), dtype=np.int8)]
    )
    return X, s, y


def assemble_scores(pool: Pool, draw: Draw) -> tuple[np.ndarray, np.ndarray]:
    """Like :func:`assemble` but only scores and labels (cheap; used for labelled windows)."""
    s = np.concatenate([pool.s_fraud[draw.fraud], pool.s_legit[draw.legit]])
    y = np.concatenate(
        [np.ones(len(draw.fraud), dtype=np.int8), np.zeros(len(draw.legit), dtype=np.int8)]
    )
    return s, y


def sample_window(
    pool: Pool, n: int, pi: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw a window of ``n`` rows at prevalence ``pi``; returns ``(X, scores, y)``."""
    return assemble(pool, draw_window(len(pool.s_fraud), len(pool.s_legit), n, pi, rng))
