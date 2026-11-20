"""Classifier two-sample test: cross-validated AUC of a LightGBM reference-vs-window classifier."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict


class C2STDetector:
    """Statistic = out-of-fold AUC - 0.5 of a classifier separating reference from window rows.

    Reference and window are each subsampled to ``max_samples`` rows. 0 means indistinguishable;
    thresholds come from null windows.
    """

    name = "c2st"

    def __init__(
        self,
        max_samples: int = 2000,
        n_folds: int = 3,
        n_estimators: int = 50,
        seed: int = 0,
        name: str | None = None,
    ) -> None:
        self.max_samples = max_samples
        self.n_folds = n_folds
        self.n_estimators = n_estimators
        self.seed = seed
        if name:
            self.name = name

    def fit(self, ref_X: np.ndarray, ref_scores: np.ndarray, ref_y: np.ndarray | None) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._ref = ref_X

    def statistic(self, win_X: np.ndarray, win_scores: np.ndarray) -> float:
        n = min(self.max_samples, len(win_X))
        w = win_X[self._rng.choice(len(win_X), n, replace=False)]
        r = self._ref[self._rng.choice(len(self._ref), n, replace=False)]
        X = np.vstack([r, w])
        y = np.r_[np.zeros(n), np.ones(n)]
        clf = lgb.LGBMClassifier(
            n_estimators=self.n_estimators, num_leaves=15, learning_rate=0.1,
            min_child_samples=10, verbose=-1, n_jobs=1, random_state=self.seed,
            deterministic=True, force_row_wise=True,
        )
        cv = StratifiedKFold(self.n_folds, shuffle=True, random_state=self.seed)
        proba = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
        return float(roc_auc_score(y, proba) - 0.5)
