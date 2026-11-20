"""Scoring models for BAF: logistic regression and LightGBM, with validation-based tuning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from fraudmon.data.baf import TARGET, BAFPreprocessor
from fraudmon.metrics import average_precision, recall_at_fpr
from fraudmon.seeding import lgbm_seed_params

TUNE_METRICS = ("recall_at_5fpr", "recall_at_1fpr", "average_precision")

# Random-search space for LightGBM (sampled, then merged over the fixed base params).
SEARCH_SPACE: dict[str, list[Any]] = {
    "num_leaves": [15, 31, 63, 127],
    "learning_rate": [0.03, 0.05, 0.1],
    "n_estimators": [100, 200, 400],
    "min_child_samples": [20, 50, 100, 300],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [0.0, 1.0, 10.0],
    "scale_pos_weight": [1.0, 5.0, 20.0],
}


@dataclass
class FittedModel:
    """A preprocessing pipeline plus an estimator; ``score`` takes raw BAF-shaped frames."""

    kind: str  # "logistic" or "lightgbm"
    pre: BAFPreprocessor
    estimator: Any
    params: dict[str, Any]

    def score(self, df: pd.DataFrame) -> np.ndarray:
        """Fraud score (higher = more suspicious): log-odds for logistic, raw margin for LGBM."""
        if self.kind == "logistic":
            return self.estimator.decision_function(self.pre.transform_linear(df).to_numpy())
        return self.estimator.predict(self.pre.transform_tree(df), raw_score=True)

    def feature_importance(self) -> pd.Series:
        """LightGBM gain importance, sorted descending (used to pick mimicry features)."""
        if self.kind != "lightgbm":
            raise ValueError("gain importance is only defined for LightGBM models")
        booster = self.estimator.booster_
        return pd.Series(
            booster.feature_importance("gain"), index=booster.feature_name()
        ).sort_values(ascending=False)


def fit_logistic(train: pd.DataFrame, pre: BAFPreprocessor, seed: int) -> FittedModel:
    """Standardized logistic regression with ``class_weight='balanced'``."""
    X = pre.transform_linear(train).to_numpy()
    est = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)
    est.fit(X, train[TARGET].to_numpy())
    return FittedModel("logistic", pre, est, {"class_weight": "balanced"})


def fit_lightgbm(
    train: pd.DataFrame,
    pre: BAFPreprocessor,
    seed: int,
    params: dict[str, Any] | None = None,
    num_threads: int = 1,
) -> FittedModel:
    """LightGBM with native categoricals and every seed pinned."""
    full = {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "subsample_freq": 1,
        "verbose": -1,
        **(params or {}),
        **lgbm_seed_params(seed, num_threads),
    }
    est = lgb.LGBMClassifier(**full)
    est.fit(pre.transform_tree(train), train[TARGET].to_numpy())
    return FittedModel("lightgbm", pre, est, dict(params or {}))


def tune_metric_value(metric: str, y: np.ndarray, scores: np.ndarray) -> float:
    if metric == "recall_at_5fpr":
        return recall_at_fpr(y, scores, 0.05)
    if metric == "recall_at_1fpr":
        return recall_at_fpr(y, scores, 0.01)
    if metric == "average_precision":
        return average_precision(y, scores)
    raise ValueError(f"unknown tune metric {metric!r}; expected one of {TUNE_METRICS}")


def random_search_lightgbm(
    train: pd.DataFrame,
    val: pd.DataFrame,
    pre: BAFPreprocessor,
    *,
    n_trials: int,
    seed: int,
    metric: str = "recall_at_5fpr",
    num_threads: int = 1,
    space: dict[str, list[Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Random search on the validation month; returns ``(best_params, trial_log)``.

    The sampler is seeded, trials never see test months, and the full log is returned so the
    chosen parameters can be recorded next to the results.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    space = space or SEARCH_SPACE
    rng = np.random.default_rng(seed)
    y_val = val[TARGET].to_numpy()
    log: list[dict[str, Any]] = []
    best: tuple[float, dict[str, Any]] | None = None
    for trial in range(n_trials):
        params = {k: v[int(rng.integers(len(v)))] for k, v in space.items()}
        model = fit_lightgbm(train, pre, seed, params, num_threads)
        value = tune_metric_value(metric, y_val, model.score(val))
        log.append({"trial": trial, "value": value, "params": params})
        if best is None or value > best[0]:
            best = (value, params)
    assert best is not None
    return best[1], log
