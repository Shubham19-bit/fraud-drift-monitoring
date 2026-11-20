"""Month-by-month simulation of fraud-control policies with delayed labels (PLAN.md Phase 7a/b).

Timeline. A model is trained on ``initial_train_months`` and calibrated on ``calib_month``. For each
evaluation month ``m`` the deployed model scores the month; costs and fairness are recorded;
at the end of the month the policy may retrain. Labels of month ``m`` arrive ``delay`` months
later, so a retrain after month ``m`` uses only months ``<= m - delay``: all of them except a
random ``holdout_frac`` of month ``m - delay``, which calibrates the new threshold.

Policies: ``fixed`` (never retrain; 5%-FPR threshold), ``cost_opt`` (never retrain; the threshold
minimising cost on the calibration month, per cost setting), ``retrain_always`` and
``retrain_on_alarm:<detector>`` (retrain when that detector alarms on a window of the month).
Detector thresholds are calibrated on null windows from the model's own calibration data, so no
later month is used to choose any threshold.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from fraudmon.cost import CostModel, cost_at_threshold, fraud_loss, optimal_threshold
from fraudmon.data import baf
from fraudmon.detectors import LabelAwareDetector, registry
from fraudmon.fairness import fairness_row
from fraudmon.metrics import threshold_at_fpr
from fraudmon.models import FittedModel, fit_lightgbm
from fraudmon.streams import Pool, assemble, assemble_scores, draw_window


@dataclass
class State:
    """A deployed model with its 5%-FPR threshold, calibration data and fitted monitors."""

    key: str
    model: FittedModel
    thr_fixed: float
    calib_df: pd.DataFrame
    calib_scores: np.ndarray
    detectors: list[tuple[str, Any, str]] = field(default_factory=list)  # (name, det, kind)
    thresholds: dict[str, float] = field(default_factory=dict)
    retrained_after: int | None = None  # month whose end triggered the retraining (None = initial)
    pre: Any = None  # fitted BAFPreprocessor of this model
    monitor_pi: float = float("nan")  # prevalence of the monitors' reference data


def _pool(df: pd.DataFrame, pre: baf.BAFPreprocessor, model: FittedModel) -> Pool:
    X, _ = pre.monitoring_matrix(df)
    s = model.score(df)
    y = df[baf.TARGET].to_numpy()
    return Pool(X[y == 1], s[y == 1], X[y == 0], s[y == 0])


def _stable_int(key: str) -> int:
    """Process-independent integer from a string (``hash()`` is randomized per process)."""
    return zlib.crc32(key.encode()) % 1_000_000


def _statistic(det: Any, kind: str, X, s, recent: tuple[np.ndarray, np.ndarray]) -> float:
    """Evaluate one detector. ``recent`` is a labelled window (scores, labels) whose labels have
    arrived: an earlier window for ``delayed`` detectors, the window itself for ``labelled``."""
    if kind != "plain":
        det.update_labels(*recent)
    return det.statistic(X, s)


def build_state(
    key: str,
    train: pd.DataFrame,
    calib: pd.DataFrame,
    cfg: dict[str, Any],
    seed: int,
    retrained_after: int | None = None,
) -> State:
    """Train a model on ``train``, set its threshold on ``calib`` and fit/calibrate its monitors."""
    pre = baf.BAFPreprocessor().fit(train)
    model = fit_lightgbm(
        train, pre, seed, cfg["model_params"], int(cfg["model"]["num_threads"])
    )
    s_cal = model.score(calib)
    state = State(
        key, model, threshold_at_fpr(calib[baf.TARGET].to_numpy(), s_cal, 0.05),
        calib, s_cal, retrained_after=retrained_after,
    )
    mon = cfg["monitor"]
    rng = np.random.default_rng([seed, 31, _stable_int(key)])
    half = rng.random(len(calib)) < 0.5
    ref_df, null_df = calib[half], calib[~half]
    ref_pool, null_pool = _pool(ref_df, pre, model), _pool(null_df, pre, model)
    pi_ref = float(ref_df[baf.TARGET].mean())
    X_ref = np.concatenate([ref_pool.X_fraud, ref_pool.X_legit])
    s_ref = np.concatenate([ref_pool.s_fraud, ref_pool.s_legit])
    y_ref = np.r_[np.ones(len(ref_pool.s_fraud)), np.zeros(len(ref_pool.s_legit))].astype(int)

    for det in registry.build_detectors(cfg["detectors"], cfg):
        if getattr(det, "window_labels", False):
            kind = "labelled"
        elif isinstance(det, LabelAwareDetector):
            kind = "delayed"
        else:
            kind = "plain"
        det.fit(X_ref, s_ref, y_ref)
        state.detectors.append((det.name, det, kind))

    sizes = (len(null_pool.s_fraud), len(null_pool.s_legit))
    n = int(mon["n"])
    stats: dict[str, list[float]] = {name: [] for name, _, _ in state.detectors}
    for _ in range(int(mon["null_windows"])):
        X, s, _ = assemble(null_pool, draw_window(*sizes, n, pi_ref, rng))
        recent = assemble_scores(null_pool, draw_window(*sizes, n, pi_ref, rng))
        for name, det, kind in state.detectors:
            stats[name].append(_statistic(det, kind, X, s, recent))
    state.thresholds = {
        name: float(np.quantile(v, 1.0 - float(mon["false_alarm"]))) for name, v in stats.items()
    }
    state.monitor_pi, state.pre = pi_ref, pre
    return state


def alarms(
    state: State, month_df: pd.DataFrame, labelled_df: pd.DataFrame, cfg: dict[str, Any], seed: int
) -> dict[str, bool]:
    """Which detectors alarm on a window of ``month_df``; ``labelled_df`` is the labelled month."""
    mon = cfg["monitor"]
    pre, model = state.pre, state.model
    rng = np.random.default_rng([seed, 32, _stable_int(state.key), len(month_df)])
    n = min(int(mon["n"]), len(month_df))
    win = month_df.iloc[rng.choice(len(month_df), n, replace=False)]
    lab = labelled_df.iloc[rng.choice(len(labelled_df), min(n, len(labelled_df)), replace=False)]
    X, _ = pre.monitoring_matrix(win)
    s = model.score(win)
    recent = (model.score(lab), lab[baf.TARGET].to_numpy())
    out = {}
    for name, det, kind in state.detectors:
        out[name] = bool(_statistic(det, kind, X, s, recent) > state.thresholds[name])
    return out


def cost_settings(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    c = cfg["cost"]
    return [
        {"loss": lm, "cf": cf, "K": k}
        for lm in c["loss_modes"]
        for cf in c["cf_over_lbar"]
        for k in c["capacity_frac"]
    ]


def month_records(
    state: State,
    month_df: pd.DataFrame,
    thresholds: dict[tuple, float] | float,
    mean_loss: float,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Cost and fairness of ``state`` on one month for every cost setting.

    ``thresholds`` is one alert threshold, or a dict keyed by ``(loss, cf, K)`` of per-setting
    thresholds (cost-optimal policy).
    """
    y = month_df[baf.TARGET].to_numpy()
    s = state.model.score(month_df)
    group = baf.age_group(month_df)
    limit = month_df["proposed_credit_limit"].to_numpy(dtype=float)
    rows = []
    for st in cost_settings(cfg):
        thr = (
            thresholds[(st["loss"], st["cf"], st["K"])]
            if isinstance(thresholds, dict)
            else thresholds
        )
        loss = fraud_loss(limit, st["loss"], mean_loss if st["loss"] == "constant" else None)
        model = CostModel.from_ratios(
            mean_loss, st["cf"], cfg["cost"]["cq_over_cf"], st["K"], len(y)
        )
        cost = cost_at_threshold(y, s, loss, thr, model)
        fair = fairness_row(y, s, group, thr)
        rows.append({**st, "threshold": thr, **cost, **fair})
    return rows


def cost_optimal_thresholds(
    state: State, mean_loss: float, cfg: dict[str, Any]
) -> dict[tuple, float]:
    """Per cost setting, the threshold minimising cost on the state's calibration data."""
    y = state.calib_df[baf.TARGET].to_numpy()
    limit = state.calib_df["proposed_credit_limit"].to_numpy(dtype=float)
    out = {}
    for st in cost_settings(cfg):
        loss = fraud_loss(limit, st["loss"], mean_loss if st["loss"] == "constant" else None)
        model = CostModel.from_ratios(
            mean_loss, st["cf"], cfg["cost"]["cq_over_cf"], st["K"], len(y)
        )
        key = (st["loss"], st["cf"], st["K"])
        out[key] = optimal_threshold(y, state.calib_scores, loss, model)[0]
    return out


def simulate(df: pd.DataFrame, cfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """Run every policy over the evaluation months: one record per (policy, month, setting).

    Each record also carries ``deployed_from`` (the month whose end triggered the retraining that
    produced the model in use, or -1 for the initial model) and ``alarm`` / ``retrain_after`` flags
    of the policy's decision at the end of that month.
    """
    proto = cfg["protocol"]
    delay = int(proto["delay"])
    hold = float(proto["holdout_frac"])
    months = sorted(int(m) for m in df[baf.MONTH].unique())
    by_month = {m: df[df[baf.MONTH] == m].reset_index(drop=True) for m in months}
    initial = pd.concat([by_month[m] for m in proto["initial_train_months"]])
    mean_loss = float(initial.loc[initial[baf.TARGET] == 1, "proposed_credit_limit"].mean())

    states: dict[str, State] = {}

    def get_state(key: str, month: int | None) -> State:
        if key in states:
            return states[key]
        if month is None:
            states[key] = build_state(
                key, initial, by_month[proto["calib_month"]], cfg, seed, None
            )
        else:  # retrain with labels available at the end of ``month``
            last = month - delay
            rng = np.random.default_rng([seed, 33, last])
            labelled = by_month[last]
            in_cal = rng.random(len(labelled)) < hold
            earlier = [by_month[m] for m in months if m < last]
            train = pd.concat([*earlier, labelled[~in_cal]])
            states[key] = build_state(key, train, labelled[in_cal], cfg, seed, month)
        return states[key]

    policies = ["fixed", "cost_opt", "retrain_always"] + [
        f"retrain_on_alarm:{d}" for d in cfg["detectors"]
    ]
    records: list[dict[str, Any]] = []
    for policy in policies:
        state = get_state("init", None)
        for m in proto["eval_months"]:
            month_df = by_month[m]
            thr: dict[tuple, float] | float = state.thr_fixed
            if policy == "cost_opt":
                thr = cost_optimal_thresholds(state, mean_loss, cfg)
            rows = month_records(state, month_df, thr, mean_loss, cfg)

            retrain = False
            alarm = None
            if m < max(proto["eval_months"]):
                if policy == "retrain_always":
                    retrain = True
                elif policy.startswith("retrain_on_alarm:"):
                    det = policy.split(":", 1)[1]
                    labelled = by_month[m - delay]
                    alarm = alarms(state, month_df, labelled, cfg, seed)[det]
                    retrain = alarm
            for r in rows:
                records.append({
                    "policy": policy, "month": m, "model": state.key,
                    "deployed_from": -1 if state.retrained_after is None else state.retrained_after,
                    "alarm": alarm, "retrain_after": retrain, **r,
                })
            if retrain:
                state = get_state(f"retrain_after_{m}", m)
    return records
