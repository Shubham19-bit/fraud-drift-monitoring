"""Build detectors by name so configs can list them (``detectors: [psi_max, fwdt_static]``)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fraudmon.detectors.alert_rate import AlertRateDetector
from fraudmon.detectors.base import Detector
from fraudmon.detectors.c2st import C2STDetector
from fraudmon.detectors.fwdt import FWDTDelayed, FWDTStatic
from fraudmon.detectors.ks import BBSDKSDetector, KSBonferroniDetector, KSDetector
from fraudmon.detectors.labelled import LabelledRecallDetector
from fraudmon.detectors.mmd import MMDDetector
from fraudmon.detectors.psi import PSIDetector


def _registry(cfg: dict[str, Any]) -> dict[str, Callable[[], Detector]]:
    n_bins = cfg.get("n_bins", 10)
    pseudo = cfg.get("pseudocount", 0.5)
    fpr = cfg.get("alert_fpr", 0.05)
    k = cfg.get("fwdt_bins", 20)
    cap = cfg.get("max_samples", 2000)
    seed = cfg.get("detector_seed", 0)
    return {
        "psi_x1": lambda: PSIDetector(0, n_bins, pseudo, name="psi_x1"),
        "psi_max": lambda: PSIDetector(None, n_bins, pseudo, name="psi_max"),
        "ks_x1": lambda: KSDetector(0, name="ks_x1"),
        "ks_bonf": lambda: KSBonferroniDetector(),
        "mmd": lambda: MMDDetector(cap, seed),
        "c2st": lambda: C2STDetector(cap, seed=seed),
        "bbsd_ks": lambda: BBSDKSDetector(),
        "alert_rate": lambda: AlertRateDetector(fpr, name="alert_rate"),
        "fwdt_static": lambda: FWDTStatic(k, pseudo, "one"),
        "fwdt_static_2s": lambda: FWDTStatic(k, pseudo, "two"),
        "fwdt_delayed": lambda: FWDTDelayed(k, pseudo, "one"),
        "fwdt_delayed_2s": lambda: FWDTDelayed(k, pseudo, "two"),
        "labelled": lambda: LabelledRecallDetector(fpr),
    }


def build_detectors(names: list[str], cfg: dict[str, Any] | None = None) -> list[Detector]:
    """Instantiate detectors by name; unknown names raise with the list of valid ones."""
    registry = _registry(cfg or {})
    unknown = [n for n in names if n not in registry]
    if unknown:
        raise ValueError(f"unknown detectors {unknown}; available: {sorted(registry)}")
    return [registry[n]() for n in names]
