"""Figure helpers: colorblind-safe palette, no in-figure titles, PDF + PNG output."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from fraudmon.runtime import results_root

# Okabe-Ito colorblind-safe palette
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]

# Publication names for detector ids in legends and tick labels.
DISPLAY_NAMES = {
    "psi_x1": "PSI on $X_1$",
    "psi_max": "PSI (max over features)",
    "ks_x1": "KS on $X_1$",
    "ks_bonf": "KS (Bonferroni)",
    "mmd": "MMD",
    "c2st": "C2ST",
    "bbsd_ks": "BBSD",
    "alert_rate": "Alert rate",
    "fwdt_static": "FWDT-static",
    "fwdt_delayed": "FWDT-delayed",
    "fwdt_delayed:fresh": "FWDT-delayed (fresh)",
    "fwdt_delayed:stale": "FWDT-delayed (stale)",
    "labelled": "Labelled (outcomes)",
}


def display_name(detector: str) -> str:
    """Readable name of a detector id (unknown ids are returned unchanged)."""
    return DISPLAY_NAMES.get(detector, detector)


def save_figure(fig: Figure, name: str, out_dir: str | Path | None = None) -> list[Path]:
    """Save ``fig`` as ``<name>.pdf`` (paper) and ``<name>.png`` (preview).

    PDFs embed TrueType (Type 42) fonts: some camera-ready checkers reject Type 3 fonts.
    """
    folder = Path(out_dir) if out_dir else results_root() / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    with matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        for ext in ("pdf", "png"):
            path = folder / f"{name}.{ext}"
            fig.savefig(path, bbox_inches="tight", dpi=200)
            paths.append(path)
    return paths


def fig_scaling(
    nstar_pooled: pd.DataFrame,
    theory: tuple[np.ndarray, np.ndarray] | None,
    n_max: float,
    theory_label: str = "PSI theory",
) -> Figure:
    """Log-log n* against prevalence, one line per detector, plus the theory line.

    Right-censored points (target power not reached by ``n_max``) are drawn as hollow
    triangles at ``n_max`` meaning "n* > n_max".
    """
    fig = Figure(figsize=(5.2, 3.8))
    ax = fig.subplots()
    for color, (det, grp) in zip(PALETTE, nstar_pooled.groupby("detector"), strict=False):
        grp = grp.sort_values("pi")
        ok = grp[grp["status"] == "ok"]
        ax.plot(ok["pi"], ok["nstar"], "o-", color=color, label=display_name(det))
        cens = grp[grp["status"] == "right_censored"]
        ax.plot(cens["pi"], np.full(len(cens), n_max), "^", mfc="none", color=color)
    if theory is not None:
        ax.plot(theory[0], theory[1], "--", color="gray", label=theory_label)
    ax.axhline(n_max, color="lightgray", lw=0.8, zorder=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Fraud prevalence $\\pi$ (fraction of transactions)")
    ax.set_ylabel("Minimum detectable window size $n^*$ (transactions)")
    ax.legend(frameon=False, fontsize=8)
    return fig


_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]
_LINESTYLES = ["-", "--", ":", "-."]


def _style(i: int) -> dict:
    """Color/marker/linestyle for the i-th series (colorblind-safe colors, then marker cycle)."""
    return {
        "color": PALETTE[i % len(PALETTE)],
        "marker": _MARKERS[i % len(_MARKERS)],
        "linestyle": _LINESTYLES[(i // len(PALETTE)) % len(_LINESTYLES)],
    }


def _panels(
    variants: list[str], width: float = 4.4, height: float = 3.6
) -> tuple[Figure, list]:
    fig = Figure(figsize=(width * len(variants), height), constrained_layout=True)
    axes = fig.subplots(1, len(variants), squeeze=False)[0]
    return fig, list(axes)


def fig_nstar_vs_prevalence(nstar_pooled: pd.DataFrame, scenario: str, n_max: float) -> Figure:
    """Log-log n* against prevalence for one scenario, a panel per variant.

    The dashed gray line has slope -2 (the C1 prediction) and is anchored at the first
    uncensored point of the first detector in each panel. Hollow triangles: n* > n_max.
    """
    data = nstar_pooled[nstar_pooled["scenario"] == scenario]
    variants = sorted(data["variant"].unique())
    fig, axes = _panels(variants)
    for ax, variant in zip(axes, variants, strict=True):
        sub = data[data["variant"] == variant]
        anchor = None
        for i, (det, grp) in enumerate(sub.groupby("detector")):
            grp = grp.sort_values("pi")
            st = _style(i)
            ok = grp[grp["status"] == "ok"]
            ax.plot(ok["pi"], ok["nstar"], label=display_name(det), markersize=4, **st)
            cens = grp[grp["status"] == "right_censored"]
            ax.plot(cens["pi"], np.full(len(cens), n_max), "^", mfc="none", color=st["color"])
            if anchor is None and len(ok) >= 2:
                anchor = (float(ok["pi"].iloc[0]), float(ok["nstar"].iloc[0]))
        if anchor is not None:
            xs = np.array(sorted(sub["pi"].unique()))
            ax.plot(xs, anchor[1] * (xs / anchor[0]) ** -2, "--", color="gray", lw=1,
                    label="slope $-2$")
        ax.axhline(n_max, color="lightgray", lw=0.8, zorder=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Fraud prevalence $\\pi$ (fraction of transactions)")
        ax.set_ylabel("Minimum detectable window $n^*$ (transactions)")
    axes[-1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    return fig


def fig_power_vs_window(power: pd.DataFrame, scenario: str, pi: float) -> Figure:
    """Detection power against window size at one prevalence, a panel per variant."""
    data = power[(power["scenario"] == scenario) & np.isclose(power["pi"], pi)]
    variants = sorted(data["variant"].unique())
    # Sized for a two-column page (about 7 inches wide), so fonts stay readable when included
    # at full text width: panels of 2.3 inches, legend below the panels.
    fig, axes = _panels(variants, width=2.3, height=2.7)
    for ax, variant in zip(axes, variants, strict=True):
        sub = data[data["variant"] == variant]
        for i, (det, grp) in enumerate(sub.groupby("detector")):
            curve = grp.groupby("n")["power"].mean()
            ax.plot(curve.index, curve.values, label=display_name(det), markersize=3, **_style(i))
        ax.axhline(0.8, color="lightgray", lw=0.8, zorder=0)
        ax.set_xscale("log")
        ax.set_ylim(-0.02, 1.02)
        ax.tick_params(labelsize=7)
        ax.set_xlabel("Window size $n$ (transactions)", fontsize=8)
    axes[0].set_ylabel("Detection power (fraction of windows)", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False, fontsize=7)
    return fig


def fig_benign_false_alarm(power: pd.DataFrame) -> Figure:
    """Alarm rate of each detector under benign (legitimate-only) shift, averaged over the grid."""
    data = power[power["scenario"].str.startswith("benign")]
    fig = Figure(figsize=(6.4, 3.6), constrained_layout=True)
    ax = fig.subplots()
    if len(data):
        table = data.groupby(["detector", "scenario"])["power"].mean().unstack("scenario")
        x = np.arange(len(table))
        width = 0.8 / table.shape[1]
        for j, scn in enumerate(table.columns):
            ax.bar(x + j * width, table[scn], width, label=scn, color=PALETTE[j % len(PALETTE)])
        ax.set_xticks(x + 0.4 - width / 2, [display_name(d) for d in table.index], rotation=45,
                      ha="right", fontsize=7)
        ax.axhline(0.05, color="gray", ls="--", lw=1)
    ax.set_ylabel("Alarm rate under benign shift (fraction of windows)")
    ax.set_xlabel("Detector")
    ax.legend(frameon=False, fontsize=7)
    return fig


def fig_power_vs_harm(power: pd.DataFrame, harm: pd.DataFrame, pi: float, n: float) -> Figure:
    """Detection power against the recall drop each mimicry setting causes (one point each)."""
    mim = harm[harm["scenario"].str.startswith("mimicry")]
    drop = mim.groupby(["variant", "scenario"], as_index=False)["recall_drop"].mean()
    pw = power[
        power["scenario"].str.startswith("mimicry")
        & np.isclose(power["pi"], pi)
        & (power["n"] == n)
    ]
    merged = pw.groupby(["variant", "scenario", "detector"], as_index=False)["power"].mean().merge(
        drop, on=["variant", "scenario"]
    )
    fig = Figure(figsize=(5.6, 3.8), constrained_layout=True)
    ax = fig.subplots()
    for i, (det, grp) in enumerate(merged.groupby("detector")):
        st = _style(i)
        ax.plot(grp["recall_drop"], grp["power"], linestyle="none", marker=st["marker"],
                color=st["color"], markersize=4, label=display_name(det))
    ax.set_xlabel("Recall drop at 5% FPR caused by mimicry (absolute)")
    ax.set_ylabel("Detection power at 5% false alarm (fraction of windows)")
    ax.legend(frameon=False, fontsize=7)
    return fig


def fig_adaptive_detection(summary: pd.DataFrame, k: int, n: int) -> Figure:
    """Detector power against each attacker at feature budget ``k`` and window size ``n``.

    One panel per variant, one group of bars per detector, one bar per attacker. Each attacker's
    recall drop is in the summary table, not in the legend. Sized for a two-column page.
    """
    data = summary[(summary["k"] == k) & (summary["n"] == n)]
    # fresh and stale labels are identical under these attacks; show one FWDT-delayed bar
    data = data[data["detector"] != "fwdt_delayed:stale"]
    variants = sorted(data["variant"].unique())
    fig, axes = _panels(variants, width=2.4, height=2.5)
    for ax, variant in zip(axes, variants, strict=True):
        sub = data[data["variant"] == variant]
        detectors = sorted(sub["detector"].unique())
        attackers = sorted(sub["attacker"].unique())
        width = 0.8 / max(len(attackers), 1)
        x = np.arange(len(detectors))
        for j, att in enumerate(attackers):
            rows = sub[sub["attacker"] == att].set_index("detector").reindex(detectors)
            ax.bar(x + j * width, rows["power_mean"].fillna(0.0), width,
                   yerr=rows["power_sd"].fillna(0.0), color=PALETTE[j % len(PALETTE)],
                   label=att, error_kw={"lw": 0.6})
        ax.set_xticks(x + 0.4 - width / 2, [display_name(d) for d in detectors], rotation=45,
                      ha="right", fontsize=6.5)
        ax.tick_params(axis="y", labelsize=7)
        ax.axhline(0.05, color="gray", ls="--", lw=0.8)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("Detection power (fraction of windows)", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=6.5)
    return fig


def fig_fwdt_angle(summary: pd.DataFrame) -> Figure:
    """Alarm cosine of FWDT's weights with the expected score-bin shift against prevalence.

    Colour is the variant; solid lines are natural drift (months 6-7), dashed lines headline
    mimicry. Positive means the shift raises the one-sided alarm, negative means it points the
    other way, so a negative natural-drift line is a shift FWDT cannot see however large it is.
    Whiskers are the SD over seeds. Sized for one column.
    """
    fig = Figure(figsize=(3.4, 2.2), constrained_layout=True)
    ax = fig.subplots()
    variants = [v for v in ("Base", "IV", "V") if v in set(summary["variant"])]
    scenarios = [("natural", "-", "o", "natural drift"),
                 ("mimicry_a0.5_k5", "--", "s", "headline mimicry")]
    for i, variant in enumerate(variants):
        for scenario, ls, marker, label in scenarios:
            sub = summary[(summary["variant"] == variant) & (summary["scenario"] == scenario)]
            sub = sub.sort_values("pi")
            ax.errorbar(sub["pi"], sub["cos_alarm_mean"], yerr=sub["cos_alarm_std"].fillna(0.0),
                        color=PALETTE[i], ls=ls, marker=marker, ms=3.5, lw=1.1, capsize=1.5,
                        elinewidth=0.6, label=f"{variant}, {label}")
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_xscale("log")
    levels = sorted(summary["pi"].unique())
    ax.set_xticks(levels, [f"{x:g}" for x in levels])
    ax.minorticks_off()
    ax.set_ylim(-1.0, 1.0)
    ax.set_xlabel(r"Fraud prevalence $\pi$ (fraction of transactions)", fontsize=8)
    ax.set_ylabel("Alarm cosine of FWDT weights and shift", fontsize=8)
    ax.tick_params(labelsize=7)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3,
               frameon=False, fontsize=6)
    return fig


def _policy_order(policies) -> list[str]:
    fixed_first = ["fixed", "cost_opt", "retrain_always"]
    rest = sorted(p for p in policies if p not in fixed_first)
    return [p for p in fixed_first if p in set(policies)] + rest


def fig_cost_by_policy(summary: pd.DataFrame, headline: dict) -> Figure:
    """Total cost of each policy relative to ``fixed`` at one cost setting, a panel per variant.

    Bars show the mean over seeds, whiskers the SD; the dashed line (1.0) is the cost of never
    retraining. This is one point of the sensitivity sweep, not "the" answer (see the
    sensitivity figure).
    """
    sel = summary[
        (summary["loss"] == headline["loss"]) & np.isclose(summary["cf"], headline["cf"])
        & np.isclose(summary["K"], headline["K"])
    ]
    variants = sorted(sel["variant"].unique())
    fig, axes = _panels(variants, width=5.0)
    for ax, variant in zip(axes, variants, strict=True):
        sub = sel[sel["variant"] == variant].set_index("policy")
        order = _policy_order(sub.index)
        ax.bar(np.arange(len(order)), sub.loc[order, "rel_cost_mean"],
               yerr=sub.loc[order, "rel_cost_sd"], color=PALETTE[0], error_kw={"lw": 0.8})
        ax.axhline(1.0, color="gray", ls="--", lw=0.8)
        ax.set_xticks(np.arange(len(order)), order, rotation=60, ha="right", fontsize=7)
        ax.set_xlabel("Policy")
        ax.set_ylabel("Total cost relative to fixed threshold (ratio)")
    return fig


def fig_cost_sensitivity(summary: pd.DataFrame) -> Figure:
    """Relative cost of every policy across all swept cost settings, a panel per variant."""
    data = summary.copy()
    data["setting"] = list(zip(data["loss"], data["cf"], data["K"], strict=True))
    settings = sorted(data["setting"].unique())
    pos = {s: i for i, s in enumerate(settings)}
    variants = sorted(data["variant"].unique())
    fig, axes = _panels(variants, width=5.4)
    for ax, variant in zip(axes, variants, strict=True):
        sub = data[data["variant"] == variant]
        for i, policy in enumerate(_policy_order(sub["policy"].unique())):
            grp = sub[sub["policy"] == policy].copy()
            grp["x"] = grp["setting"].map(pos)
            grp = grp.sort_values("x")
            ax.plot(grp["x"], grp["rel_cost_mean"], label=policy, markersize=3, **_style(i))
        ax.axhline(1.0, color="gray", ls="--", lw=0.8)
        ax.set_xticks(range(len(settings)), [f"{lm[:3]},{cf:g},{k:g}" for lm, cf, k in settings],
                      rotation=70, ha="right", fontsize=6)
        ax.set_xlabel("Cost setting (loss mode, c_f / mean loss, capacity share)")
        ax.set_ylabel("Total cost relative to fixed threshold (ratio)")
    axes[-1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    return fig
