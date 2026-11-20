"""LaTeX tables and number macros for the paper, built only from files under ``results/``.

Every number in ``paper/main.tex`` is either inside a table written here or comes from a macro in
``results/tables/macros.tex`` (also written here). Nothing is typed by hand. Run
``python scripts/10_make_paper_tables.py`` after any result changes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fraudmon.metrics import mean_sd
from fraudmon.scaling import lambda_star

HEADLINE = "mimicry_a0.5_k5"
VARIANTS = ["Base", "IV", "V"]
DET_NAMES = {
    "psi_max": "PSI",
    "ks_bonf": "KS",
    "mmd": "MMD",
    "c2st": "C2ST",
    "bbsd_ks": "BBSD",
    "alert_rate": "Alert rate",
    "fwdt_static": "FWDT-static",
    "fwdt_delayed:fresh": "FWDT-delayed",
    "labelled": "Labelled (uses outcomes)",
}
DRIFT_FEATURES = [("Base", ["velocity_4w", "velocity_24h", "velocity_6h"]),
                  ("V", ["x1", "x2"])]
N_MIN, N_MAX = 1000, 50000  # smallest and largest window size in the Phase 5 grid


def num(x: float, nd: int = 2) -> str:
    """Format a float with a typeset minus sign."""
    s = f"{x:.{nd}f}"
    return s.replace("-", "$-$")


def ms(mean: float, sd: float, nd: int = 2) -> str:
    """``mean (sd)`` for a table cell."""
    return f"{num(mean, nd)} ({num(sd, nd)})"


def ms_short(mean: float, sd: float, nd: int = 3) -> str:
    """``mean (.sd)``: like :func:`ms` but without the leading zero of the SD (narrow columns)."""
    return f"{num(mean, nd)} ({num(sd, nd).replace('0.', '.', 1)})"


def thousands(x: float) -> str:
    return f"{int(round(x)):,}"


def tabular(colspec: str, header: list[str], rows: list[list[str]]) -> str:
    """A booktabs ``tabular`` as a string."""
    lines = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule"]
    lines += [h if h.startswith("\\cmidrule") else h + " \\\\" for h in header]
    lines.append("\\midrule")
    lines += ["\\midrule" if r == ["\\midrule"] else " & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def _csv(root: Path, rel: str) -> pd.DataFrame:
    return pd.read_csv(root / rel)


def _seed_mean_sd(df: pd.DataFrame, value: str, by: list[str]) -> pd.DataFrame:
    """Mean and SD of ``value`` over the seeds, per group in ``by`` (one row per seed in ``df``)."""
    out = df.groupby(by)[value].apply(lambda v: pd.Series(mean_sd(v.to_numpy()), index=["m", "sd"]))
    return out.unstack()


# --------------------------------------------------------------------------- Gaussian (C1)
def gaussian_slopes(root: Path) -> str:
    s = _csv(root, "results/gaussian_scaling/gaussian_scaling_slopes.csv").set_index("detector")
    names = {
        "psi_x1": "PSI on $X_1$",
        "psi_max": "PSI (max over features)",
        "ks_x1": "KS on $X_1$",
        "bbsd_ks": "BBSD",
        "alert_rate": "Alert rate",
        "fwdt_static": "FWDT-static",
    }
    rows = []
    for d, label in names.items():
        r = s.loc[d]
        rows.append(
            [
                label,
                str(int(r.n_points_pooled)),
                f"{num(r.slope_pooled)} ({num(r.slope_pooled_se)})",
                f"{num(r.slope_seed_mean)} ({num(r.slope_seed_sd)})",
            ]
        )
    return tabular(
        "lccc", ["Detector & $\\pi$ levels & Pooled slope (SE) & Per-seed mean (SD)"], rows
    )


def gaussian_theory(root: Path) -> str:
    t = _csv(root, "results/gaussian_scaling/gaussian_scaling_theory.csv")
    t = t[t.status == "ok"]
    rows = [
        [
            f"{r.pi:g}",
            thousands(r.nstar),
            thousands(r.nstar_theory),
            num(r.ratio_empirical_to_theory),
        ]
        for r in t.itertuples()
    ]
    return tabular("cccc", ["$\\pi$ & Empirical $n^*$ & Theory $n^*$ & Ratio"], rows)


# --------------------------------------------------------------------------- BAF baselines
def baseline_compact(root: Path) -> str:
    b = _csv(root, "results/baf_baseline/baf_baseline_summary.csv")
    rows = []
    for v in ["Base", "I", "II", "III", "IV", "V"]:
        lg = b[(b.variant == v) & (b.model == "lightgbm")].iloc[0]
        lr = b[(b.variant == v) & (b.model == "logistic")].iloc[0]
        rows.append(
            [
                v,
                ms(lg.recall_at_5fpr_mean, lg.recall_at_5fpr_sd, 3),
                num(lr.recall_at_5fpr_mean, 3),
                ms(lg.fpr_ratio_5fpr_mean, lg.fpr_ratio_5fpr_sd, 3),
            ]
        )
    return tabular(
        "lccc",
        ["Variant & LightGBM recall & Logistic recall & FPR ratio"],
        rows,
    )


# --------------------------------------------------------------------------- BAF monitoring
def _nstar_cell(status: str, nstar: float) -> str:
    if status == "ok":
        return thousands(nstar)
    return f"$>${thousands(N_MAX)}" if status == "right_censored" else f"$\\leq${thousands(N_MIN)}"


def _kilo(x: float) -> str:
    """Window size as ``5k`` / ``20k`` for grid brackets."""
    return f"{int(round(x / 1000))}k"


def nstar_headline(root: Path, pi: float = 0.03) -> str:
    """n* at the headline scenario; uncensored cells show the grid sizes either side of n*."""
    n = _csv(root, "results/baf_monitoring/baf_nstar.csv")
    n = n[(n.scenario == HEADLINE) & (n.pi == pi)]
    iv = _csv(root, "results/baf_inference/monitoring_nstar_interval.csv")
    iv = iv[(iv.scenario == HEADLINE) & (iv.pi == pi)]
    rows = []
    for d, label in DET_NAMES.items():
        cells = []
        for v in VARIANTS:
            r = n[(n.variant == v) & (n.detector == d)].iloc[0]
            cell = _nstar_cell(r.status, r.nstar)
            if r.status == "ok":
                b = iv[(iv.variant == v) & (iv.detector == d)].iloc[0]
                cell += f" ({_kilo(b.grid_below)}-{_kilo(b.grid_above)})"
            cells.append(cell)
        rows.append([label, *cells])
    merged: list[list[str]] = []  # identical consecutive rows (all right-censored) share one row
    for row in rows:
        if merged and merged[-1][1:] == row[1:]:
            merged[-1][0] += ", " + row[0]
        else:
            merged.append(row)
    return tabular("lrrr", ["Detector & Base & IV & V"], merged)


def power_headline(root: Path) -> str:
    p = _csv(root, "results/baf_monitoring/baf_monitoring_power.csv")
    p = p[(p.scenario == HEADLINE) & (p.n == 20000) & p.detector.isin(DET_NAMES)]
    stats = _seed_mean_sd(p, "power", ["pi", "variant", "detector"])
    rows = []
    for d, label in DET_NAMES.items():
        cells = []
        for pi in (0.03, 0.01):
            for v in VARIANTS:
                m, sd = stats.loc[(pi, v, d)]
                cells.append(ms(m, sd))
        rows.append([label, *cells])
    header = [
        "& \\multicolumn{3}{c}{$\\pi=0.03$} & \\multicolumn{3}{c}{$\\pi=0.01$}",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        "Detector & Base & IV & V & Base & IV & V",
    ]
    return tabular("lcccccc", header, rows)


def shift_alarm(root: Path) -> str:
    """Alarm rate under benign and natural shift at pi = 0.01, n = 5000 (mean over seeds)."""
    p = _csv(root, "results/baf_monitoring/baf_monitoring_power.csv")
    p = p[(p.pi == 0.01) & (p.n == 5000) & p.scenario.isin(["benign_d0.5", "natural"])]
    m = p.groupby(["scenario", "variant", "detector"]).power.mean()
    rows = []
    for d, label in DET_NAMES.items():
        rows.append(
            [label] + [num(m.loc[(s, v, d)]) for s in ("benign_d0.5", "natural") for v in VARIANTS]
        )
    header = [
        "& \\multicolumn{3}{c}{Population shift ($\\delta=0.5$)} "
        "& \\multicolumn{3}{c}{Natural drift}",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        "Detector & Base & IV & V & Base & IV & V",
    ]
    return tabular("lcccccc", header, rows)


# --------------------------------------------------------------------------- adaptive (Phase 6)
ATTACKERS = {
    "naive mimicry": "Naive",
    "monitor-aware (100% monitored)": "Monitor-aware",
    "model-aware": "Model-aware",
}


def adaptive_harm(root: Path) -> str:
    h = _csv(root, "results/baf_adaptive/baf_adaptive_harm.csv")
    h = h[h.k == 5]
    m = h.groupby(["attacker", "variant"])[["evasion", "recall_drop"]].mean()
    rows = []
    for a, label in ATTACKERS.items():
        rows.append(
            [label]
            + [f"{num(m.loc[(a, v)].evasion)} / {num(m.loc[(a, v)].recall_drop)}" for v in VARIANTS]
        )
    return tabular("lccc", ["Attacker & Base & IV & V"], rows)


def adaptive_power(root: Path) -> str:
    s = _csv(root, "results/baf_adaptive/baf_adaptive_summary.csv")
    s = s[(s.k == 5) & (s.n == 20000)]
    pw = s.set_index(["attacker", "variant", "detector"]).power_mean
    rows = []
    for d, label in DET_NAMES.items():
        if d in ("mmd", "c2st"):
            continue
        rows.append(
            [label] + [" / ".join(num(pw.loc[(a, v, d)]) for v in VARIANTS) for a in ATTACKERS]
        )
    return tabular("lccc", ["Detector & Naive & Monitor-aware & Model-aware"], rows)


# --------------------------------------------------------------------------- cost / fairness
POLICIES = {
    "cost_opt": "Cost-optimal threshold",
    "retrain_always": "Retrain every month",
    "retrain_on_alarm:psi_max": "Retrain on PSI",
    "retrain_on_alarm:bbsd_ks": "Retrain on BBSD",
    "retrain_on_alarm:alert_rate": "Retrain on alert rate",
    "retrain_on_alarm:fwdt_static": "Retrain on FWDT-static",
    "retrain_on_alarm:fwdt_delayed": "Retrain on FWDT-delayed",
    "retrain_on_alarm:labelled": "Retrain on labelled monitor",
}
COST_VARIANTS = ["Base", "II", "III", "V"]


def cost_headline(root: Path) -> str:
    c = _csv(root, "results/baf_cost_fairness/baf_cost_summary.csv")
    c = c[(c["loss"] == "limit") & np.isclose(c.cf, 0.01) & np.isclose(c.K, 0.01)]
    c = c.set_index(["policy", "variant"])
    rows = []
    for p, label in POLICIES.items():
        rows.append(
            [label]
            + [ms_short(c.loc[(p, v)].rel_cost_mean, c.loc[(p, v)].rel_cost_sd, 3)
               for v in COST_VARIANTS]
        )
    return tabular("lcccc", ["Policy & Base & II & III & V"], rows)


def fairness_delta(root: Path) -> str:
    f = _csv(root, "results/baf_cost_fairness/baf_fairness_delta.csv")
    pol = [
        "retrain_always",
        "retrain_on_alarm:fwdt_delayed",
        "retrain_on_alarm:labelled",
        "cost_opt",
    ]
    m = f.groupby(["policy", "variant"])[["abs_fpr_gap_diff", "fpr_ratio_diff"]].mean()
    rows = [["\\multicolumn{5}{l}{\\emph{Change in absolute FPR gap}}"]]
    for p in pol:
        rows.append([POLICIES[p]] + [num(m.loc[(p, v)].abs_fpr_gap_diff, 4) for v in COST_VARIANTS])
    rows += [["\\midrule"], ["\\multicolumn{5}{l}{\\emph{Change in FPR ratio}}"]]
    for p in pol:
        rows.append([POLICIES[p]] + [num(m.loc[(p, v)].fpr_ratio_diff, 4) for v in COST_VARIANTS])
    return tabular("lcccc", ["Policy & Base & II & III & V"], rows)


# --------------------------------------------------------------------------- SHAP and cascade
def shap_table(root: Path) -> str:
    s = _csv(root, "results/baf_shap/baf_shap_summary.csv").iloc[0]
    labels = [
        ("Top-5 Jaccard per row", "topk_jaccard"),
        ("Rows whose top feature changes", "top1_changed"),
        (r"Relative $L_1$ change of attributions", "rel_l1"),
    ]
    rows = [
        [label]
        + [
            ms(s[f"perturb_{d}_{key}_mean"], s[f"perturb_{d}_{key}_sd"], 3)
            for d in ("-0.01", "+0.01")
        ]
        for label, key in labels
    ]
    rows.append(["\\midrule"])
    rows += [
        [
            "Top-10 feature Jaccard across 10 retrains",
            r"\multicolumn{2}{c}{" + ms(s.jaccard_topk_mean_mean, s.jaccard_topk_mean_sd, 3) + "}",
        ],
        [
            r"Mean Kendall $\tau$ of feature rankings",
            r"\multicolumn{2}{c}{" + ms(s.kendall_tau_mean_mean, s.kendall_tau_mean_sd, 3) + "}",
        ],
    ]
    return tabular("lcc", [r"Quantity & Inputs moved $-$1\% & Inputs moved $+$1\%"], rows)


def cascade_table(root: Path) -> str:
    c = _csv(root, "results/baf_cascade/baf_cascade_summary.csv").set_index("retention_target")
    cols = [0.95, 0.99, 0.995]
    rows = [
        ["Share passed to stage 2"] + [num(c.loc[t].share_to_stage2_mean, 3) for t in cols],
        ["Fraud retained by gate (test)"]
        + [num(c.loc[t].gate_fraud_retention_test_mean, 3) for t in cols],
        ["Recall loss vs.\\ full model"] + [num(c.loc[t].recall_loss_mean, 5) for t in cols],
        ["ms per 100k rows, full model"]
        + [thousands(c.loc[t].ms_per_100k_full_mean) for t in cols],
        ["ms per 100k rows, cascade"]
        + [thousands(c.loc[t].ms_per_100k_cascade_mean) for t in cols],
        ["Speed-up"] + [ms(c.loc[t].speedup_mean, c.loc[t].speedup_sd) for t in cols],
    ]
    return tabular("lccc", ["Gate retention target & 0.95 & 0.99 & 0.995"], rows)


def _psi(x: float) -> str:
    """PSI with four decimals when it is below 0.01 (the aggregate x1, x2 values), else three."""
    return num(x, 4 if x < 0.01 else 3)


def drift_table(root: Path) -> str:
    """Per-feature PSI of months 6-7 against month 5: all rows, legitimate rows, fraud rows."""
    f = _csv(root, "results/baf_drift_explain/baf_drift_features.csv")
    rows = []
    for variant, feats in DRIFT_FEATURES:
        for feat in feats:
            r = f[(f.variant == variant) & (f.feature == feat)].iloc[0]
            name = r"\textit{" + feat.replace("_", r"\_") + "}"
            rows.append(
                [variant, name, *(_psi(x) for x in (r.psi_test, r.psi_legit, r.psi_fraud,
                                                     r.psi_typical_mean))]
            )
    header = ["Variant & Feature & All rows & Legitimate & Fraud & Typical"]
    return tabular("llrrrr", header, rows)


# --------------------------------------------------------------------------- macros
def macros(root: Path) -> dict[str, str]:
    """Numbers quoted in the prose, as ``name -> LaTeX text``."""
    m: dict[str, str] = {}
    card = json.loads((root / "results/data_card.json").read_text(encoding="utf-8"))["variants"][
        "Base"
    ]
    m["DataRows"] = thousands(card["rows"])
    m["DataFraudPct"] = num(100 * card["fraud_rate_overall"], 2)
    m["ValPrevPct"] = num(100 * card["monthly"]["5"]["fraud_rate"], 2)
    m["TestPrevSixPct"] = num(100 * card["monthly"]["6"]["fraud_rate"], 2)
    m["TestPrevSevenPct"] = num(100 * card["monthly"]["7"]["fraud_rate"], 2)

    sl = _csv(root, "results/gaussian_scaling/gaussian_scaling_slopes.csv").set_index("detector")
    for d, name in [
        ("psi_x1", "PsiX"),
        ("psi_max", "PsiMax"),
        ("alert_rate", "Alert"),
        ("fwdt_static", "Fwdt"),
        ("bbsd_ks", "Bbsd"),
        ("ks_x1", "KsX"),
    ]:
        m[f"Slope{name}"] = num(sl.loc[d].slope_pooled)
    m["SlopeAlertSE"] = num(sl.loc["alert_rate"].slope_pooled_se, 2)
    al = sl.loc["alert_rate"]
    m["SlopeAlertZ"] = num(abs(al.slope_pooled + 2) / al.slope_pooled_se, 1)
    m["SlopeFwdtSE"] = num(sl.loc["fwdt_static"].slope_pooled_se, 2)
    m["SlopeFwdtPoints"] = str(int(sl.loc["fwdt_static"].n_points_pooled))
    m["SlopeLo"] = num(sl.slope_pooled.min())
    m["SlopeHi"] = num(sl.slope_pooled.max())
    th = _csv(root, "results/gaussian_scaling/gaussian_scaling_theory.csv")
    th = th[th.status == "ok"].set_index("pi")
    m["RatioLo"] = num(th.ratio_empirical_to_theory.min())
    m["RatioHi"] = num(th.ratio_empirical_to_theory.max())

    b = _csv(root, "results/baf_baseline/baf_baseline_summary.csv")
    lg = b[b.model == "lightgbm"].set_index("variant")
    m["BaseRecall"] = num(lg.loc["Base"].recall_at_5fpr_mean, 3)
    m["BaseLogRecall"] = num(
        b[(b.model == "logistic") & (b.variant == "Base")].recall_at_5fpr_mean.iloc[0], 3
    )
    m["BaseFprRatio"] = num(lg.loc["Base"].fpr_ratio_5fpr_mean, 2)
    m["VRecall"] = num(lg.loc["V"].recall_at_5fpr_mean, 3)

    h = _csv(root, "results/baf_monitoring/baf_monitoring_harm.csv")
    h = h[h.scenario == HEADLINE].groupby("variant").recall_drop.mean()
    for v in VARIANTS:
        m[f"Harm{v}"] = num(h.loc[v], 3)

    p = _csv(root, "results/baf_monitoring/baf_monitoring_power.csv")
    g = (
        p[(p.scenario == HEADLINE) & (p.pi == 0.03) & (p.n == 20000)]
        .groupby(["variant", "detector"])
        .power.mean()
    )
    for v in VARIANTS:
        m[f"PowFwdt{v}"] = num(g.loc[(v, "fwdt_static")])
        m[f"PowAlert{v}"] = num(g.loc[(v, "alert_rate")])
    inp = ["psi_max", "ks_bonf", "mmd", "c2st", "bbsd_ks"]
    m["PowInputMax"] = num(max(g.loc[(v, d)] for v in VARIANTS for d in inp))
    g1 = (
        p[(p.scenario == HEADLINE) & (p.pi == 0.01) & (p.n == 20000)]
        .groupby(["variant", "detector"])
        .power.mean()
    )
    m["PowOneFwdtLo"] = num(min(g1.loc[(v, "fwdt_static")] for v in VARIANTS))
    m["PowOneFwdtHi"] = num(max(g1.loc[(v, "fwdt_static")] for v in VARIANTS))
    m["PowOneInputMax"] = num(max(g1.loc[(v, d)] for v in VARIANTS for d in inp))
    nat = p[
        (p.scenario == "natural") & (p.detector == "fwdt_static") & p.variant.isin(["Base", "IV"])
    ]
    m["NatFwdtMax"] = num(nat.groupby(["variant", "pi", "n"]).power.mean().max(), 3)
    bn = (
        p[(p.scenario == "benign_d0.5") & (p.pi == 0.01) & (p.n == 5000)]
        .groupby("detector")
        .power.mean()
    )
    m["BenignFwdt"] = num(bn.loc["fwdt_static"])
    m["BenignPsi"] = num(bn.loc["psi_max"])

    ns = _csv(root, "results/baf_monitoring/baf_nstar.csv")
    ns = ns[(ns.scenario == HEADLINE) & (ns.pi == 0.03)]
    inp_status = ns[ns.detector.isin(inp)].status
    m["InputCensoredAll"] = "all" if (inp_status == "right_censored").all() else "not all"

    ah = _csv(root, "results/baf_adaptive/baf_adaptive_harm.csv")
    ah5 = ah[ah.k == 5]
    mod = ah5[ah5.attacker == "model-aware"]
    m["ModelEvLo"] = num(mod.groupby("variant").evasion.mean().min())
    m["ModelEvHi"] = num(mod.groupby("variant").evasion.mean().max())
    m["ModelDropLo"] = num(mod.groupby("variant").recall_drop.mean().min())
    m["ModelDropHi"] = num(mod.groupby("variant").recall_drop.mean().max())
    s = _csv(root, "results/baf_adaptive/baf_adaptive_summary.csv")
    piv = s.pivot_table(
        index=["variant", "k", "n", "detector"], columns="attacker", values="power_mean"
    )
    m["AdaptMaxGap"] = num(
        (piv["monitor-aware (100% monitored)"] - piv["naive mimicry"]).abs().max()
    )
    s20 = s[(s.k == 5) & (s.n == 20000)].pivot_table(
        index=["variant", "detector"], columns="attacker", values="power_mean"
    )
    m["AdaptBbsdNaiveHi"] = num(s20["naive mimicry"].xs("bbsd_ks", level="detector").max())
    m["AdaptBbsdModelLo"] = num(s20["model-aware"].xs("bbsd_ks", level="detector").min())
    m["AdaptPsiModelHi"] = num(s20["model-aware"].xs("psi_max", level="detector").max())

    c = _csv(root, "results/baf_cost_fairness/baf_cost_summary.csv")
    c = c[
        (c["loss"] == "limit")
        & np.isclose(c.cf, 0.01)
        & np.isclose(c.K, 0.01)
        & (c.policy != "fixed")
    ]
    m["CostMaxDevPct"] = num(100 * (c.rel_cost_mean - 1).abs().max(), 1)
    best = (1 - c[c.policy.str.startswith("retrain")].groupby("variant").rel_cost_mean.min()) * 100
    m["CostBestGainLoPct"] = num(best.min(), 1)
    m["CostBestGainHiPct"] = num(best.max(), 1)
    fd = c[c.policy == "retrain_on_alarm:fwdt_delayed"].set_index("variant").rel_cost_mean
    m["CostFwdtDelayedIII"] = num(fd.loc["III"], 3)
    m["CostFwdtDelayedV"] = num(fd.loc["V"], 3)
    ra = c[c.policy == "retrain_always"].set_index("variant").rel_cost_mean
    m["CostAlwaysIII"] = num(ra.loc["III"], 3)
    m["CostAlwaysV"] = num(ra.loc["V"], 3)

    f = _csv(root, "results/baf_cost_fairness/baf_fairness_delta.csv")
    retrain = f[f.policy.str.startswith("retrain")]
    gap = retrain.groupby(["policy", "variant"]).abs_fpr_gap_diff.mean()
    m["FairGapMin"] = num(gap.min(), 4)
    m["FairGapMax"] = num(gap.max(), 4)
    fx = f[f.policy == "retrain_always"].groupby("variant").fpr_ratio_fixed.mean()
    m["FixedRatioLo"] = num(fx.min(), 2)
    m["FixedRatioHi"] = num(fx.max(), 2)

    sh = _csv(root, "results/baf_shap/baf_shap_summary.csv").iloc[0]
    m["ShapJaccard"] = num(sh.jaccard_topk_mean_mean, 3)
    m["ShapTau"] = num(sh.kendall_tau_mean_mean, 3)
    m["ShapTopOneChanged"] = num(
        100 * (sh["perturb_-0.01_top1_changed_mean"] + sh["perturb_+0.01_top1_changed_mean"]) / 2, 0
    )
    m["ShapRowJaccard"] = num(
        (sh["perturb_-0.01_topk_jaccard_mean"] + sh["perturb_+0.01_topk_jaccard_mean"]) / 2, 2
    )

    ca = _csv(root, "results/baf_cascade/baf_cascade_summary.csv").set_index("retention_target")
    m["CascSpeedup"] = num(ca.loc[0.95].speedup_mean, 2)
    m["CascSpeedupHigh"] = num(ca.loc[0.99].speedup_mean, 2)
    m["CascRecallLoss"] = num(ca.loc[0.95].recall_loss_mean, 4)
    m["CascShare"] = num(100 * ca.loc[0.95].share_to_stage2_mean, 0)
    cpu = (root / "results/baf_cascade/colab_cpu.txt").read_text(encoding="utf-8").splitlines()[0]
    m["CascCpu"] = cpu.split(":", 1)[1].strip()

    all_th = _csv(root, "results/gaussian_scaling/gaussian_scaling_theory.csv").set_index("pi")
    m["TheoryNstarTwo"] = thousands(all_th.loc[0.02, "nstar_theory"])
    m["TheoryNstarOne"] = thousands(all_th.loc[0.01, "nstar_theory"])
    lgb = b[b.model == "lightgbm"]
    m["TestFprLo"] = num(100 * lgb.test_fpr_at_5fpr_mean.min(), 1)
    m["TestFprHi"] = num(100 * lgb.test_fpr_at_5fpr_mean.max(), 1)

    allc = _csv(root, "results/baf_cost_fairness/baf_cost_summary.csv")
    allc["setting"] = allc["loss"] + "|" + allc.cf.astype(str) + "|" + allc.K.astype(str)
    m["CostSettings"] = str(allc.setting.nunique())
    for v in COST_VARIANTS:
        t = allc[allc.variant == v].pivot_table(
            index="setting", columns="policy", values="total_mean"
        )
        m[f"CostOptBest{v}"] = str(int((t.idxmin(axis=1) == "cost_opt").sum()))

    df_ = _csv(root, "results/baf_drift_explain/baf_drift_features.csv")
    dm = _csv(root, "results/baf_drift_explain/baf_drift_months.csv")

    def feat(variant: str, name: str) -> pd.Series:
        return df_[(df_.variant == variant) & (df_.feature == name)].iloc[0]

    def month(variant: str, mth: int) -> pd.Series:
        return dm[(dm.variant == variant) & (dm.month == mth)].iloc[0]

    for key, name in [("FourW", "velocity_4w"), ("TwentyFourH", "velocity_24h"),
                      ("SixH", "velocity_6h")]:
        r = feat("Base", name)
        m[f"DriftVel{key}"] = num(r.psi_test, 2)
        m[f"DriftVel{key}Legit"] = num(r.psi_legit, 2)
        m[f"DriftVel{key}Typ"] = num(r.psi_typical_mean, 2)
        m[f"DriftVel{key}TypMax"] = num(r.psi_typical_max, 2)
    for key, name in [("One", "x1"), ("Two", "x2")]:
        r = feat("V", name)
        m[f"DriftX{key}All"] = num(r.psi_test, 4)
        m[f"DriftX{key}Fraud"] = num(r.psi_fraud, 2)
    m["DriftFraudFloor"] = num(feat("V", "x1").noise_floor_fraud, 3)
    test_v = [month("V", 6), month("V", 7)]
    m["DriftVFraudRef"] = num(month("V", 5).mean_score_fraud_mean, 2)
    m["DriftVFraudTest"] = num(sum(r.mean_score_fraud_mean for r in test_v) / 2, 2)
    m["DriftVLegitRef"] = num(month("V", 5).mean_score_legit_mean, 2)
    m["DriftVLegitTest"] = num(sum(r.mean_score_legit_mean for r in test_v) / 2, 2)
    m["DriftVRecallRef"] = num(month("V", 5).recall_mean, 3)
    m["DriftVRecallTest"] = num(sum(r.recall_mean for r in test_v) / 2, 3)
    m["DriftVFprTest"] = num(100 * sum(r.fpr_mean for r in test_v) / 2, 1)

    hm = _csv(root, "results/baf_monitoring/baf_monitoring_harm.csv")
    for v in VARIANTS:  # false-positive rate (%) under the legitimate-population shift, delta = 0.5
        fpr = hm[(hm.variant == v) & (hm.scenario == "benign_d0.5")].fpr.mean()
        m[f"BenignFpr{v}"] = num(100 * fpr, 1)

    # Mathematical constants of the theory section (alpha = 0.05, power = 0.8), not results.
    m["LambdaPsi"] = num(lambda_star(9), 2)
    m["LambdaOne"] = num(lambda_star(1), 2)
    m["LambdaRatio"] = num(lambda_star(9) / lambda_star(1), 1)
    m.update(inference_macros(root))
    m.update(angle_macros(root))
    m.update(twosided_macros(root))
    return m


def inference_macros(root: Path) -> dict[str, str]:
    """Numbers from ``results/baf_inference`` (seed-level inference) and related checks."""
    m: dict[str, str] = {}
    base = "results/baf_inference/"
    hp = _csv(root, base + "headline_paired_power.csv")
    hp = hp[hp.source == "monitoring_headline"]

    def pair(a: str, b: str) -> pd.DataFrame:
        return hp[(hp.detector_a == a) & (hp.detector_b == b)].set_index("variant")

    fa = pair("fwdt_static", "alert_rate")
    for v in VARIANTS:
        m[f"PairDiff{v}"] = num(fa.loc[v].mean_diff, 2)
    m["PairTpLo"] = num(fa.t_p.min(), 2)
    m["PairTpHi"] = num(fa.t_p.max(), 2)
    m["PairSignP"] = num(fa.sign_p.min(), 4)
    m["PairHolmMin"] = num(fa.t_p_holm.min(), 2)
    m["PairPos"] = str(int(fa.n_pos.sum()))
    m["PairTot"] = str(int(fa.n_seeds.sum()))
    da = pair("fwdt_delayed:fresh", "alert_rate")
    m["DelAlertLo"] = num(da.mean_diff.min(), 2)
    m["DelAlertHi"] = num(da.mean_diff.max(), 2)
    sd = pair("fwdt_static", "fwdt_delayed:fresh")
    m["StaticDelLo"] = num(sd.mean_diff.min(), 2)
    m["StaticDelHi"] = num(sd.mean_diff.max(), 2)
    m["StaticDelPos"] = str(int(sd.n_pos.sum()))
    m["StaticDelTot"] = str(int(sd.n_seeds.sum()))

    mc = _csv(root, base + "monitoring_power_mc.csv")
    half = mc.groupby("windows").mc_halfwidth_at_half.first()
    for w, name in [(50, "Fifty"), (100, "Hundred"), (300, "ThreeHundred")]:
        m[f"McHalf{name}"] = num(half.loc[w], 2)

    cp = _csv(root, base + "cost_paired.csv")
    cp = cp[cp.baseline == "fixed"]
    m["CostSeedRows"] = str(len(cp))
    m["CostSeedExcl"] = str(int(((cp.ci_hi < 1) | (cp.ci_lo > 1)).sum()))
    fs = _csv(root, base + "fairness_seed_ci.csv")
    ra = fs[(fs.policy == "retrain_always") & (fs.metric == "abs_fpr_gap_diff")]
    m["FairSeedAbove"] = str(int((ra.ci_lo > 0).sum()))
    m["FairSeedVariants"] = str(len(ra))

    p = _csv(root, "results/baf_monitoring/baf_monitoring_power.csv")
    d = p[p.detector.isin(["fwdt_delayed:fresh", "fwdt_delayed:stale"])]
    wide = d.pivot_table(index=["variant", "seed", "scenario", "pi", "n"], columns="detector",
                         values="power").reset_index()
    wide["same"] = (wide["fwdt_delayed:fresh"] - wide["fwdt_delayed:stale"]).abs() < 1e-9
    mimic = wide.scenario.str.startswith("mimicry")
    m["FreshStaleSameMimicPct"] = num(100 * wide[mimic].same.mean(), 0)
    m["FreshStaleSameOtherPct"] = num(100 * wide[~mimic].same.mean(), 1)

    fa = p.groupby("detector").fa_holdout.mean()
    m["FaHoldoutLo"] = num(100 * fa.min(), 1)
    m["FaHoldoutHi"] = num(100 * fa.max(), 1)

    nat = p[(p.scenario == "natural") & (p.detector == "fwdt_static") & (p.variant == "V")]
    nat = nat.groupby(["pi", "n"]).power.mean()
    m["NatFwdtVLowPiMax"] = num(nat[nat.index.get_level_values("pi") <= 0.01].max(), 2)
    for n_, key in [(1000, "OneK"), (20000, "TwentyK"), (50000, "FiftyK")]:
        m[f"NatFwdtVHigh{key}"] = num(nat.loc[(0.03, n_)], 2)

    card = json.loads((root / "results/data_card.json").read_text(encoding="utf-8"))["variants"]
    counts = [card[v]["monthly"]["5"]["rows"] * card[v]["monthly"]["5"]["fraud_rate"]
              for v in VARIANTS]
    m["ValFraudLo"] = thousands(min(counts))
    m["ValFraudHi"] = thousands(max(counts))
    return m


def angle_macros(root: Path) -> dict[str, str]:
    """Numbers from ``results/baf_fwdt_angle`` (angle between FWDT's weights and the real shift)."""
    m: dict[str, str] = {}
    a = _csv(root, "results/baf_fwdt_angle/fwdt_angle_summary.csv")
    obs = _csv(root, "results/baf_monitoring/baf_nstar.csv")
    obs = obs[(obs.scenario == HEADLINE) & (obs.pi == 0.03) & (obs.detector == "fwdt_static")]
    obs = obs.set_index("variant")
    mim = a[(a.scenario == HEADLINE) & (a.pi == 0.03)].set_index("variant")
    for v in VARIANTS:
        m[f"AngleMimicPred{v}"] = thousands(mim.loc[v].n_pred_median)
        m[f"AngleMimicObs{v}"] = thousands(obs.loc[v].nstar)
    nat = a[a.scenario == "natural"]
    bi = nat[nat.variant.isin(["Base", "IV"])]
    m["AngleNatCosLo"] = num(bi.cos_alarm_mean.min(), 2)
    m["AngleNatCosHi"] = num(bi.cos_alarm_mean.max(), 2)
    m["AngleNatCosSqLo"] = num(bi.cos2_mean.min(), 2)
    m["AngleNatCosSqHi"] = num(bi.cos2_mean.max(), 2)
    ben = a[a.scenario == "benign_d0.5"]
    m["AngleBenignCosLo"] = num(ben.cos_alarm_mean.min(), 2)
    m["AngleBenignCosHi"] = num(ben.cos_alarm_mean.max(), 2)
    nl_ = nat[nat.variant == "Base"]
    m["AngleNatLegitSnr"] = num(nl_.snr_legit_mean.mean(), 3)
    m["AngleNatFraudSnr"] = num(nl_.snr_fraud_mean.mean(), 3)
    null = a[a.scenario == "null_halfA"]
    m["AngleNullNormHi"] = num(null.delta_norm_mean.max(), 3)
    m["AngleNatNormLo"] = num(nat.delta_norm_mean.min(), 3)
    v = nat[nat.variant == "V"].set_index("pi")
    m["AngleVCosLow"] = num(v.loc[0.002].cos_alarm_mean, 2)
    m["AngleVCosHigh"] = num(v.loc[0.03].cos_alarm_mean, 2)
    m["AngleVPredN"] = thousands(v.loc[0.03].n_pred_median)
    two = bi[bi.pi <= 0.01].n_pred_two_sided_median
    m["AngleTwoSidedLo"] = thousands(two.min())
    m["AngleTwoSidedHi"] = thousands(two.max())
    return m


def twosided_macros(root: Path) -> dict[str, str]:
    """Numbers from ``results/baf_fwdt_twosided`` (two-sided FWDT in the monitoring harness)."""
    m: dict[str, str] = {}
    p = _csv(root, "results/baf_fwdt_twosided/baf_monitoring_power.csv")
    two = p[p.detector == "fwdt_static_2s"]
    nat = two[(two.scenario == "natural") & (two.pi == 0.01)]
    mean = nat.groupby(["variant", "n"]).power.mean()
    for n_, key in [(2000, "TwoK"), (5000, "FiveK")]:
        vals = [mean.loc[(v, n_)] for v in ("Base", "IV")]
        m[f"TwoSidedNat{key}Lo"] = num(min(vals), 2)
        m[f"TwoSidedNat{key}Hi"] = num(max(vals), 2)
    m["TwoSidedNatVTwentyK"] = num(mean.loc[("V", 20000)], 2)
    mim = two[(two.scenario == HEADLINE) & (two.pi == 0.03) & (two.n == 20000)]
    mim = mim.groupby("variant").power.mean()
    for v in VARIANTS:
        m[f"TwoSidedMimic{v}"] = num(mim.loc[v], 2)
    ben = two[(two.scenario == "benign_d0.5") & (two.pi == 0.01) & (two.n == 5000)]
    m["TwoSidedBenignMin"] = num(ben.groupby("variant").power.mean().min(), 2)
    return m


def write_macros(m: dict[str, str], path: Path) -> None:
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(m.items())]
    path.write_text(
        "% generated by scripts/10_make_paper_tables.py; do not edit\n" + "\n".join(lines) + "\n",
        encoding="utf-8",
    )


TABLES = {
    "tab_gaussian_slopes": gaussian_slopes,
    "tab_gaussian_theory": gaussian_theory,
    "tab_baseline_compact": baseline_compact,
    "tab_nstar_headline": nstar_headline,
    "tab_power_headline": power_headline,
    "tab_shift_alarm": shift_alarm,
    "tab_adaptive_harm": adaptive_harm,
    "tab_adaptive_power": adaptive_power,
    "tab_cost_headline": cost_headline,
    "tab_fairness_delta": fairness_delta,
    "tab_shap": shap_table,
    "tab_cascade": cascade_table,
    "tab_drift_features": drift_table,
}


def build_all(root: Path, out_dir: Path | None = None) -> list[Path]:
    """Write every table and ``macros.tex`` to ``out_dir`` (default ``results/tables``)."""
    out = out_dir or root / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, fn in TABLES.items():
        path = out / f"{name}.tex"
        path.write_text(fn(root), encoding="utf-8")
        written.append(path)
    mac = out / "macros.tex"
    write_macros(macros(root), mac)
    written.append(mac)
    return written
