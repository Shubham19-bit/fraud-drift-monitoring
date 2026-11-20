import numpy as np
import pandas as pd

from fraudmon.plotting import fig_adaptive_detection, fig_fwdt_angle


def _angle_summary() -> pd.DataFrame:
    rows = []
    for variant in ("Base", "IV", "V"):
        for scenario, base in (("natural", -0.6), ("mimicry_a0.5_k5", 0.9), ("null_halfA", 0.0)):
            for pi in (0.002, 0.01, 0.03):
                rows.append({"variant": variant, "scenario": scenario, "pi": pi,
                             "cos_alarm_mean": base, "cos_alarm_std": 0.05})
    return pd.DataFrame(rows)


def test_angle_figure_has_one_line_per_variant_and_scenario_and_no_title():
    fig = fig_fwdt_angle(_angle_summary())
    ax = fig.axes[0]
    assert len(ax.get_legend_handles_labels()[1]) == 6  # natural and mimicry for 3 variants
    assert ax.get_title() == ""  # AGENTS.md: no titles inside paper figures
    assert "$\\pi$" in ax.get_xlabel() or "pi" in ax.get_xlabel()
    assert ax.get_xscale() == "log"
    assert [t.get_text() for t in ax.get_xticklabels()] == ["0.002", "0.01", "0.03"]
    assert ax.get_ylim() == (-1.0, 1.0)


def test_adaptive_figure_shows_one_fwdt_delayed_bar_group():
    rows = []
    for variant in ("Base", "IV"):
        for attacker in ("naive mimicry", "model-aware"):
            for det in ("alert_rate", "fwdt_delayed:fresh", "fwdt_delayed:stale", "psi_max"):
                rows.append({"variant": variant, "attacker": attacker, "k": 5, "n": 20000,
                             "detector": det, "power_mean": 0.5, "power_sd": 0.1})
    fig = fig_adaptive_detection(pd.DataFrame(rows), 5, 20000)
    labels = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert labels == ["Alert rate", "FWDT-delayed (fresh)", "PSI (max over features)"]
    assert np.isfinite([p.get_height() for p in fig.axes[0].patches]).all()
