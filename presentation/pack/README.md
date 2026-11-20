# Presentation pack

Everything here is copied from `results/` of the project; nothing was recomputed or edited.

- `slides_content.md`: slide-by-slide content (start here).
- `agent_prompt.md`: the instruction for the slide-making agent.
- `figures/`: PNG and PDF versions of every figure. No figure has a title inside the image.
- `tables/`: each table as `.tex` (as in the paper) and `.csv` (cleaned for slides).

## Figure guide

| File | What it shows | Panels (left to right) | Use on slide |
|---|---|---|---|
| `fig_scaling_gaussian` | Window needed vs fraud rate, simulated data | single | 13 |
| `fig_power_vs_window` | Detection power vs window size, 1% fraud, mimicry | Base, IV, V | 15 |
| `fig_power_vs_harm` | Detection power vs recall lost to mimicry | single | Appendix |
| `fig_benign_false_alarm` | Alarm rate under harmless customer change | single | 16 |
| `fig_adaptive_detection` | Detection power per attacker | Base, IV, V | 17 |
| `fig_nstar_vs_prevalence_baf` | Window needed vs fraud rate on BAF | Base, IV, V | Appendix (x-axis tick labels overlap) |
| `fig_cost_by_policy` | Cost per policy | Base, II, III, V | not used (bars all near 1) |
| `fig_cost_sensitivity` | Cost across 18 settings | Base, II, III, V | Appendix only (very wide) |

Detector names in figures: `alert_rate`, `bbsd_ks`, `c2st`, `fwdt_delayed:fresh|stale`, `fwdt_static`,
`ks_bonf` (KS), `labelled`, `mmd`, `psi_max` (PSI). In the paper the two FWDT-delayed variants give
identical results.
