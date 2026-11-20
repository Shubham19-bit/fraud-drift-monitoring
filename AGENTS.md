# AGENTS.md — rules for coding agents in this repo

This repo holds a research paper on monitoring fraud-detection models in banking, plus the code for its experiments. The full task plan is in `PLAN.md`. Work through it phase by phase and do not skip the acceptance checks.

## Ground rules
- **Never invent numbers.** Every number in the paper, a README or a figure must come from a file under `results/` that a script in this repo produced. If a result is missing, write `TODO(result)` instead of a guess.
- **Report negative results honestly.** If the proposed method (FWDT) does not beat the baselines, say so in `results/SUMMARY.md` and follow the fallback in PLAN.md Phase 9. Do not tune on the test months to make it win.
- **No test leakage.** BAF months 6–7 (the last two) are test data only. Thresholds, calibration, detector reference windows and hyperparameters use months 0–5 only (train = months 0–4, validation = month 5).
- **Determinism.** Every script takes `--seed` and sets the `numpy`, `random` and LightGBM seeds. Default seeds: `[0, 1, 2, 3, 4]`. Report mean ± SD over seeds and 95% bootstrap CIs where stated.
- **Config-driven.** All experiment settings live in `configs/*.yaml`, not in code. Each run writes its resolved config next to its results.
- **Keep data out of git.** Datasets go in `data/raw/` (gitignored). Never commit CSV/parquet data files or model binaries.
- **Small, testable functions.** Put library code in `src/fraudmon/` and entry points in `scripts/`. Add a pytest for every statistic (PSI, KS wrapper, FWDT, cost model, κ).

## Environment
- Python 3.11. Install with `pip install -r requirements.txt` (or `uv pip install -r requirements.txt`).
- Run tests with `pytest -q`. Tests must pass before you mark a phase done.
- Use Windows/macOS/Linux-portable paths (`pathlib`). The author works on Windows.

## Style
- Type hints, docstrings for public functions, `ruff` clean.
- Figures: matplotlib, saved as both PDF (paper) and PNG (preview) in `results/figures/`. Use colorblind-safe colors, label every axis with units, and add no chart titles inside paper figures (captions go in LaTeX).

## When unsure
Stop and write the question into `results/OPEN_QUESTIONS.md` rather than guessing about data semantics (e.g., what a BAF column means).
