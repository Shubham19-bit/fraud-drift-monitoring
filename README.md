# Monitoring Banking Fraud Models under Mimicry and Drift

## Why I built this
Banks watch their fraud-detection models with drift alarms such as the population stability index (PSI), KS tests and alert-rate dashboards. These alarms were designed for the whole customer population moving. Fraud is different: it is rare, and fraudsters adapt. When they start to **imitate legitimate customers** ("mimicry"), the model quietly misses more fraud, yet the overall data barely changes, because fraud is only about 1% of applications.

A missed fraud is paid for in losses, while a false alarm only costs analyst time. So the question that matters for a bank's model-risk controls is: **would the monitors even notice?** This project measures how large a window each monitor needs to catch mimicry, and proposes a test aimed at it.

## Key findings
- **Mimicry hurts the model silently.** On the Bank Account Fraud (BAF) benchmark (1M account applications, 1.10% fraud), mimicry of five features lowers fraud recall at a fixed threshold by **0.161 to 0.247** (absolute).
- **Standard monitors miss it.** PSI, KS, MMD, a classifier two-sample test (C2ST) and a black-box score test (BBSD) **never reach 80% detection power** at 3% fraud prevalence, even with **50,000 applications**, in any of three dataset variants.
- **Why: a 1/π² scaling law.** For a change confined to fraud, the window a population-level, first-moment monitor needs grows like **π⁻²**, where π is fraud prevalence. A synthetic generator reproduces this with pooled log-log slopes of −2.27 to −1.84. A monitor that reads delayed labels scales as π⁻¹.
- **A targeted test: FWDT (Fraud-Weighted Drift Test).** It weights model-score bins by the direction fraud moves when it mimics. It reaches 80% power within **5,596 to 13,335 applications** and is the most sensitive label-free monitor here. It is ahead of the alert-rate test in every seed at the headline setting, but with five seeds **the difference is not statistically significant**.
- **Practical reading:** no single monitor covers both mimicry and natural drift. FWDT is nearly blind to natural drift by design, so run a population monitor *and* a directional score monitor, and confirm alarms with delayed labels.
- In one simulated cost study, drift-triggered retraining changes operating cost by at most 3.4% (test months 6–7).

## Data
[Bank Account Fraud (BAF) dataset suite](https://github.com/feedzai/bank-account-fraud) (Jesus et al., NeurIPS 2022): six variants of 1,000,000 account-opening applications over eight months. BAF is a privacy-preserving benchmark generated from real bank data. Months 0–4 are used for training, month 5 for validation and calibration, and months 6–7 for testing. The data is not stored in this repo; `scripts/download_baf.py` downloads it (requires Kaggle credentials).

## Method
- **Model:** LightGBM (logistic regression as a reference), alert threshold at 5% false-positive rate on month 5.
- **Scenarios:** fraud mimicry (fraud rows move a fraction *t* toward the legitimate distribution on the top-*k* features), a legitimate-population shift, and natural drift in the test months; attacker variants (naive, monitor-aware, model-aware white-box).
- **Detectors:** PSI, KS (Bonferroni), MMD, C2ST, BBSD, alert rate, FWDT-static, FWDT-delayed, and a labelled monitor as an upper reference.
- **Evaluation:** windows of 1k–50k applications at prevalence 0.2%–3%, five seeds, alarm thresholds at the 95th percentile of null windows; the smallest window with ≥80% power (n*) is reported.

## Repository layout
| Path | Contents |
|---|---|
| `src/fraudmon/` | Detectors (incl. FWDT), streams and attacks, models, experiments |
| `scripts/` | Numbered pipeline: data check, Gaussian scaling, BAF baseline, monitoring, adaptive retraining, cost and fairness, tables |
| `configs/` | YAML configuration for every experiment |
| `notebooks/` | Experiment notebooks (Gaussian scaling, BAF baseline, monitoring, adaptive, cost) |
| `results/` | Saved outputs used for the paper tables |
| `tests/` | Unit tests for detectors, streams, metrics and experiments |
| `paper/`, `overleaf/` | Manuscript source |
| `docs/theory.md` | Derivation of the scaling law and FWDT |

## Run it
```bash
pip install -e .
pip install -r requirements.txt
python scripts/download_baf.py          # needs Kaggle credentials
python scripts/01_gaussian_scaling.py   # scaling law on synthetic data
python scripts/02_baf_baseline.py
python scripts/03_baf_monitoring.py
pytest
```

## Limitations
- All real-data results come from one benchmark (BAF); the π⁻² law is confirmed on synthetic data, not on BAF.
- Five seeds per setting: no comparison can reach significance by an exact sign test, so differences within seed variation are reported as ties.
- Thresholds are set on month 5, and the test months have a higher fraud rate, so realised false-positive rates (5.6–6.2%) exceed the 5% target.
