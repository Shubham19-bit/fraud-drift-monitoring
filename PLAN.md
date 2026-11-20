# PLAN.md — Revised research plan

**Working title:** *When Drift Monitors Go Blind: Prevalence-Aware Detection of Fraud Mimicry in Banking ML, with a Cost-Aware Control–Governance Map*

**Status of this repo:** The old synthetic experiment code (`synthetic_validation/`, Node.js) is **not available** and is being rebuilt from scratch in Python. The only part kept from it is the Gaussian generator, which is fully specified in the old manuscript (Table V; reproduced in §Phase 2). Old HTML/PDF manuscripts go in `legacy/` for reference only.

**Why this plan exists:** The paper was rejected at IEEE UEMCON 2026 (paper #1571338879). The reviewers asked for (1) empirical validation of the taxonomy and mapping, (2) clear novelty over MITRE ATLAS, NIST AI RMF and Microsoft's failure modes, (3) engagement with modern drift-detection and SHAP-critique literature, (4) real data instead of a toy PSI example, and (5) quantified operational costs. Every phase below answers one or more of those points.

---

## 0. Contributions this plan is designed to produce

| ID | Contribution | Evidence that must exist before the paper claims it |
|---|---|---|
| C1 | **Scaling law.** For a fraud-only shift, PSI/KS sensitivity on input features falls like π² (π = fraud prevalence); minimum detectable window size n* ∝ (B−1)/(π²·D). | Derivation in `docs/theory.md`; a log-log plot of n* against π with fitted slope ≈ −2 on the Gaussian generator **and** on BAF (Phase 2 + Phase 5). |
| C2 | **Method: Fraud-Weighted Drift Test (FWDT).** A prevalence-aware, label-delay-aware test that targets fraud-region change and absorbs benign legitimate-customer shift. | Higher detection power than PSI, KS, MMD, C2ST, BBSD and alert-rate tests at equal false-alarm rate on BAF, plus a lower false-alarm rate under benign shift (Phase 5–6). |
| C3 | **Cost- and fairness-aware evaluation** of banking controls (drift-triggered retraining, thresholds, cascade). | Expected-cost curves and age-group FPR ratios on BAF variants (Phase 7). |
| C4 | **Validated taxonomy + framework gap analysis** (ATLAS, NIST AI RMF 1.0, NIST CSF 2.0, RBI FREE-AI). | Cohen's κ from two independent coders on ≥30 real incidents, plus a coverage/gap matrix (Phase 8; done by humans, scripted analysis). |

**Novelty check (Phase 1) can change these claims.** If prior work already proposes an equivalent of FWDT, C2 becomes "we evaluate X on banking data" and C1 + C3 carry the paper.

---

## 1. Repository layout (create in Phase 0)

```
.
├── AGENTS.md
├── PLAN.md
├── README.md                  # rewrite at the end (Phase 10)
├── requirements.txt
├── pyproject.toml             # ruff + pytest config, package = fraudmon
├── configs/
│   ├── gaussian.yaml
│   ├── baf_baseline.yaml
│   ├── baf_monitoring.yaml
│   ├── baf_adaptive.yaml
│   ├── baf_cost_fairness.yaml
│   └── second_dataset.yaml
├── data/
│   ├── raw/                   # gitignored; BAF CSVs etc.
│   └── processed/             # gitignored; parquet caches
├── src/fraudmon/
│   ├── __init__.py
│   ├── data/{baf.py, gaussian.py, ulb.py, ieee_cis.py}
│   ├── models.py              # logistic + LightGBM wrappers, thresholding
│   ├── metrics.py             # recall@FPR, AP, FPR ratio, bootstrap CI
│   ├── attacks.py             # mimicry + adaptive attacker
│   ├── streams.py             # window sampler with controlled prevalence
│   ├── detectors/
│   │   ├── base.py            # Detector interface: fit(ref) / score(window) / threshold
│   │   ├── psi.py, ks.py, mmd.py, c2st.py, bbsd.py, alert_rate.py
│   │   ├── fwdt.py            # proposed method
│   │   └── labelled.py        # delayed-label performance monitor
│   ├── cost.py
│   ├── fairness.py
│   ├── explain.py             # SHAP stability
│   └── plotting.py
├── scripts/
│   ├── 00_check_data.py
│   ├── 01_gaussian_scaling.py
│   ├── 02_baf_baseline.py
│   ├── 03_baf_monitoring.py
│   ├── 04_baf_adaptive.py
│   ├── 05_cost_fairness.py
│   ├── 06_shap_stability.py
│   ├── 07_cascade_cost.py
│   ├── 08_second_dataset.py
│   ├── 09_taxonomy_kappa.py
│   └── make_figures.py
├── docs/
│   ├── theory.md
│   ├── related_work_notes.md
│   └── novelty_check.md
├── annotation/                # Phase 8 human coding
│   ├── codebook.md
│   ├── incidents.csv
│   ├── coder_A.csv, coder_B.csv
│   └── framework_matrix.csv
├── results/                   # committed: small CSV/JSON + figures only
├── paper/                     # IEEEtran LaTeX
│   ├── main.tex, refs.bib, sections/*.tex, figures/ -> ../results/figures
└── legacy/                    # old HTML/PDF manuscripts, reviews (no Gmail exports)
```

`requirements.txt`: `numpy pandas pyarrow scipy scikit-learn lightgbm shap matplotlib pyyaml tqdm pytest ruff alibi-detect` (if `alibi-detect` fails to install on Windows, implement MMD in numpy with an RBF kernel and median heuristic. That is fine and preferred for transparency.) Optional: `nannyml` for the CBPE baseline.

---

## Phase 0 — Setup (½ day)

1. Move old manuscripts and review text into `legacy/`. Delete the Gmail PDF/TXT from the repo; keep the review text only in `legacy/reviews.md`, without email addresses.
2. Create the layout above, `requirements.txt`, `pyproject.toml`, `.gitignore` (`data/`, `*.parquet`, `*.pkl`, `.venv/`, `__pycache__/`).
3. Add a `Detector` base class:
   ```python
   class Detector(Protocol):
       name: str
       def fit(self, ref_X, ref_scores, ref_y) -> None: ...
       def statistic(self, win_X, win_scores) -> float: ...   # larger = more drift
   ```
   Thresholds are **not** set inside detectors. Phase 5 calibrates every detector to the same false-alarm rate on null windows.

**Accept when:** `pytest -q` runs (empty tests OK) and `ruff check .` passes.

---

## Phase 1 — Literature and novelty check (human + agent, 2–3 days, parallel with Phase 2)

Write findings into `docs/related_work_notes.md` (one paragraph per paper: claim, method, data, relevance) and a verdict into `docs/novelty_check.md`.

**Must-read anchors**
- Rabanser, Günnemann, Lipton, "Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift," NeurIPS 2019 (arXiv 1810.11953): BBSD, MMD, C2ST baselines.
- Lipton, Wang, Smola, "Detecting and Correcting for Label Shift with Black Box Predictors," ICML 2018: theory behind output monitoring.
- Hinder, Vaquet, Hammer, "Adversarial Attacks for Drift Detection," 2024: drift built to evade detectors.
- Jesus et al., "Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation," NeurIPS 2022 Datasets & Benchmarks (arXiv 2211.13358): the BAF dataset.
- Dal Pozzolo et al., credit-card fraud with concept drift and verification latency (IEEE TNNLS 2018 / Expert Systems 2014).
- Cartella et al., "Adversarial Attacks for Tabular Data: Application to Fraud Detection and Imbalanced Data," 2021 (arXiv 2101.08030).
- Slack et al. 2020 (fooling SHAP); Lundberg & Lee 2017 (SHAP); Yurdakul & Naranjo 2020 (PSI statistics).
- Governance: NIST AI RMF 1.0, NIST CSF 2.0, MITRE ATLAS, RBI FREE-AI committee report (Aug 2025), EU AI Act (Annex III, which excludes fraud detection from the creditworthiness high-risk category; verify wording).

**Search strings (Google Scholar, Semantic Scholar, arXiv)**
- `"class-conditional" drift detection`
- `drift detection "imbalanced" OR "minority class" OR "rare class"`
- `"label shift" "black box shift" detection`
- `"weighted" two-sample test "likelihood ratio" "distribution shift"`
- `fraud "concept drift" "delayed labels" OR "verification latency"`
- `"population stability index" "sample size" OR "power"`
- `"performance estimation" "without labels" confidence-based`
- `"alert budget" OR "investigator capacity" fraud detection cost-sensitive`

**Decision rule (write it in `novelty_check.md`)**
- If a published test matches FWDT closely (likelihood-ratio-weighted, label-delay-aware residual test for minority-class drift), rename C2 to "first evaluation of [X] on banking fraud under adaptive mimicry" and cite it.
- If no explicit π² sample-size result for PSI/KS exists, keep C1 as a stated contribution.

---

## Phase 2 — Theory and Gaussian sanity check (2 days)

### 2a. Derivation → `docs/theory.md`
Write it out with every step:
1. Mixture model p = (1−π) f₀ + π f₁. Fraud-only shift f₁ → f₁′ gives Δp = π (f₁′ − f₁).
2. PSI on B bins: PSI(p, q) = Σ (q_b − p_b) ln(q_b / p_b) ≈ Σ (q_b − p_b)² / p_b for small changes (second-order expansion; state the condition).
3. So PSI_signal ≈ π² · χ²(f₁′ ‖ f₁ ; weighted by 1/p_b) =: π² D.
4. Under no drift, with reference size N and window n, E[PSI] ≈ (B − 1)(1/n + 1/N) (chi-square approximation; cite Yurdakul & Naranjo 2020 and check that the formula matches theirs).
5. Detectability: π² D > c · (B − 1)/n ⇒ **n* ≈ c (B − 1) / (π² D)**. State c for a 5% false-alarm, 80% power target.
6. Contrast: an alert-rate (two-bin, score-based) test has signal π · Δrecall in the alert rate, so its required n scales like 1/(π Δrecall)² · r(1 − r), where r is the alert rate. Show when this beats PSI.
7. FWDT (Phase 4): derive its signal-to-noise ratio and show the optimal linear weights are w_b ∝ (f₁′_b − f₁_b)/p_b. Because f₁′ is unknown, approximate with the reference likelihood ratio direction.

### 2b. Gaussian generator (port from old paper, Table V) → `src/fraudmon/data/gaussian.py`
Y ~ Bernoulli(π); Z, A, E₁…E₇ ~ N(0,1) i.i.d.; m = 1 (stable) or m = 0.35 (mimicry).
```
X1 = 0.45 Z + E1 + 0.70 m Y      X5 = 0.30 A + E5 + 0.85 Y
X2 =          E2 + 1.20 m Y      X6 =          E6 + 0.70 Y
X3 = 0.35 Z + E3 + 0.90 m Y      X7 = 0.35 A + E7 + 0.60 Y
X4 =          E4 + 1.15 m Y
```
Benign shift: add +0.90 to X1 and +0.60 to X4 for both classes.

### 2c. Experiment `scripts/01_gaussian_scaling.py`
- π ∈ {0.002, 0.005, 0.01, 0.02, 0.05, 0.1}; window n ∈ {500, 1k, 2k, 5k, 10k, 20k, 50k, 100k, 200k, 500k}; reference N = 200k; B = 10 deciles with 0.5 pseudocount; 500 null and 500 mimicry windows per cell; 5 seeds.
- Detectors: PSI on X1, max-PSI over X1..X7, KS on X1, alert-rate test on a logistic model's scores.
- For each (detector, π), find n* = the smallest n with power ≥ 0.8 at a 5% false-alarm rate (threshold from the null windows' 95th percentile).
- Output: `results/gaussian_scaling.csv`, and figure `fig_scaling_gaussian.pdf` (log-log n* vs π, one line per detector, plus the theory line).

**Accept when:** the fitted log-log slope for PSI is in [−2.3, −1.7] and agrees with the theory line within a factor of 2. If not, find out why and fix the theory or the code; never adjust the plot to fit.

---

## Phase 3 — Data: BAF (main dataset) (1 day)

**Download (the human does this; it needs a Kaggle account and API token):**
```
pip install kaggle
kaggle datasets download -d sgpjesus/bank-account-fraud-dataset-neurips-2022 -p data/raw --unzip
```
Source: https://github.com/feedzai/bank-account-fraud (paper and datasheet in its `documents/` folder). Check the repo's LICENSE before redistributing anything.

Known facts (verify in `scripts/00_check_data.py` and record the actual values in `results/data_card.json`):
- Six files: Base + Variants I–V, about 1M rows each, 30 features, label `fraud_bool`, a `month` column with 8 months (expected 0–7).
- Fraud ≈ 1% overall; prevalence varies by month.
- Protected attribute: `customer_age` (binarize at ≥ 50). `income` and `employment_status` are also present.
- Several columns use −1 as a missing-value sentinel (e.g. `prev_address_months_count`, `bank_months_count`, `session_length_in_minutes`, `intended_balcon_amount`). Confirm against the datasheet; add missing-indicator columns.
- Categorical columns (expected: `payment_type`, `employment_status`, `housing_status`, `source`, `device_os`) → LightGBM native categorical; one-hot for logistic.
- `proposed_credit_limit` is the loss proxy for the cost model (Phase 7). If its semantics are unclear, also report results with a constant loss per fraud.

**Splits (fixed, all phases):** train = months 0–4, validation = month 5, test = months 6–7. This matches the BAF paper's protocol (train on the first 6 months, test on the last 2), with month 5 held out for calibration.

`src/fraudmon/data/baf.py`: `load_baf(variant: str) -> pd.DataFrame` with parquet caching, plus `split_by_month(df) -> (train, val, test)`.

**Accept when:** `00_check_data.py` prints rows, columns, monthly fraud rate and age-group shares for every variant, and writes them to `results/data_card.json`.

---

## Phase 4 — Baselines + FWDT implementation (3 days)

### 4a. Models (`scripts/02_baf_baseline.py`)
- Logistic regression (standardized, class_weight="balanced") and LightGBM (tune on validation with ≤ 30 random-search trials; record the chosen params).
- Report on test: recall at 1% FPR, recall at 5% FPR (the BAF standard), AP, and the FPR ratio (age < 50 vs ≥ 50) at the 5%-FPR threshold. Thresholds are set on validation.
- All six variants × 5 seeds → `results/baf_baseline.csv` + LaTeX table `results/tables/baseline.tex`.

**Accept when:** LightGBM recall at 5% FPR on Base is roughly in line with the BAF paper's reported range. Write the comparison into `results/SUMMARY.md`; if it is far off, investigate preprocessing first.

### 4b. Detectors (`src/fraudmon/detectors/`)
Each detector is fit on reference = validation month 5 (features and model scores), then scores test windows.

| Name | Input | Statistic |
|---|---|---|
| `psi_max` | each numeric feature, decile bins of the reference | max PSI over features |
| `ks_bonf` | each numeric feature | min p-value (Bonferroni) → use −log p |
| `mmd` | standardized numeric features, subsample ≤ 2k | MMD² with RBF kernel, median-heuristic bandwidth |
| `c2st` | all features | AUC of a LightGBM classifier telling reference from window (CV) − 0.5 |
| `bbsd_ks` | model score | KS statistic on the score distribution |
| `alert_rate` | model score ≥ τ (5%-FPR threshold) | two-sided binomial z for the alert rate against the reference |
| `fwdt` | model score bins (+ optional delayed labels) | see below |
| `labelled` | delayed labels | recall drop z-test once labels for the window arrive (delay parameter d) |

### 4c. FWDT — Fraud-Weighted Drift Test (`detectors/fwdt.py`)
Reference quantities from the labelled validation month, on K score bins (default K = 20, quantile bins of the reference score):
- f₀_b, f₁_b = legitimate and fraud bin proportions; π₀ = reference prevalence; p_b = (1 − π₀) f₀_b + π₀ f₁_b.

Two variants, both to be evaluated:

**FWDT-static (no labels needed):**
- Weights w_b = (f₁_b − f₀_b) / p_b, normalized so Σ w_b² p_b = 1. This targets the direction "fraud mass moves toward legitimate-looking scores."
- Statistic T = Σ_b w_b (q_b − p_b), where q is the window's bin proportions.
- Null variance: Var(T) = (1/n) [Σ w_b² p_b − (Σ w_b p_b)²] (multinomial). Report z = T / √Var. One-sided (mimicry lowers fraud scores) **and** two-sided versions.

**FWDT-delayed (uses labels that arrive after delay d):**
- Re-estimate the legitimate reference f₀_b^recent from the most recent window whose labels have arrived (verified legitimate transactions), and π̂ from the same window.
- Expected window bins under "fraud unchanged": p̃_b = (1 − π̂) f₀_b^recent + π̂ f₁_b.
- Statistic: residual r_b = q_b − p̃_b; T = Σ w_b r_b with w as above computed from p̃; variance as above plus the estimation variance of f₀^recent (derive it in theory.md or bootstrap it).
- Intended property: benign legitimate-customer shift is absorbed by f₀^recent, so no alarm, while a fraud-only shift still alarms.

Unit tests (`tests/test_fwdt.py`):
- Under data drawn exactly from p, z ~ N(0,1): mean ≈ 0 and SD ≈ 1 over 2,000 simulations.
- Under a planted fraud-only shift on the Gaussian generator, FWDT power ≥ PSI power at the same n.
- Under a planted legitimate-only shift, FWDT-delayed false-alarm rate ≤ 7% at a nominal 5%.

**Accept when:** all tests pass and the Gaussian check (re-run `01_gaussian_scaling.py` with FWDT added) shows the expected ordering. If FWDT does **not** beat alert_rate on Gaussian data, record that in `results/SUMMARY.md` before moving on.

---

## Phase 5 — Main monitoring experiment on BAF (4 days) → C1, C2

`scripts/03_baf_monitoring.py`, config `configs/baf_monitoring.yaml`.

**Stream construction (`streams.py`):** draw windows of size n from the test pool (months 6–7), controlling prevalence by sampling fraud and legitimate rows separately with replacement at the target π.

**Scenarios (applied to test windows only):**
1. `null`: no change. Used to calibrate each detector's threshold to a 5% false-alarm rate; also take ¼ of null windows from month 5 to check false alarms carry over.
2. `natural`: months 6–7 as they are (real temporal drift). Use Variants IV and V, which have built-in time-varying bias, as additional natural-shift cases.
3. `mimicry(α, k)`: for fraud rows only, move the k most important features (LightGBM gain, computed on train) toward the legitimate distribution: numeric x′ = x + α (Q_legit(u) − x), where u is the row's own quantile rank; categorical values are replaced with a draw from the legitimate distribution with probability α. Grid α ∈ {0.25, 0.5, 0.75, 1.0}, k ∈ {3, 5, 10}.
4. `benign(δ)`: the same transform applied to legitimate rows only (models a change in customer behavior), δ ∈ {0.25, 0.5}. A good detector of *fraud* drift should alarm less here, or the paper must argue it should alarm.

**Grid:** π ∈ {0.002, 0.005, 0.01, 0.03}; n ∈ {1k, 2k, 5k, 10k, 20k, 50k}; 300 windows per cell; 5 model seeds; variants Base, IV and V.

**Outputs**
- `results/baf_monitoring_raw.parquet` (gitignored if > 50 MB; commit an aggregated CSV)
- `results/baf_monitoring_power.csv`: power at 5% false alarm per (detector, scenario, π, n)
- `results/baf_nstar.csv`: n* for 80% power per (detector, scenario, π)
- The recall drop actually caused by each mimicry setting (so power is linked to real harm)

**Figures**
- `fig_nstar_vs_prevalence_baf.pdf`: log-log n* vs π for mimicry (α = 0.5, k = 5), one line per detector, with the C1 theory slope shown as a dashed line.
- `fig_power_vs_window.pdf`: power vs n at π = 0.01.
- `fig_benign_false_alarm.pdf`: alarm rate under benign shift per detector.
- `fig_power_vs_harm.pdf`: detection power against recall drop. Shows which detectors catch *harmful* drift.

**Accept when:** the files exist, every number in them is regenerated by one command (`python scripts/03_baf_monitoring.py --config configs/baf_monitoring.yaml`), and `results/SUMMARY.md` states in plain words (a) whether the PSI slope supports C1 on real data and (b) where FWDT ranks.

---

## Phase 6 — Adaptive attacker (2 days) → strengthens C2

`scripts/04_baf_adaptive.py`.
- **Threat model:** the attacker controls fraudulent applications, knows which input features are monitored (the PSI/KS set), and has a feature budget k.
- **Attacker A (monitor-aware):** perturbs only *unmonitored* features plus monitored features within a band that keeps each feature's PSI contribution below the alarm threshold (greedy over features sorted by importance).
- **Attacker B (model-aware):** greedy per-row search that lowers the LightGBM score using legitimate-quantile substitutions, budget k features.
- Report evasion rate (fraud scored below threshold), recall drop, and detection power of each detector at π = 0.01, n ∈ {5k, 20k}.
- Expected story to *test*, not assume: input monitors can be evaded, while detectors working on scores (BBSD, alert-rate, FWDT) cannot be evaded without also giving up the recall drop the attacker wants. Report it either way.

---

## Phase 7 — Cost, fairness, SHAP, cascade (3 days) → C3, answers R2/R3

### 7a. Cost model (`cost.py`, `scripts/05_cost_fairness.py`)
For a window: **Cost = Σ_FN L_i + c_f · FP + c_q · max(0, alerts − K)**
- L_i = `proposed_credit_limit` of a missed fraud application (also run with constant L).
- c_f = friction/review cost per false positive; K = analyst capacity per window; c_q = backlog penalty.
- Sweep c_f/L̄ ∈ {0.001, 0.01, 0.05} and K ∈ {0.5%, 1%, 2%} of window size. Report sensitivity; never present one setting as "the" answer.
- Compare policies: fixed threshold; cost-optimal threshold (chosen on validation); retrain-on-alarm triggered by each detector (retrain LightGBM on the latest labelled months with delay d = 1 month).
- Figure `fig_cost_by_policy.pdf`.

### 7b. Fairness (`fairness.py`)
- On Variants II, III and V: FPR ratio (age ≥ 50 vs < 50) and recall per group, before and after drift-triggered retraining.
- Question to answer: does drift-triggered retraining widen or narrow the gap? Report it as found.

### 7c. SHAP stability (`explain.py`, `scripts/06_shap_stability.py`)
- 10 bootstrap retrains of LightGBM; TreeSHAP on a fixed 2k test sample.
- Report the top-10 feature Jaccard overlap and mean Kendall τ of feature rankings across retrains, and per-row attribution change under small input perturbations (numeric ±1% quantile moves).
- Purpose: one number that answers R1's "SHAP instability" point.

### 7d. Cascade cost (`scripts/07_cascade_cost.py`)
- Gate = logistic regression on the 5 cheapest features (threshold for 99% fraud retention on validation); stage 2 = LightGBM.
- Measure end-to-end recall at 5% FPR, the share passed to stage 2, and wall-clock per 100k rows (median of 20 runs after 5 warm-ups; report CPU model and Python/LightGBM versions).
- Keep the cascade in the paper only if the result is interesting (e.g., a real speedup or a clear recall cost). Otherwise move it to the appendix.

---

## Phase 8 — Taxonomy and governance validation (humans do the coding; agent writes the tooling) (2 weeks elapsed, parallel) → C4

1. `annotation/codebook.md`: definitions and one example each for domain, asset, cause, mechanism, outcome, banking consequence, risk dimension (D/M/S/G, multi-label), and control.
2. `annotation/incidents.csv`: ≥ 30 real cases with source URLs, from the AI Incident Database (incidentdatabase.ai), MITRE ATLAS case studies, and public bank-security incident and enforcement reports. Prefer finance-related ones; record selection criteria.
3. Two co-authors code all cases independently into `coder_A.csv` and `coder_B.csv`, then resolve disagreements into `adjudicated.csv`.
4. `scripts/09_taxonomy_kappa.py`: Cohen's κ per field (Krippendorff's α for multi-label fields), with bootstrap CIs; a confusion table for the field with the lowest agreement.
5. `annotation/framework_matrix.csv`: rows = adjudicated scenarios; columns = ATLAS technique ID, AI RMF subcategory, CSF 2.0 subcategory, RBI FREE-AI recommendation number; cell = direct / partial / none + a one-line rationale. Pin the framework versions.
6. Script output: counts of scenarios with **no** measurable control in any framework (gaps), and a list of conflicts (e.g., data minimization vs logging scoring inputs). This table is C4.
7. Optional: 5–8 external practitioners rate 15 mapping rows (direct/partial/none); report agreement with the authors.

---

## Phase 9 — Second dataset + decision point (2 days)

`scripts/08_second_dataset.py`. Re-run Phase 5 (smaller grid: π at its natural value plus 2 subsampled levels; n ∈ {2k, 10k, 50k}; mimicry α = 0.5, k = 5) on **one** of:
- ULB credit-card fraud (`kaggle datasets download -d mlg-ulb/creditcardfraud`): 284,807 transactions, 492 fraud (~0.17%), PCA features. A stress test for very low π.
- IEEE-CIS Fraud Detection (Kaggle competition; accept the rules first): time-ordered by `TransactionDT`, has `TransactionAmt` for the cost model.

Optional third source for richer synthetic streams with customer/terminal histories: the Fraud Detection Handbook simulator, https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook.

**Decision point — write the outcome into `results/SUMMARY.md`:**
- **A. FWDT wins on BAF and the second dataset** → paper = C1 + C2 + C3 (+ C4). Target an applied ML-security/finance venue (ACM ICAIF, ACM AISec workshop, IEEE TrustCom) or an IEEE conference.
- **B. FWDT ≈ alert_rate/BBSD** → drop "new method"; present FWDT as a principled weighting of output monitoring. Paper = C1 + empirical comparison + C3 + C4.
- **C. Scaling law fails on real data** → investigate (feature dependence, categorical features). The paper becomes an empirical study of monitor blind spots on BAF. Still answers all reviewer points.

---

## Phase 10 — Paper (1–2 weeks)

LaTeX with IEEEtran (`paper/`). Every number is pulled from `results/` (`\input{}` generated `.tex` tables; no hand-typed results).

**Structure (~8 pages IEEE conference format)**
1. **Introduction**: the problem (drift monitors guard bank fraud models; fraud is rare; attackers adapt), contributions C1–C4 in one sentence each, headline numbers.
2. **Related work**: drift detection (Rabanser, Lipton, Hinder), fraud under drift (Dal Pozzolo), adversarial tabular attacks, SHAP critiques, AI-security taxonomies (ATLAS, Microsoft failure modes) and governance frameworks. End with a table: what each prior work covers vs this paper.
3. **Problem setup and theory (C1)**: mixture model, PSI expansion, n* result, the alert-rate contrast, FWDT derivation.
4. **Method (C2)**: FWDT-static and FWDT-delayed, algorithm box, complexity.
5. **Experimental setup**: BAF + second dataset, splits, models, attacks, detectors, calibration, cost model.
6. **Results**: scaling (Gaussian + BAF), detector power and n*, benign false alarms, adaptive attacker, cost and fairness, SHAP stability (short), cascade (short or appendix).
7. **Governance mapping and taxonomy validation (C4)**: κ, gap matrix, what is banking-specific (capacity constraints, label delay, customer-access harm, RBI FREE-AI).
8. **Limitations** (one section only; no disclaimers scattered elsewhere).
9. **Conclusion.**

**Explicit fixes for the old reviews:** name the four domains wherever they appear; spell CPG correctly (not "CGP"); no stray LaTeX (`SOC~2`) in plain text; describe the literature process honestly (not "systematic" unless Phase 1 used PRISMA).

---

## Timeline (single student, part-time; adjust)

| Week | Work |
|---|---|
| 1 | Phase 0, 1 (start), 2, 3 |
| 2 | Phase 4 |
| 3 | Phase 5 |
| 4 | Phase 6, 7 |
| 5 | Phase 9 + decision; Phase 8 coding in parallel since week 2 |
| 6–7 | Phase 10 writing, internal review, submission |

## Things only the human can do
- Kaggle downloads (API token) and accepting the IEEE-CIS competition rules.
- Phase 1 reading and the novelty verdict (the agent can draft summaries; a human confirms).
- Phase 8 incident coding by two co-authors, plus any external experts.
- Choosing the venue and checking its page limit and template.
