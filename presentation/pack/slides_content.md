# Slide content: "When Drift Monitors Go Blind"

Flow: **Buildup → What we had → What we did → What we got → Limits and take-aways.**
Audience: a professor; plain language; the story is data analysis, not maths.
Every number below comes from `results/` (the pack's `tables/*.csv` and `figures/`). Items marked
**[CHECK]** need a quick verification before presenting.

Panel order in every multi-panel figure: **left to right = Base, IV, V** (cost figures: Base, II, III, V).
No figure has an in-image title, so put the title on the slide.

---

## SECTION A: BUILDUP

### Slide 1: Title
- **Title:** When Drift Monitors Go Blind: Detecting Fraud Mimicry in Banking Fraud Models
- Subtitle: how large a window does a bank's monitor need before it notices fraud has started to look legitimate?
- Author / affiliation / date: [CHECK: the paper still has placeholders]
- Visual: none (clean title slide)

### Slide 2: The setting
- Banks use ML models to score every new account application for fraud.
- Models decay, so banks watch them in production with **drift monitors**:
  - PSI on input features
  - statistical tests (KS and others) on inputs or on the model score
  - alert-rate dashboards
- Visual: simple diagram, application → fraud model → score → monitor ("has anything changed?").
- Speaker note: "A model is only trusted as long as we can tell when it stops working."

### Slide 3: Why monitoring fraud is hard
- **Fraud is rare:** about 1 in 100 applications (1.10% in our data).
- **Labels arrive late:** you learn something was fraud weeks later.
- **Attackers adapt:** a fraudster who knows what is watched can look normal on exactly those things.
- Visual: 100 dots, 1 highlighted. Caption: "A monitor looking at everyone sees fraud as a 1% slice."

### Slide 4: What is already known
- Drift detection: tests on feature values, kernel tests and tests on a model's outputs have been compared; a test on the outputs of a trained classifier worked best (Rabanser et al., 2019).
- PSI is the industry default for scorecards, and has been criticised on statistical grounds.
- In imbalanced data streams, drift detectors tend to favour the majority class and miss changes confined to the minority class.
- Fraud detection under delayed labels and changing data has been studied (Dal Pozzolo et al.).
- Benchmark we use: **Bank Account Fraud (BAF)**, Jesus et al., 2022.
- Gap we found: no quantitative law for how monitor power depends on how rare the changing class is, and no evaluation on banking fraud data. Based on an informal search, not a systematic review.

### Slide 5: Our question and contributions
- **Question:** how big a window does a drift monitor need to notice that fraud has started to look legitimate, and which monitors are least blind?
- **Contributions:**
  1. A **scaling law**: because fraud is rare, the needed window grows like 1/π² (10× rarer fraud means about 100× more data).
  2. **FWDT**, a score monitor weighted toward where fraud moves when it mimics good customers.
  3. An **evaluation on BAF**: detection power, attackers, cost, fairness, SHAP, cascade.

---

## SECTION B: WHAT WE HAD

### Slide 6: The data (Bank Account Fraud, BAF)
- Public benchmark (NeurIPS 2022): account-opening applications, anonymised.
- 6 versions (Base, I to V), **1,000,000 applications each**, 8 months, yes/no fraud label.
- Overall fraud rate **1.10%**.
- Variants IV and V have built-in time-varying bias, so they act like real drift.
- Speaker note: describe it as "a realistic public banking benchmark", not "real bank data". BAF was generated from real anonymised data with injected bias. [CHECK against the BAF datasheet.]
- Visual: none, or a small table of the six versions.

### Slide 7: How we split time (no peeking)
- Months 0 to 4: training. Month 5: validation (thresholds set here). **Months 6 to 7: test only.**
- Fraud rate drifts upward (Base): 1.18% in month 5, **1.34% and 1.47%** in months 6 and 7.
- Consequence: the "5% false-flag" cutoff actually flags **5.6% to 6.2%** of good customers on the test months.
- Age: customers 50 or over are 18% of Base (about 51% in II to V); their fraud rate is 2.34% vs 0.83% for under 50.
- Visual: timeline bar with the three zones.

### Slide 8: The fraud model and its starting performance
- Two models: **LightGBM** (main) and logistic regression (reference). Cutoff: flag 5% of good customers.
- **Recall at 5% false flags:** the share of real fraud the model catches.
- Visual: table `tables/tab_baseline_compact.csv` (use columns Variant, LightGBM recall, Logistic recall).
- Message: "On Base the model catches about 58 of 100 frauds. In IV and V, where drift is built in, it catches fewer (47 and 38)."
- Note: LightGBM beats logistic in every variant. The fairness-ratio column for II to V is not yet reconciled with the BAF paper, so leave it out or footnote it. [CHECK]

---

## SECTION C: WHAT WE DID

### Slide 9: Experiment design
- Take a **window** of n applications (1,000 to 50,000) with fraud rate π (0.2%, 0.5%, 1%, 3%).
- Ask each monitor: "has something changed?"
- **Power** = share of windows where it says yes. **n\*** = smallest window with at least 80% power (smaller is better).
- Fair comparison: every monitor is set to a **5% false-alarm rate** on normal windows.
- Five random seeds. Thresholds use months 0 to 5 only.
- Visual: simple flow, window → monitor → alarm / no alarm.

### Slide 10: Four scenarios
| Scenario | What changes | Should the monitor alarm? |
|---|---|---|
| Normal | Nothing | No |
| **Fraud mimicry** | Fraudsters move halfway toward legitimate values on the 5 most important features | **Yes** (model misses more fraud) |
| Benign shift | Ordinary customers change | No (model is fine) |
| Natural drift | Real months 6 to 7 | Depends |

### Slide 11: The monitors
| Group | Monitors | Looks at |
|---|---|---|
| Input monitors | PSI, KS, MMD, C2ST | The application features |
| Score monitors | BBSD, alert rate | The model's score |
| **Ours** | **FWDT-static, FWDT-delayed** | The score, weighted toward where fraud sits |
| Reference | Labelled monitor | Real fraud outcomes (arrive late) |
- FWDT-static: compares against a fixed picture of normal learned once.
- FWDT-delayed: refreshes the picture of normal customers using recently labelled data.
- Visual: optional small sketch, score bands with fraud shifting left.

### Slide 12: Attackers and extra studies
- **Naive mimicry:** fraud imitates good customers.
- **Monitor-aware:** knows which features are watched and stays just under the alarm line.
- **Model-aware (white-box):** edits up to 5 features to push fraud scores below the cutoff.
- Extra studies: **cost** of retraining policies, **fairness** (age groups), **SHAP stability**, **two-stage cascade** speed.

---

## SECTION D: WHAT WE GOT

### Slide 13: Result 1, rare fraud needs far bigger windows (scaling law)
- On the simulated generator, 10× rarer fraud needs about 100× more data (log-log slope about -2).
- Empirical window sizes are within a factor of 1.03 to 1.67 of the theory line.
- Waiting for real outcomes needs only about 10× more (slope about -1) on BAF.
- **Not confirmed on BAF**: most monitors never reached 80% power, so the slope cannot be fitted. Say "neither supported nor contradicted".
- Visuals: `figures/fig_scaling_gaussian.png`; optional `tables/tab_gaussian_slopes.csv`.

### Slide 14: Result 2, the harm is real, but standard monitors are blind
- Mimicry cuts the model's recall by **16 points (Base), 20 (IV), 25 (V)**.
- At 3% fraud and 20,000 applications: PSI 10 to 20%, KS 8 to 25%, MMD and C2ST about 5 to 9%, BBSD 12 to 17%. None reached 80% even at 50,000.
- Visual: `tables/tab_power_headline.csv` (left block, pi=0.03; show the input-monitor rows PSI, KS, MMD, C2ST, BBSD, plus Alert rate and FWDT-static for contrast).
- Message: fraud is a thin slice, so overall input distributions barely move.

### Slide 15: Result 3, score monitors see it; FWDT is best, by a little
- Power at 3% fraud, 20,000 applications (Base / IV / V): **FWDT-static 0.91 / 0.96 / 1.00**, alert rate 0.78 / 0.73 / 0.95, FWDT-delayed 0.74 / 0.80 / 0.95.
- Window needed (n\*): FWDT-static 13,335 / 10,874 / 5,596; alert rate 21,515 / 28,476 / 9,983; labelled 1,996 / 1,479 / at most 1,000.
- At 1% fraud, FWDT-static power is only 0.27 to 0.51 at 20,000 applications.
- Honest line: the margin over the alert rate is modest and its results vary a lot across runs; **no significance test was run**.
- Visuals: `tables/tab_nstar_headline.csv` and `figures/fig_power_vs_window.png` (this figure is at **1% fraud**, panels Base, IV, V; the dashed top curve is the labelled monitor). Optional appendix: `figures/fig_power_vs_harm.png` (power against recall lost; shows only score monitors rise with harm).

### Slide 16: Result 4, harmless change versus natural drift
- **Benign shift:** PSI, KS, MMD, C2ST, BBSD and alert rate alarm in **100%** of windows; **FWDT-static 0%**, FWDT-delayed about 5%.
- **Natural drift (real months 6 to 7):** standard monitors alarm 100% (including Base, where nothing bad happened); **FWDT-static alarms 0%**, even though the model lost recall in IV (9 points) and V (39 points). The labelled monitor catches IV (0.37) and V (1.00) at this window size.
- Takeaway: standard monitors cannot tell harm from harmless change; FWDT avoids false panic but **misses real temporal drift as implemented**. Cause not yet established.
- Visuals: `tables/tab_shift_alarm.csv`, `figures/fig_benign_false_alarm.png`.

### Slide 17: Result 5, attackers
- Damage (share of caught fraud that slips through / recall drop, Base): naive 62% / 32 points, monitor-aware 61% / 32, **model-aware 99% / 54**.
- Monitor-aware attacker is **no better than naive**: input monitors were already blind.
- Model-aware attacker does the most damage and is **easiest to catch**: BBSD 0.74, alert rate 0.94, FWDT-static 0.98 vs PSI 0.33 (Base, 20,000 applications, 1% fraud).
- Limit: this attacker has no stealth goal.
- Note [CHECK]: this naive attacker uses full mimicry (α = 1.0), unlike the half-mimicry (α = 0.5) in Slides 14 to 15, so the recall drops differ.
- Visuals: `figures/fig_adaptive_detection.png` (panels Base, IV, V), `tables/tab_adaptive_harm.csv`.

### Slide 18: Result 6, cost and fairness
- At one cost setting, every retraining policy is within **3%** of never retraining; best saving 0.8% to 2.1%. PSI and BBSD alarms fire in about 75% of months, so they equal "retrain every month".
- FWDT-delayed retrains least and is the only alarm-triggered policy cheaper than fixed in III (0.992) and V (0.986).
- **Across 18 cost settings per variant, simply moving the threshold gives the biggest swings** (cost ratio 0.43 to 1.03), far larger than any retraining gain (0.88 to 1.19). No single policy wins everywhere. [CHECK: reason for the large cost-optimal savings not analysed; the fixed policy may be a weak baseline when flags exceed analyst capacity.]
- Fairness: older customers are flagged about 3 to 9 times as often (FPR ratio 0.11 to 0.33). Retraining after an alarm **widened** the FPR gap in every variant (+0.06 to +1.4 percentage points). The effects are small relative to month-to-month spread.
- Visuals: `tables/tab_cost_headline.csv`, `tables/tab_fairness_delta.csv`. Skip `fig_cost_by_policy` (bars all near 1) and `fig_cost_sensitivity` (very wide, unlabeled x-axis); use the tables.

### Slide 19: Result 7, SHAP stability and cascade
- **SHAP (Base):** global ranking stable (top-10 overlap 0.98, Kendall τ 0.93); individual explanations less so, as a 1% input nudge changes the top feature for about 9% of applications.
- **Cascade:** gate keeping 95% of fraud sends 78% to the full model, **1.27× faster**, recall loss 0.0003; at 99% only 1.07×.
- Timings were measured on a shared Colab machine; re-measure before quoting.
- Visuals: `tables/tab_shap.csv`, `tables/tab_cascade.csv`.

---

## SECTION E: LIMITS AND TAKE-AWAYS

### Slide 20: Limitations
- One dataset (BAF); the detector ordering may not transfer.
- Scaling law not testable on BAF with this grid (censored cells).
- FWDT's edge over the alert rate is within run-to-run variation; FWDT-static misses natural drift; fresh and stale FWDT-delayed give identical results (unexplained).
- Mimicry, benign shift and attacker designs are our assumptions.
- Test fraud rate is higher than validation, so the real false-flag rate is above 5%.
- Cost study: capacity penalty is an assumption; no confidence intervals.

### Slide 21: Take-aways
1. Because fraud is rare, standard drift monitors can miss fraud that starts to look legitimate, even when it costs the model 16 to 25 points of recall.
2. Monitors on the model's score (alert rate, FWDT) see it; FWDT is the most sensitive label-free one, by a modest margin.
3. FWDT stays quiet on harmless customer change, but misses real temporal drift as implemented.
4. A white-box attacker does the most damage and is the easiest to detect through the score.
5. Retraining on alarms saves little and can widen the age-group gap.

---

## APPENDIX (only if asked)
- **A1:** FWDT in one picture (score bands, weights point toward where fraud moves). Source: paper Section IV.
- **A2:** Data cleaning: -1 means "missing" in `prev_address_months_count` (71% of rows) and `bank_months_count` (25%).
- **A3:** n\* against fraud rate on BAF, `figures/fig_nstar_vs_prevalence_baf.png`. [CHECK: the x-axis tick labels overlap; regenerate before using.]
- **A4:** Theory check, `tables/tab_gaussian_theory.csv`.
- **A5:** Cost sensitivity, `figures/fig_cost_sensitivity.png` (very wide; crop per variant).
- **A6:** Power against recall lost, `figures/fig_power_vs_harm.png`.
