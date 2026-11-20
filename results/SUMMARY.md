# Results summary

Status: Phase 2 (Gaussian scaling), Phase 3-4a (data check, baselines), Phase 5 (BAF monitoring
grid, 5 seeds x 3 variants) and Phase 6 (adaptive attacker, 5 seeds x 3 variants) and Phase 7 (cost and fairness policies, SHAP
stability, cascade; 5 seeds) have been run. Phases 8-9 are not covered here: `TODO(result)`.
Every number below is copied from the file named next to it.

## Gaussian scaling (Phase 2, 4c) — `results/gaussian_scaling/`

Setup: 5 seeds, pi in {0.002, 0.005, 0.01, 0.02, 0.05, 0.1}, n up to 500k, reference N = 200k,
5% false alarm, 80% power. Windows per cell: 500 up to n = 100k, 250 at n = 200k, 100 at n = 500k
(row budget in `configs/gaussian.yaml`; the plan's flat 500 was not used for the largest n).

**Log-log slope of n\* against pi** (`gaussian_scaling_slopes.csv`; seed-pooled power curves,
uncensored pi levels only; `n_points` = number of pi levels used):

| detector | slope | SE | n_points | mean of per-seed slopes (SD) |
|---|---|---|---|---|
| psi_x1 | -2.26 | 0.10 | 3 | -2.17 (0.36) |
| psi_max | -2.27 | 0.16 | 4 | -2.08 (0.17) |
| ks_x1 | -2.08 | 0.13 | 3 | -2.12 (0.37) |
| bbsd_ks | -2.18 | 0.07 | 4 | -2.14 (0.24) |
| alert_rate | -1.84 | 0.05 | 4 | -1.83 (0.05) |
| fwdt_static | -2.02 | 0.02 | 5 | -2.02 (0.05) |

**Acceptance check (PLAN.md Phase 2):** PSI slope in [-2.3, -1.7]: **met** (-2.26 and -2.27,
near the steep edge, from only 3-4 points). Empirical n\* within a factor 2 of the theory line
(`gaussian_scaling_theory.csv`, PSI on X1): ratios 1.67 (pi = 0.02), 1.46 (0.05), 1.03 (0.1):
**met**. For pi <= 0.01 PSI on X1 never reached 80% power by n = 500k (right-censored), as the
theory predicted (theory n\* about 8e5 at pi = 0.01).

**Detector ordering** (`gaussian_scaling_pooled.csv`, n\* at pi = 0.02 / 0.05): fwdt_static
4,342 / 718 < alert_rate 6,872 / 1,411 < bbsd_ks 33,640 / 4,235 < psi_max 46,098 / 7,663 <
ks_x1 191,648 / 33,832 < psi_x1 339,118 / 48,412. All detectors fall roughly parallel (slope near
-2): consistent with the claim in `docs/theory.md` §6 that the pi^-2 law is shared by label-free
monitors and detectors differ in the constant. **FWDT-static beats alert_rate on the Gaussian
data** by a factor of 1.3 to 2 at pi in {0.01, 0.02, 0.05}; at pi = 0.1 both are at the smallest
window (500, left-censored) so the ordering there is not resolved. This is a synthetic generator
that favours linear scores; it is not evidence about BAF.

Caveats: slopes for PSI/KS use 3-4 points, so their SEs understate the uncertainty about the
true exponent; the observed slopes are slightly steeper than -2, which may reflect the
finite-reference effect discussed in `docs/theory.md` §4 (not tested separately).

## BAF data check (Phase 3) — `results/data_card.json`

- Six variants, 1,000,000 rows each, months 0-7, overall fraud rate 0.01103 in every variant.
- Monthly fraud rate (Base): 0.0113, 0.0094, 0.0087, 0.0092, 0.0114, 0.0118 (months 0-5, train +
  validation), then **0.0134 and 0.0147 in the test months**: test prevalence is higher than the
  validation prevalence the thresholds are set on.
- Share of customers aged >= 50: Base 0.183, Variant I 0.111, Variants II-V 0.506.
- Fraud rate by age (Base): < 50: 0.0083, >= 50: 0.0234.
- Variants III and V have 34 columns: two extra columns `x1`, `x2` (see OPEN_QUESTIONS.md).
- Sentinel check: -1 appears in `prev_address_months_count` (71%), `bank_months_count` (25%),
  `current_address_months_count` (0.4%), `session_length_in_minutes` (0.2%),
  `device_distinct_emails_8w` (rare). `intended_balcon_amount` has **no** -1 values but 74% of its
  values are negative (minimum -15.5); the code leaves them as ordinary values.

## Baselines (Phase 4a) — `results/baf_baseline/baf_baseline_summary.csv`

Test months 6-7; thresholds set on validation month 5; 5 seeds (LightGBM hyperparameters tuned
once per variant, `baf_baseline_params.json`). Logistic regression is deterministic, so its SD over
seeds is 0. Recall at 5% FPR, mean (SD), and the FPR ratio (age < 50 over age >= 50):

| variant | LightGBM recall@5%FPR | LightGBM oracle-threshold | logistic recall@5%FPR | LightGBM FPR ratio |
|---|---|---|---|---|
| Base | 0.583 (0.002) | 0.543 | 0.484 | 0.321 |
| I | 0.566 (0.007) | 0.525 | 0.443 | 0.821 |
| II | 0.595 (0.003) | 0.553 | 0.513 | 0.155 |
| III | 0.775 (0.004) | 0.757 | 0.650 | 0.191 |
| IV | 0.470 (0.004) | 0.432 | 0.421 | 0.160 |
| V | 0.375 (0.004) | 0.353 | 0.354 | 0.199 |

Realized test FPR at the validation 5% threshold is 0.056-0.062 for LightGBM and 0.045-0.053
for logistic (`test_fpr_at_5fpr_mean`).

**Comparison with the BAF paper (Jesus et al. 2022, Figure 1)**, read approximately off the plot
(the paper gives no table; 100 random LightGBM configurations on the same month protocol):
recall for Base, I, II and V falls inside the plotted ranges and the Base FPR ratio matches the
paper's "around 0.3" (ours 0.32). Variant III recall (0.775) is at or just above the top of the
paper's cloud and IV (0.47) at its top edge. **The FPR ratios for Variants II-V (0.15-0.20) are
lower than the roughly 0.3-0.5 in the figure and this is not explained yet** (candidates: our
thresholds come from validation rather than the test set; our hyperparameters maximise recall,
not fairness). Needs a check against the paper's evaluation code before the fairness numbers are
quoted.

Variant V validation recall during tuning was about 0.77 but test recall 0.375: expected from the
design (the separability bias in `x1`, `x2` is present in months 0-5 and removed afterwards).

## BAF monitoring grid (Phase 5) — `results/baf_monitoring/`

Run: `configs/baf_monitoring.yaml`, variants Base / IV / V, seeds 0-4, pi in {0.002, 0.005, 0.01,
0.03}, n in {1k, 2k, 5k, 10k, 20k, 50k}, 5% false alarm, 80% power target. 375/375 checkpoint
records present (3 variants x 5 seeds x (24 cells + 1 harm row)). Seed 0 ran locally and seeds 1-4 on
Colab with the same config and code (merged with `scripts/03b_merge_baf_monitoring.py`); library
versions on Colab are not recorded in the merged `run_info.json`. Windows per cell: 300 up to n = 10k, 250 at
n = 20k and 100 at n = 50k (row budget); MMD uses the first 100 windows and C2ST the first 50. Realised false-alarm
rate on held-out null windows, mean over cells (`baf_monitoring_power.csv`, `fa_holdout`): 0.050-0.066
for every detector (single cells reach 0.16-0.39; C2ST has only 50 windows).
Headline scenario: mimicry alpha = 0.5, k = 5 (fraud rows moved halfway toward the legitimate
distribution on the 5 most important features).

**(a) Does the PSI slope support C1 on real data? Not testable with this grid.** For every
variant and scenario, PSI, KS, MMD and C2ST have at most one pi level with a finite n\* (the others
are right-censored: power stays below 80% up to n = 50k), and a slope needs at least three
(`baf_nstar_slopes.csv`, `n_points_pooled`). Under the headline mimicry no input-distribution
detector (PSI, KS, MMD, C2ST, BBSD) reaches 80% power at any pi up to 0.03 and n = 50k. They only
reach it under natural drift, benign shift and strong mimicry (alpha >= 0.75). So the real-data
version of C1 is **neither supported nor contradicted**; closing it needs larger windows
(n > 50k), a stronger mimicry setting, or a pi grid that gives three uncensored levels. Slopes
that could be fitted (3 pi levels each, `baf_nstar_slopes.csv`): fwdt_static -1.83 (SE 0.07; IV,
alpha 1.0, k 10), -1.97 (0.05; V, alpha 0.75, k 10) and -2.03 (0.06; V, alpha 1.0, k 5). The
`labelled` detector, which reads true outcomes, has slope -1.00 / -0.99 / -1.04 (Base / IV / V,
headline, 4 / 4 / 3 points), i.e. about 1/pi, not 1/pi^2.

**(b) Where does FWDT rank?** On harmful (mimicry) drift, `fwdt_static` is the best label-free
detector in all three variants, but the margin over `alert_rate` is modest and the seed spread is
large; no CI on the difference has been computed. n\* at the headline scenario, pi = 0.03 (smaller pi
is censored for every label-free detector; `baf_nstar.csv`):

| variant | fwdt_static | alert_rate | fwdt_delayed | PSI/KS/MMD/C2ST/BBSD | labelled (uses outcomes) |
|---|---|---|---|---|---|
| Base | 13,335 | 21,515 | 30,503 | > 50k | 1,996 |
| IV | 10,874 | 28,476 | 20,182 | > 50k | 1,479 |
| V | 5,596 | 9,983 | 7,916 | > 50k | <= 1,000 (left-censored) |

Power at pi = 0.03, n = 20,000, headline mimicry, mean (SD over 5 seeds) (`baf_monitoring_power.csv`):

| detector | Base | IV | V |
|---|---|---|---|
| fwdt_static | 0.91 (0.05) | 0.96 (0.03) | 1.00 (0.00) |
| fwdt_delayed | 0.74 (0.05) | 0.80 (0.05) | 0.95 (0.03) |
| alert_rate | 0.78 (0.13) | 0.73 (0.20) | 0.95 (0.08) |
| bbsd_ks | 0.17 (0.10) | 0.12 (0.08) | 0.17 (0.14) |
| psi_max | 0.20 (0.09) | 0.10 (0.03) | 0.12 (0.09) |
| ks_bonf | 0.25 (0.17) | 0.10 (0.06) | 0.08 (0.03) |
| mmd | 0.08 (0.05) | 0.06 (0.03) | 0.05 (0.06) |
| c2st | 0.08 (0.06) | 0.09 (0.07) | 0.08 (0.03) |
| labelled | 1.00 (0.00) | 1.00 (0.00) | 1.00 (0.00) |

At pi = 0.01 the same ordering holds but power is lower (e.g. n = 20,000: fwdt_static 0.27 / 0.31 /
0.51, alert_rate 0.23 / 0.18 / 0.28, Base / IV / V). PSI, KS, MMD, C2ST and BBSD are at or near the 5%
false-alarm level there (0.04-0.10 at n = 20,000, headline mimicry). Harm caused by the headline mimicry (`baf_monitoring_harm.csv`, recall drop at
the fixed threshold, mean (SD) over seeds): Base 0.161 (0.008), IV 0.196 (0.023), V 0.247 (0.017).
Alpha = 0.5 therefore does cost a large share of recall, yet most label-free monitors do not see it.

**Under benign and natural shift** (pi = 0.01; values identical at n = 1k, 5k and 20k for benign):
- Benign shift (delta = 0.5, legitimate rows moved toward fraud-like values): PSI, KS, MMD, C2ST,
  BBSD and alert_rate alarm in 100% of windows in every variant; fwdt_static and fwdt_delayed:stale
  alarm in 0%; fwdt_delayed:fresh and labelled stay at 0.05-0.07. So FWDT absorbs this benign shift,
  as designed (the direction of this benign shift is an open choice, `OPEN_QUESTIONS.md` item 2).
- Natural months 6-7 drift: PSI, KS, MMD and C2ST alarm in 100% of windows at every pi and n
  (left-censored, so no slope). alert_rate and BBSD are slower (at pi = 0.01, n = 5,000: alert_rate
  0.89 / 0.81 / 0.23 and bbsd_ks 0.93 / 1.00 / 0.86, Base / IV / V). **fwdt_static has power 0.00-0.02
  in Base and IV at every pi and n, and in V at pi <= 0.01**, even where the model loses recall (V:
  recall drop 0.391; IV: 0.088). Only in V at pi = 0.03 does it alarm (0.13 at n = 1k, 0.79 at 20k,
  0.98 at 50k). The detector that reads outcomes (`labelled`) catches the drift at pi = 0.01, n = 20k
  in V (1.00) and IV (0.80) but not Base (0.00; Base recall rose, -0.035). So FWDT-static is
  largely blind to this real temporal drift as currently implemented. Why is not yet established
  (one-sided statistic vs. a reference-prevalence effect, `OPEN_QUESTIONS.md` item 8).

**Caveats**
- `fwdt_delayed:fresh` and `fwdt_delayed:stale` have identical power in 80% of the (variant, seed,
  scenario, pi, n) rows; check this against `OPEN_QUESTIONS.md` item 3 before treating them as two
  results.
- n\* is censored in most cells (`baf_nstar.csv`: 1003 right-censored, 216 left-censored, 317 ok of
  1,536), so the table above covers few cells. Any claim beyond pi = 0.03 needs a larger grid.
- Power differences are reported without a CI or test; the `alert_rate` SD is large (up to 0.26 at
  pi = 0.01, V).

**Decision-point reading (provisional, Phase 9 not run):** FWDT-static leads on mimicry and on
benign shift but loses entirely on natural drift and beats `alert_rate` by a small margin. This
points to the "B" branch of PLAN.md Phase 9 rather than "A" until a second dataset says otherwise.

## Adaptive attacker (Phase 6) — `results/baf_adaptive/`

Setup (`configs/baf_adaptive.yaml`, `config.resolved.yaml`): variants Base, IV, V; seeds 0-4; pi = 0.01;
n in {5,000, 20,000}; 200 windows per cell; attacks injected into the month-5 calibration pool;
5% nominal false alarm; per-row feature budget k in {3, 5, 10}. All 45 checkpoint records are present
(3 variants x 5 seeds x (2 window sizes + 1 attack record)). Run on Colab (Linux, Python 3.13).
Attackers: *naive mimicry*; *monitor-aware* A (same k features, perturbation strength capped so each
monitored feature's PSI stays below 0.8 x the alarm threshold; monitors cover 100% or 50% of the
features); *model-aware* B (white-box greedy search, top-15 candidate features, at most k changes per
row). **Evasion** = share of fraud that the unattacked model flags (score >= validation threshold) and
the attacked model no longer flags; **recall drop** = loss of recall at that threshold. Design choices
are in `OPEN_QUESTIONS.md` item 10 and are still unconfirmed.

**Attack effect, k = 5** (`baf_adaptive_harm.csv`, mean over seeds; evasion / recall drop):

| variant | naive mimicry | monitor-aware (100%) | monitor-aware (50%) | model-aware |
|---|---|---|---|---|
| Base | 0.618 / 0.319 | 0.613 / 0.322 | 0.615 / 0.320 | 0.993 / 0.544 |
| IV | 0.697 / 0.368 | 0.708 / 0.375 | 0.702 / 0.372 | 1.000 / 0.558 |
| V | 0.702 / 0.533 | 0.718 / 0.544 | 0.716 / 0.540 | 1.000 / 0.766 |

**Detection power at pi = 0.01, n = 20,000, k = 5** (`baf_adaptive_summary.csv`, `power_mean`; Base / IV / V;
monitor-aware = 100% coverage, its 50% rows are within 0.02 of these):

| detector | naive mimicry | monitor-aware | model-aware |
|---|---|---|---|
| psi_max | 0.10 / 0.06 / 0.07 | 0.10 / 0.06 / 0.07 | 0.33 / 0.09 / 0.28 |
| ks_bonf | 0.11 / 0.08 / 0.08 | 0.11 / 0.08 / 0.08 | 0.29 / 0.16 / 0.31 |
| bbsd_ks | 0.10 / 0.07 / 0.13 | 0.10 / 0.07 / 0.13 | 0.74 / 0.73 / 0.81 |
| alert_rate | 0.58 / 0.56 / 0.68 | 0.59 / 0.57 / 0.70 | 0.94 / 0.90 / 0.92 |
| fwdt_static | 0.64 / 0.75 / 0.96 | 0.65 / 0.76 / 0.97 | 0.98 / 0.99 / 1.00 |
| fwdt_delayed (fresh = stale) | 0.43 / 0.48 / 0.77 | 0.44 / 0.49 / 0.78 | 0.88 / 0.90 / 0.97 |
| labelled | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |

At n = 5,000 (Base, k = 5; naive / monitor-aware / model-aware): psi_max 0.06 / 0.06 / 0.11, bbsd_ks
0.07 / 0.07 / 0.29, alert_rate 0.18 / 0.18 / 0.42, fwdt_static 0.26 / 0.26 / 0.60. For V:
fwdt_static 0.57 / 0.57 / 0.84. Seed SD at Base, n = 20,000, monitor-aware: alert_rate 0.184,
fwdt_static 0.058, bbsd_ks 0.009, psi_max 0.029.

**What the data show**
- **Monitor-aware A is indistinguishable from naive mimicry** on every metric (evasion within 0.02 at k = 5,
  power within 0.02 in every row shown above and within 0.04 in all rows of the summary file). A does not add evasion; PSI/KS were already near
  the false-alarm level against the naive attacker (psi_max 0.06-0.10, ks_bonf 0.08-0.11), so the
  band constraint has nothing to remove. Coverage 100% vs 50% makes no visible difference. The claim
  "input monitors can be evaded" is supported, but by the naive attacker as well, not by adaptation.
- **BBSD is as blind as PSI/KS to the naive and monitor-aware attackers** (0.07-0.13) at pi = 0.01.
  Only alert_rate and FWDT detect them, and only at n = 20,000 (power 0.43-0.97, below the 80% target
  for Base and IV). At n = 5,000 no label-free detector reaches 0.6 against them.
- **The model-aware attacker B is the most damaging and the most detectable**: evasion 0.94-1.00 and
  recall drop 0.52-0.77, but alert_rate, FWDT and BBSD reach power 0.73-1.00 at n = 20,000, because
  pushing fraud scores below the threshold moves the score distribution a lot. PSI/KS stay low
  (0.09-0.33). This supports the "score-based detectors cannot be evaded without paying the recall
  drop" story for B. It does **not** cover an attacker that limits its score shift to stay hidden;
  B has no stealth constraint and none was tested.
- **FWDT-static is highest or tied-highest label-free detector in every row above**, ahead of
  alert_rate by 0.06-0.28 against naive/monitor-aware and by 0.04-0.09 against B. Every one of these
  gaps is smaller than the seed SD of alert_rate against the naive attacker (0.15 Base, 0.19 IV, 0.39
  V; the V gap of 0.28 is the largest). No CI or test was run, so this is not a demonstrated win.

**Caveats**
- `fwdt_delayed:fresh` and `fwdt_delayed:stale` are identical in every row above (see the Phase 5
  caveat and `OPEN_QUESTIONS.md` item 3).
- Held-out false-alarm rates (`fa_holdout`, mean over rows) are 0.043-0.065 against a 0.05 target;
  bbsd_ks and ks_bonf run at 0.063, labelled at 0.065.
- `n_features_changed` in the harm file counts distinct features changed in any row (15 for B for
  every k, the candidate set); the per-row budget is k.
- A single prevalence (pi = 0.01) and two window sizes were run, as PLAN.md specifies; no result here
  speaks to other pi.
- `run_info.json` `seconds` (2.3) covers only the final merge on Colab, not the run itself.

## Cost and fairness policies (Phase 7a/7b) — `results/baf_cost_fairness/`

Setup (`config.resolved.yaml`): variants Base, II, III, V; seeds 0-4; rolling protocol with initial
model on months 0-2, calibration month 3, evaluation months 4-7, label delay 1 month (this evaluates
months 4-5, which the main protocol uses for training/validation: `OPEN_QUESTIONS.md` item 12). All 20
records are present. Cost = sum of missed-fraud losses + c_f x false positives + c_q x backlog, with
c_q = 5 c_f (an assumption, item 11), loss = `proposed_credit_limit` or its mean, c_f / L-bar in
{0.001, 0.01, 0.05}, K in {0.5%, 1%, 2%} of the month. Policies: fixed threshold, cost-optimal
threshold, retrain every month, and retrain after an alarm from each detector.

**Cost relative to the fixed policy** (`baf_cost_summary.csv`, `rel_cost_mean` +/- `rel_cost_sd` over
seeds; one setting only: loss = limit, c_f / L-bar = 0.01, K = 1%; below 1 = cheaper than fixed):

| policy | Base | II | III | V |
|---|---|---|---|---|
| cost_opt | 1.011 +/- 0.012 | 1.018 +/- 0.013 | 0.970 +/- 0.011 | 0.990 +/- 0.003 |
| retrain_always | 0.979 +/- 0.004 | 0.988 +/- 0.011 | 1.016 +/- 0.002 | 1.008 +/- 0.005 |
| alarm: psi_max | 0.979 +/- 0.004 | 0.988 +/- 0.011 | 1.016 +/- 0.002 | 1.008 +/- 0.005 |
| alarm: bbsd_ks | 0.979 +/- 0.004 | 0.988 +/- 0.011 | 1.016 +/- 0.002 | 1.008 +/- 0.005 |
| alarm: alert_rate | 0.981 +/- 0.006 | 0.989 +/- 0.007 | 1.016 +/- 0.002 | 1.012 +/- 0.002 |
| alarm: fwdt_static | 0.985 +/- 0.003 | 0.990 +/- 0.006 | 1.015 +/- 0.002 | 1.012 +/- 0.003 |
| alarm: fwdt_delayed | 0.984 +/- 0.002 | 0.990 +/- 0.008 | 0.992 +/- 0.002 | 0.986 +/- 0.006 |
| alarm: labelled | 0.990 +/- 0.004 | 0.990 +/- 0.003 | 1.013 +/- 0.011 | 1.014 +/- 0.013 |

**What the data show**
- **Every policy differs from the fixed threshold by at most about 3%** at this setting. Gains from
  retraining are small (0.8-2.1% at best) and in III and V most retraining policies cost *more* than
  not retraining.
- **psi_max and bbsd_ks behave exactly like retrain_always** at this setting in all four variants (same
  cost to three decimals). Their alarms fire in 70-75% of the evaluated months
  (`baf_retrain_decisions.csv`, `retrain_after` mean 0.75 for retrain_always and psi_max, 0.70-0.75
  for bbsd_ks), so they carry no information beyond "always retrain" here.
- **fwdt_delayed retrains least among the label-free detectors** (25% of months, vs 45-70% for
  alert_rate and 50% for fwdt_static) and is the only one that is cheaper than fixed in III (0.992)
  and V (0.986), where retrain_always is dearer than fixed (1.016, 1.008). In Base and II it is within
  0.005 of the best retraining policy. The gap to the other policies in III and V (0.021-0.028)
  exceeds the seed SDs shown, but no test or CI was run and this is one cost setting.
- **cost_opt (threshold only) is cheapest in most settings but not at this one.** Across all 18
  (loss, c_f, K) settings it is the cheapest policy in 12 (Base), 12 (II), 18 (III) and 15 (V); at
  the setting in the table it is dearer than fixed in Base and II. No single policy wins everywhere,
  so no setting here should be read as "the" answer (PLAN.md Phase 7a).

**Fairness** (`baf_fairness_delta.csv`; group = customer age >= 50; mean over months 4-7 and 5 seeds
of the change relative to the fixed policy in the same month and seed; FPR gap = FPR(>=50) -
FPR(<50) in absolute terms; FPR ratio = FPR(<50) / FPR(>=50), below 1 = older customers flagged more):

| policy | abs FPR gap change (Base / II / III / V) | FPR ratio change (Base / II / III / V) |
|---|---|---|
| retrain_always | +0.0136 / +0.0142 / +0.0081 / +0.0143 | -0.0072 / +0.0230 / -0.0225 / -0.0333 |
| alarm: fwdt_delayed | +0.0069 / +0.0052 / +0.0006 / +0.0034 | -0.0130 / +0.0149 / -0.0115 / -0.0208 |
| alarm: labelled | +0.0082 / +0.0109 / +0.0063 / +0.0075 | +0.0030 / +0.0154 / -0.0160 / -0.0139 |
| cost_opt | -0.0073 / -0.0114 / -0.0140 / -0.0191 | -0.0108 / -0.0113 / +0.0286 / +0.0436 |

Under the fixed policy the FPR ratio is 0.325 (Base), 0.106 (II), 0.248 (III), 0.249 (V): older
customers are flagged 3-9 times as often.
- **Drift-triggered retraining widened the absolute FPR gap** for every retraining policy in every
  variant (+0.0006 to +0.0143, i.e. 0.06 to 1.4 percentage points). fwdt_delayed widened it least,
  as it retrains rarely. The FPR ratio moved toward parity only in II (and for the labelled policy in
  Base), and away from it in III and V. Cost-optimal thresholding (no retraining) narrowed the
  absolute gap in all four.
- **The effects are small.** In Base the per-row SD of the ratio change is 0.010-0.019 (n = 20 rows
  per variant and policy), comparable to the means, so several ratio changes are within noise.
  Recall gaps are in `baf_fairness_delta.csv` (`recall_gap_diff`) and are not summarised here.

## SHAP stability (Phase 7c) — `results/baf_shap/`

Base variant only (config `variants: [Base]`), 5 seeds x 10 bootstrap retrains, TreeSHAP (LightGBM
`pred_contrib`) on a fixed sample of 2,000 test rows, top-10 features compared across retrains
(`baf_shap_summary.csv`, mean over seeds; SD over seeds in brackets):

| quantity | value |
|---|---|
| top-10 feature Jaccard across retrains | 0.979 (0.031); per seed 0.931-1.000 |
| mean Kendall tau of feature rankings | 0.925 (0.005) |
| top-5 Jaccard per row, numeric inputs moved -1% / +1% in quantile rank | 0.878 (0.010) / 0.875 (0.010) |
| rows whose top-1 feature changes, -1% / +1% | 0.086 (0.008) / 0.092 (0.003) |
| relative L1 change of a row's attribution, -1% / +1% | 0.096 (0.001) / 0.103 (0.004) |

- **The global ranking is stable across bootstrap retrains**; **per-row explanations are less so**:
  about 9% of rows change their top feature, and the row's top-5 set changes (Jaccard 0.88) after a 1%
  quantile move of the 15 perturbed numeric features. This answers R1 on SHAP instability as
  "global: stable, local: moderately unstable"; it is Base only.
- `perturb_*_mean_abs_score_change` is 0.153-0.156; its unit (probability or log-odds) was not checked.

## Cascade cost (Phase 7d) — `results/baf_cascade/`

Base variant, 5 seeds, gate = logistic regression on `customer_age, income, employment_status,
housing_status, payment_type` (**an assumption**, `OPEN_QUESTIONS.md` item 13), stage 2 = LightGBM,
operating point 5% FPR set on validation (`baf_cascade_summary.csv`, mean over seeds):

| gate retention target | 0.95 | 0.99 | 0.995 |
|---|---|---|---|
| share passed to stage 2 | 0.777 | 0.937 | 0.971 |
| fraud retained by gate on test | 0.961 | 0.993 | 0.997 |
| recall, full model / cascade | 0.583 / 0.583 | 0.583 / 0.583 | 0.583 / 0.583 |
| recall loss | 0.00035 | 0.00007 | 0.00000 |
| ms per 100k rows, full model | 3,943 | 3,943 | 3,943 |
| ms per 100k rows, cascade | 3,098 | 3,691 | 3,866 |
| speed-up | 1.27 (SD 0.016) | 1.07 (0.029) | 1.02 (0.024) |

- **The cascade at 95% gate retention is about 1.27x faster with a recall loss of about 0.0003**; at
  99% and above the saving is 2-7%. Whether this is interesting enough for the main text is a decision
  for the authors (PLAN.md Phase 7d); it is a modest, hardware-specific speed-up.
- **Timings come from Colab, not the author's PC.** CPU AMD EPYC 7B12, 2 logical CPUs, 13.6 GB RAM,
  Python 3.13.16, LightGBM 4.6.0 (`colab_cpu.txt`, `baf_cascade_env.json`; the JSON `cpu` field only
  says `x86_64`). A shared VM makes timings noisy. Re-run on an idle PC before quoting speed-ups.
- The test FPR is 0.061, not the 0.05 target: the threshold is set on validation (month 5) and the
  score distribution drifts. Gate threshold and share to stage 2 have SD 0.0 across seeds because the
  gate and its validation data do not depend on the seed; only the LightGBM model and timings do.

**Open items for Phase 7:** `OPEN_QUESTIONS.md` items 11 (c_q = 5 c_f), 12 (rolling protocol) and 13
(gate features) are unconfirmed; changing any of them means re-running that experiment.

## What drifts between month 5 and months 6-7 (explanatory) — `results/baf_drift_explain/`

Run: `configs/baf_drift_explain.yaml`, `scripts/11_baf_drift_explain.py`; variants Base / IV / V, seeds 0-4.
Feature PSI (reference = month 5, new = months 6-7, decile bins of the reference, pseudocount 0.5) does
not depend on the model seed; the model columns (recall, FPR at the month-5 5%-FPR threshold, top-5 gain
features) are means over 5 seeds. This describes **what** moved, not why; no cause is tested.
Figures: `fig_drift_top_features`, `fig_drift_example` (panel order Base, IV, V in the first; the
second shows Base `velocity_4w`, then V `x2` for all rows and for fraud rows only).

- **Largest movers are the same in all three variants** (`baf_drift_features.csv`, Base PSI / typical
  month-to-month PSI mean / max): `velocity_4w` 1.53 / 2.03 / 3.94, `velocity_24h` 0.59 / 0.18 / 0.27,
  `velocity_6h` 0.25 / 0.09 / 0.17, `zip_count_4w` 0.17 / 0.08 / 0.22. `velocity_4w` moves less than it
  usually does between months; `velocity_24h` and `velocity_6h` move more than their largest
  month-to-month value. None of the four is among the model's top-5 gain features
  (`baf_drift_top_gain.csv`). These shifts hold for legitimate rows alone (PSI 1.53, 0.59, 0.25,
  0.17), so they are population-wide; this is consistent with PSI/KS/MMD/C2ST alarming in every
  window under natural drift (Phase 5), including Base where recall rose.
- **Variant V: a fraud-only shift that is invisible in the aggregate.** `x1` / `x2`: PSI over all rows
  0.0004 / 0.0003, over legitimate rows 0.0001 / 0.0001, over **fraud rows 1.39 / 1.60** (noise floor
  for the fraud-only comparison about 0.010). The mean score of fraud rows falls from -0.98 (month 5)
  to -4.40 and -4.43 (months 6 and 7) while legitimate rows stay at -6.72 / -6.62 / -6.62; recall at
  the month-5 threshold falls from 0.764 to 0.379 and 0.368.
- **Base**: fraud rate 0.0118 -> 0.0134 -> 0.0147 and the age >= 50 share 0.174 -> 0.195 -> 0.131
  (months 5, 6, 7); recall 0.548 -> 0.582 -> 0.584, FPR at the threshold 0.050 -> 0.067 -> 0.055.
  **IV**: fraud rate 0.0091 -> 0.0123 -> 0.0093; recall 0.553 -> 0.473 -> 0.465.
- Caveat: PSI on categorical columns uses integer codes (as the monitors do); `velocity_*` semantics
  are as in the BAF datasheet, not verified here. Why `x1`/`x2` change among fraud rows only follows
  from how Variant V was built (OPEN_QUESTIONS.md item 5); we have not checked it independently.

## Seed-level inference on saved results (desk re-analysis) — `results/baf_inference/`

Run: `scripts/09_baf_inference.py`, `configs/baf_inference.yaml`, library `src/fraudmon/inference.py`
(tested in `tests/test_inference.py`). It only reads the per-seed tables of Phases 5, 6 and 7 (hashes in
`inputs.json`); nothing was re-run and no model was fitted. The bootstrap seed is 0; outputs are
byte-identical on re-run. n\* in `monitoring_nstar_interval.csv` reproduces `baf_nstar.csv` for all 317
uncensored cells, and the per-seed cost ratios reproduce `baf_cost_summary.csv` (max difference 4e-16).
**Limits that apply to every number below:** five seeds, so the exact two-sided sign test cannot go below
p = 0.0625 and the seed bootstrap (126 distinct resamples) is optimistic; windows within a seed share a
finite fraud pool, which none of these intervals reflects; the Holm columns adjust over every
(variant, pi, n) cell of a pair and scenario, so they are conservative guides.

**Matched-seed power differences at the headline cell** (mimicry alpha 0.5, k 5, pi 0.03, n 20,000;
`headline_paired_power.csv`; mean difference, seed-bootstrap 95% interval, seeds positive / negative,
paired-t p; Base / IV / V):

| pair (a - b) | mean difference | interval | positive / negative | paired-t p |
|---|---|---|---|---|
| fwdt_static - alert_rate | +0.130 / +0.228 / +0.053 | [0.059, 0.234] / [0.082, 0.409] / [0.014, 0.119] | 5/0 in all three | 0.066 / 0.073 / 0.186 |
| fwdt_delayed:fresh - alert_rate | -0.046 / +0.072 / +0.007 | [-0.132, 0.059] / [-0.078, 0.251] / [-0.019, 0.048] | 1/4, 2/3, 1/3 | 0.454 / 0.486 / 0.745 |
| fwdt_static - fwdt_delayed:fresh | +0.177 / +0.156 / +0.046 | [0.150, 0.218] / [0.138, 0.176] / [0.026, 0.071] | 5/0 in all three | 0.001 / <0.001 / 0.027 |

- FWDT-static is above the alert rate in every seed of every variant, but the sign-test p is at its
  floor (0.0625), the paired-t p is 0.07-0.19, and after the Holm adjustment over all cells it is 1.0.
  This is a consistent direction at one cell, not a demonstrated win.
- **FWDT-delayed is not better than the alert rate**, and FWDT-static is better than FWDT-delayed in
  all 15 pairs: delayed is not numerically equal to static.
- Where FWDT loses (`monitoring_paired_power.csv`, pi 0.01, n 5,000, FWDT-static minus alert_rate):
  benign shift -1.000 in all three variants, natural drift -0.887 / -0.809 / -0.224 (Base / IV / V),
  0 of 5 seeds positive in each.

**n\* intervals** (`monitoring_nstar_interval.csv`; headline scenario, pi = 0.03; interpolated value and
the grid sizes either side of the crossing of the seed-mean curve): alert_rate Base 21,515 in
[20,000, 50,000], IV 28,476 in [20,000, 50,000], V 9,983 in [5,000, 10,000]; fwdt_static Base 13,335 in
[10,000, 20,000], IV 10,874 in [10,000, 20,000], V 5,596 in [5,000, 10,000]. The grid orders FWDT below
the alert rate in Base and IV (brackets touch only at 20,000) but the two V brackets coincide; the
three-significant-figure values are interpolation, not resolution. `sure_below` / `sure_above` use a
t interval over seeds: for IV alert_rate no size up to 50,000 has a lower bound at or above 0.8.

**Monte-Carlo error** (`monitoring_power_mc.csv`, `adaptive_power_mc.csv`): `mc_halfwidth_at_half` is
0.139 for 50 windows (C2ST), 0.098 for 100 (MMD and the 50k cells) and 0.057 for 300; `seed_sd` is
reported next to it. `mc_se_mean` assumes independent windows and is a lower bound.

**Cost and fairness** (`cost_paired.csv`, `fairness_seed_ci.csv`): the cost ratio against the fixed policy
has a seed interval that excludes 1 in 570 of the 576 (variant, policy, loss, c_f, K) rows, and the
headline-setting ratios (`rel_cost` in the Phase 7a table) have the same sign in all five seeds except
for a few policies in II, III and V where one seed differs (two V seeds do not retrain at all under
`labelled`). So the small cost differences are **consistent across seeds**; they remain one protocol, one
loss proxy and at most 3%. Retraining widened the absolute FPR gap with a seed interval above zero for
`retrain_always` in all four variants (+0.0081 to +0.0143); `fwdt_delayed` +0.0006 (III, interval
[0.0001, 0.0011]) to +0.0069. These intervals are over per-seed means of months 4-7 and do not include
month-to-month spread.

## Angle between FWDT's weights and the real shift — `results/baf_fwdt_angle/`

Run: `configs/baf_fwdt_angle.yaml`, `scripts/12_baf_fwdt_angle.py`, library `src/fraudmon/angle.py`
(tests in `tests/test_fwdt_angle.py`); Base / IV / V, seeds 0-4, pi in {0.002, 0.005, 0.01, 0.03}.
For each variant and seed the monitored model, the detector reference (month-5 half A) and the
pools are those of the monitoring run, and FWDT-static is fitted on the reference resampled at pi
with the harness's own random stream. The expected shift of the 20 score-bin proportions is
`delta = (1 - pi)(f0_S - f0_C) + pi (f1_S - f1_C)` (S = scenario pool, C = calibration pool);
`cos_alarm` is the cosine, in the weights' covariance metric, between the weights and `delta`,
signed so that positive means the shift raises FWDT's one-sided alarm; `n_pred` is the window at
which a one-sided 5% z-test reaches 80% power on that signal, assuming a N(0, 1) null
(`fwdt_angle.csv`, `fwdt_angle_summary.csv`). Months 6-7 are used only to describe the shift; nothing
is tuned on them.

**Method check (headline mimicry, pi = 0.03):** predicted n\* 13,283 / 10,834 / 5,876 (Base / IV / V)
against observed 13,335 / 10,874 / 5,596 in `baf_nstar.csv` (within 5%). The no-drift control (month-5
halves against each other) has shift size `delta_norm` at most 0.027 and cosines scattered around
zero (mean -0.12 to 0.00, SD 0.11-0.29 over seeds).

**Natural drift:**
- **Base and IV: the shift has the opposite sign, it is not orthogonal.** `cos_alarm` is -0.70 to
  -0.60 at every pi, so `cos^2` is 0.36-0.50. Almost all of the signal is in the legitimate rows
  (Base, mean over pi: legitimate part -0.056, fraud part -0.002 in SNR per sqrt(n)); the legitimate
  rows move toward fraud-like scores, like the benign scenario (`cos_alarm` -0.84 to -0.59). The
  shift size is at least 0.058 against the 0.027 noise floor. The one-sided alarm ignores a real
  shift. For a two-sided |z| test the same calculation gives n\* about 2,139-2,390 at pi <= 0.01 in
  Base and IV (`n_pred_two_sided_median`; derived, **not simulated**).
- **V: the legitimate-row and fraud-row parts cancel at low pi.** The fraud-row part has the alarm
  sign (SNR +0.004 at pi 0.002 up to +0.052 at 0.03) but the legitimate-row part (-0.044 to -0.035)
  outweighs it at pi <= 0.01: `cos_alarm` -0.63 / -0.55 / -0.39 at pi 0.002 / 0.005 / 0.01 and +0.27 at
  0.03, where `n_pred` is 22,642. The observed power at pi = 0.03 is 0.79 at n = 20,000 and 0.98 at
  50,000, and at most 0.02 (cell mean) for pi <= 0.01 (Phase 5), consistent with the prediction.

**What this changes:** FWDT-static is blind to natural drift in Base and IV because of the **sign** of
the legitimate-row shift, not its size or direction relative to the weights. The "near-orthogonal"
reading in the reviewer feedback is wrong for these data. The V case is explained by the masking
candidate of the drift section (legitimate-row shift outweighing the fraud-only shift at low pi); the
reference-prevalence candidate of `OPEN_QUESTIONS.md` item 8 is not needed to explain it, but was
not ruled out either.

**Caveats:** the prediction uses a N(0, 1) null and the calibration pool (about 650 frauds, so the
fraud-row part is noisy at high pi), it assumes the shift is stable over months 6-7, and the two-sided
prediction has not been run through the monitoring harness: `fwdt_static_2s` exists in
`src/fraudmon/detectors/fwdt.py` but was not evaluated. A two-sided FWDT would also alarm on the
legitimate-population shift, which the one-sided version ignores by design.

## Two-sided FWDT in the monitoring harness — `results/baf_fwdt_twosided/`

Run: `configs/baf_fwdt_twosided.yaml` through `scripts/03_baf_monitoring.py --workers 3`. Reduced grid
(pi in {0.002, 0.005, 0.01, 0.03}, n in {1k, 2k, 5k, 10k, 20k}, 300 windows, 5 seeds, Base / IV / V),
detectors `alert_rate`, `fwdt_static` and `fwdt_static_2s` (alarm on |z|). It tests the prediction of
the angle analysis above. **Control:** `alert_rate` and `fwdt_static` reproduce Phase 5 exactly
(power and threshold identical in all 900 shared cells each).

- **Natural drift, pi = 0.01 (power of `fwdt_static_2s`, mean over seeds):** Base 0.43 / 0.70 / 0.96 at
  n = 1k / 2k / 5k, IV 0.44 / 0.71 / 0.97, V 0.13 / 0.17 / 0.34 at 1k / 2k / 5k and 0.72 at n = 20k.
  The one-sided `fwdt_static` is 0.00-0.02 in the same cells. The prediction was n\* about
  2,139-2,390 for Base and IV; the observed curve crosses 0.8 between 2k and 5k, consistent with it.
- **Cost of two-sided:** under headline mimicry at pi = 0.03, n = 20,000 its power is 0.81 / 0.77 /
  0.98 (Base / IV / V) against 0.91 / 0.96 / 1.00 one-sided, still at or above the alert rate
  (0.78 / 0.73 / 0.95). Under the legitimate-population shift (pi = 0.01, n = 5,000) it alarms in
  100% of windows in all three variants, as PSI and the alert rate do; the one-sided version stays
  at 0.00. Held-out false-alarm rate, mean over cells: 0.051 (two-sided), 0.056 (one-sided), 0.050
  (alert rate).
- **Reading:** natural-drift blindness is the one-sided alarm, and a two-sided statistic removes it
  at the price of selectivity and some mimicry power. It is a trade-off, not a free fix, so the paper
  keeps the one-sided test as FWDT. Not done: other pi and n cells of the grid were not compared
  with the prediction one by one, and no CI or test was computed.
