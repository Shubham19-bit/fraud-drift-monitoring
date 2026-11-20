# Open questions

Decisions taken in code where PLAN.md was ambiguous or contradicted AGENTS.md. Each entry says
what the code currently does; please confirm or overrule. Nothing here has been run on real BAF
data yet.

## 1. Where do the "null" windows and injected scenarios come from? (Phase 5)

PLAN.md Phase 5 draws null windows from the *test pool (months 6-7)* and applies the scenarios
there. AGENTS.md says thresholds, calibration and detector reference windows may use months 0-5
only, and test months are evaluation-only.

**Current code (`scenario_source: calibration`, default):** month 5 is split at random into half A
(detector reference) and half B (calibration pool). Null windows are drawn from B; 75% set each
detector's threshold and 25% measure the realised false-alarm rate. Mimicry and benign scenarios
are injected into the *same* B windows as the null (a scenario window differs from its null window
only by the injected change). The `natural` scenario (untouched months 6-7) is reported separately
as real temporal drift.

**Why:** the first smoke run on real BAF with the plan's design (scenarios injected into the test
pool, thresholds from month 5) showed `psi_max` and `mmd` alarming in 100% of windows in every
scenario, including `natural`: they were detecting month-5-to-month-6/7 drift, not the attack.
`scenario_source: test` keeps the plan's variant available (natural drift mixed into every
scenario).

**Costs to check:** B holds only about half of month 5's frauds (roughly 600-700 per variant), so
at large n x pi windows resample those frauds with replacement. If thresholds or power look
unstable at large windows, raise the share of month 5 given to B (`calibration_split` below 0.5).

## 2. What is `benign(delta)`? (Phase 5, scenario 4)

PLAN.md: "the same transform applied to legitimate rows only". The mimicry transform moves rows
toward the *legitimate* distribution, which would be close to a no-op on legitimate rows.

**Current code:** the transform is run with the destination = *fraud* distribution
(`direction: to_fraud`), i.e. legitimate customers drift toward fraud-like values on the top-k
features by strength delta. This stresses monitors and raises the model's false-positive rate
without changing fraud rows. Alternative readings: a mean shift of legitimate rows (as in the
Gaussian generator's benign shift), or a shift taken from real month-to-month drift.

## 3. Label delay for FWDT-delayed (Phase 4c / 5)

The harness gives FWDT-delayed a labelled earlier window from one of two sources:
`fresh` (same legitimate-customer state as the window under test, delay ~ 0, the idealised
case) and `stale` (month-5 calibration pool, maximum staleness). A proper sweep over the delay
d in months is not implemented yet.

## 4. BAF column semantics (Phase 3) — partly resolved by the data check

Run on the real files (see `results/data_card.json`, `results/SUMMARY.md`):

- File names `Base.csv`, `Variant I.csv`, ... worked as assumed.
- Five of the six `-1` sentinel columns contain -1. **`intended_balcon_amount` has no -1**; 74% of
  its values are negative (minimum -15.5). The code keeps these as ordinary numbers and adds no
  missing-indicator for this column. Does a negative value mean "missing" in the datasheet? If so,
  the baseline and monitoring runs would need a rerun with `intended_balcon_amount < 0` as the
  sentinel rule (baseline took about 1.7 h).
- `credit_risk_score` takes negative values legitimately (minimum -170); it is not a sentinel
  column in the code.

## 5. Extra columns `x1`, `x2` in Variants III and V

The paper (Jesus et al. 2022, Section 3.3 and variants) says Variants III and V append features
that induce a *separability bias*; in Variant V the bias is present in the first six months and
removed afterwards. The code treats `x1`, `x2` as ordinary numeric features. For fairness and
monitoring work: should they be monitored and eligible for mimicry like other features, or
excluded as artificial? They are currently included.

## 6. Age-group share in Base

Paper table: Base minority group 23% of rows; ours (age >= 50) 18.3%. The other variants match
(Variant I 11.1% vs 10%; II-V 50.6% vs 50%) and the Base FPR ratio matches the paper (about 0.3),
so >= 50 looks right, but the Base share differs. Low priority.

## 7. FPR ratios of Variants II-V below the paper's

Ours 0.15-0.20 vs roughly 0.3-0.5 in the paper's Figure 1 (approximate reading). See
`results/SUMMARY.md`. Not resolved.

## 8. Detector reference prevalence in the BAF monitoring grid

The grid varies window prevalence pi in {0.002 ... 0.03}, but BAF's natural prevalence is about
1.2%. A reference at natural prevalence made `alert_rate` (two-sided |z|) show 0.00 power at
pi = 0.03 in the first pilot, because the attack moved the window's alert rate *toward* the
reference. **Current code (`reference_at: window`):** each cell's detector reference is month-5
half A resampled at the cell's pi (100k rows). This matches the Gaussian experiment and isolates
the injected change, but it assumes the monitor's reference prevalence equals the deployed
prevalence. `reference_at: natural` restores the plan's literal setup. The first pilot is kept in
`results/baf_monitoring_pilot_v1_natural_reference/` for comparison only; do not report it.
Caveat: at pi = 0.03 the resampled reference contains many duplicate frauds (half A has only
about 400-450 distinct ones); `FWDTDelayed.n_ref_fraud` is capped at that count.

## 9. Detector bugs found while piloting (fixed; recorded so results are not mixed)

- `ks_bonf` (and the shared KS routine) overstated D for data with ties: the downward gap used the
  right-continuous reference ECDF instead of its left limit. On BAF features with a dominant
  sentinel value this made every window, null or not, hit the same saturated statistic (power 0
  everywhere). Fixed and tested against `scipy.stats.ks_2samp` on discrete data. Gaussian-scaling
  KS and BBSD (continuous variables) were not affected.
- Pilot outputs produced before these two fixes (natural-prevalence reference; broken `ks_bonf`)
  are not valid; only `results/baf_monitoring_pilot/` from the latest run should be read.

## 10. Adaptive attacker design choices (Phase 6)

PLAN.md fixes the attackers only in outline. Choices in `configs/baf_adaptive.yaml`:

- **Monitored set.** Attacker A is evaluated when the monitors cover 100% and 50% of the features
  (a random subset per seed). Real banks monitor a chosen subset; confirm which coverage to
  report.
- **What A knows.** The window size and prevalence the monitor uses (`band_design`: pi = 0.01,
  n = 20,000, the largest evaluated window, so the band is conservative at smaller n) and the
  max-PSI alarm threshold. Each monitored feature is kept below 0.8 x that threshold.
- **Model-aware attacker B** tries substitutions on the top 15 features by importance, 11
  legitimate quantiles per numeric feature (all levels for categorical-like), at most k changes
  per row. White-box access to the deployed model.
- Attacks are injected into the month-5 calibration pool (`scenario_source: calibration`), as in
  Phase 5.

## 11. Cost model assumptions (Phase 7a)

PLAN.md gives `c_f/L-bar` in {0.001, 0.01, 0.05} and `K` in {0.5%, 1%, 2%} but not `c_q`. The code
uses `c_q = 5 x c_f` (`cost.cq_over_cf`). The loss of a missed fraud is `proposed_credit_limit`
(and a constant, its mean, as the alternative); whether `proposed_credit_limit` is the exposure of
a fraudulent account is not documented in the data card. Everything is swept, but please confirm
or give the ratio you prefer.

## 12. Policy-simulation protocol (Phase 7a/7b)

Retraining with a one-month label delay cannot change anything inside the main protocol (train
0-4, validation 5, test 6-7): at the end of month 6 only labels up to month 5 exist, which the
model already used. `configs/baf_cost_fairness.yaml` therefore runs a separate rolling protocol:
initial model on months 0-2, calibrated on month 3, evaluated on months 4-7, retrains use labels
up to `month - delay` (all earlier months plus 70% of the newest, the rest calibrates the new
threshold). It evaluates months 4-5, which the main protocol uses for training/validation, and
reuses LightGBM hyperparameters tuned on months 0-4/5. No threshold is ever chosen from a month
that has not yet been labelled. Confirm this is acceptable for the paper, or choose another design.

## 13. Cascade gate features (Phase 7d)

PLAN.md says "the 5 cheapest features" but BAF carries no per-feature acquisition cost. The gate
uses `customer_age, income, employment_status, housing_status, payment_type` (application-form
fields, my assumption). If real feature costs are known, replace `gate_features`.

## 14. ULB credit-card data as the second dataset (Phase 9)

`configs/ulb_monitoring.yaml` reuses the BAF monitoring pipeline. Design choices to confirm:
- ULB has no month column. `Time` (seconds over two days) is cut into 8 equal-count blocks in time
  order (about 35.6k transactions each) that play the role of months (blocks 0-4 train, 5
  validation, 6-7 test); `Time` is dropped so the model cannot read the clock. These blocks are not
  months and differ in fraud rate (35 to 103 frauds per block). Equal-width six-hour blocks were
  tried first and rejected before any detector ran: block sizes were very uneven (11.6k to 50.5k
  rows) and the validation block held 27 frauds; equal-count blocks hold 35.
- Only 492 frauds exist in total, and the validation block holds 35 (about 17 in each half used as
  detector reference and calibration pool). Fraud rows are resampled
  with replacement into windows (as for BAF), so windows share fraud rows; this is a stress test and
  its power estimates are noisier than BAF's. Check `results/ulb_data_card.json` for the real counts.
- Prevalence levels are the natural rate plus two lower levels (PLAN.md); LightGBM uses library
  defaults, not tuned hyperparameters; V1-V28 are anonymised PCA components, so "most important
  features" for mimicry have no stated meaning.
- The `x`-axis of figures keeps BAF names (`*_baf`); ULB figures are written to
  `results/ulb_monitoring/figures/` so the BAF paper figures are not overwritten.
