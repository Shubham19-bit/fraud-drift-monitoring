# Journal extension plan: Phases 5–6

> **Superseded in part by `novelty_check.md` (2026-11-17).**
> - Idea 1's novelty drops from 4 to 3: the stealth–damage trade-off and evading drift monitors are prior work, so the claim narrows to the π-indexed stealth budget plus the exact attacker.
> - Idea 2 is folklore.
> - Idea 3 depends on reading Žliobaitė 2010.

Builds on `phase1-4_review.md` (gaps G1–G5). Written 2026-11-17.

**Status update from the author:** the current `paper/main.tex` (π⁻² law + FWDT + BAF evaluation) was submitted to IEEE CCWC 2027. A third-party listing gives the CCWC 2027 deadline as 6 Nov 2026, notification 20 Nov 2026 and the conference on 4 Jan 2027 ([myhuiban](https://www.myhuiban.com/conference/2511?lang=en-us); confirm on the official site).

So the journal paper cannot re-sell any of the following as its contribution:
- the π⁻² law for first-moment monitors;
- FWDT as a method;
- the finding that PSI, KS, MMD, C2ST and BBSD miss mimicry on BAF.

These become *background, cited to the CCWC paper*. Everything below is about what is **new**.

---

## Phase 5: Contribution ideas

Scores run 1–5. Effort: 5 means the most work.

### Idea 1: "Rarity is a shield": the frontier between evasion and detection for label-free monitors
- **Claim:** We show that the largest recall loss an attacker can inflict while staying invisible to a label-free monitor grows as π falls, roughly ∝ √(a/n)/π, where a is the pooled alert rate. Against a delayed-label monitor it grows only as ∝ 1/√(nπ). On BAF, the optimal stealth attacker removes [X] recall at π=1% and n=20k without triggering any label-free monitor we test.
- **Why it matters, and to whom:** Banks rely on score and alert dashboards precisely because labels are late. This gives model-risk teams a number: how much fraud can hide behind the dashboard at their prevalence and window size. The CCWC paper shows that monitors are blind to *naive* mimicry. This shows how much damage stays hidden from the *best* monitor, which is the question a regulator or CISO actually asks.
- **Differs from the closest work:**
  - Hinder, Vaquet & Hammer 2024 (arXiv:2411.16591) construct drift that evades window detectors on generic streams. They have no classifier-harm objective, no rare class and no tabular feasibility.
  - Kaya et al. 2022 (ICML) evade distributional detectors on DNN image representations.
  - Sethi & Kantardzic 2018 (ESWA) assume such adversaries exist but do not quantify the frontier.
  - Kireev et al. 2023 (NDSS) attack the *classifier* on tabular fraud data, not the monitor.
- **What would prove it:**
  - (a) A proposition giving the undetectable-damage bound in closed form. It is short: Cauchy–Schwarz on the bin-shift vector η under the monitor's χ² budget.
  - (b) An *exact optimal score-level attacker*. Alert-rate, FWDT and KS constraints are linear in the bin proportions, so the attacker's problem is a linear program over moving fraud mass between score bins. PSI is a convex QP. Both can be solved with scipy on a CPU.
  - (c) A feature-space realisation: per-row, cost-bounded, feasible changes, in the spirit of Kireev et al., that try to hit the LP's target histogram. Report the gap between achieved and bound.
  - (d) A log-log plot of undetectable damage against π, with the slope tested against theory, on BAF and ULB.
  - (e) Ensembles of monitors, which shrink the feasible set.
- **Feasibility:** high. All of it is CPU-scale and reuses `fraudmon` windows and thresholds.
- **Main risk:** the feature-space attacker may fall far short of the score-level bound, because LightGBM scores are hard to steer finely. **Mitigation:** the gap is itself a finding (it measures how much the model's non-smoothness protects the defender), and the bound still holds as a worst case.
- **Strongest objection and rebuttal:**
  - *Objection:* "The attacker knows the monitors, the window size and π. That's unrealistic."
  - *Rebuttal:* Kerckhoffs's principle applies to monitoring as much as to cryptography. Also run a knowledge ablation: unknown n, a misestimated π, and an unknown monitor set where the attacker targets the alert rate only.
- **Scores:** novelty 4, impact 5, feasibility 4, effort 3.

### Idea 2: A prevalence-indexed detectability theorem with its tight constant (theory support)
- **Claim:** We show that *every* label-free test needs n = Ω(π⁻²) for a fixed shift confined to fraud. Labelled tests need Θ(π⁻¹). The score test (FWDT) attains the label-free constant λ₁/(π²D) within [X]% on BAF. This closes the CCWC paper's open caveat about non-linear tests.
- **Differs from:** the CCWC paper, which covers first-moment monitors only and leaves non-linear tests open. Also Korycki & Krawczyk 2021 and CDM 2022, which state qualitatively that minority drift is missed. Sparse-mixture theory (Donoho & Jin 2004) works in a different asymptotic regime.
- **Proof:** Le Cam two-point argument with χ²(p′‖p) = π²·χ²_p(f₁′−f₁), plus local asymptotic normality for the matching upper bound. Experiments: check tightness against the MMD, C2ST and Detectron empirical n* (do they stay ≥ the bound?).
- **Risk:** it is "folklore" to a statistician. **Mitigation:** present it as a proposition that supports Idea 1, not as the headline.
- **Scores:** novelty 3, impact 3, feasibility 5, effort 2.

### Idea 3: When are delayed labels worth waiting for? A crossover for sequential monitoring
- **Claim:** We show that with a label delay of d periods, a sequential delayed-label monitor detects mimicry sooner than the best label-free sequential monitor whenever d < d*(π, n_per_period). Here d* grows as π falls. On BAF, d* ≈ [X] periods at π=1%.
- **Why it matters:** this turns "monitor scores or wait for chargebacks?" into a rule. It also replaces fixed-window power, which the CCWC paper used and reviewers will attack, with detection delay at a controlled average run length (ARL₀), the operational metric.
- **Differs from:** Podkopaev & Ramdas 2022 (labels assumed); Amoukou et al. 2024 and WATCH 2025 (label-free sequential monitors, no rare-class or label-delay analysis in their abstracts); Feng et al. 2024 (score CUSUM, clinical, performativity rather than prevalence).
- **Proof:** CUSUM on the FWDT, alert-rate and labelled-recall increments, with expected delay under drift ≈ log(ARL₀)/KL per step, where KL is ∝ π² label-free and ∝ π labelled, shifted by d. Then simulate on BAF monthly streams with d ∈ {0, 1, 2, 3} months.
- **Risk:** BAF has only 8 months, so sequential evaluation needs resampled streams. **Mitigation:** daily-granularity streams resampled from month pools, as is already done for windows.
- **Scores:** novelty 3, impact 4, feasibility 4, effort 3.

### Idea 4: A monitor portfolio with false-alarm control
- **Claim:** We show that combining a population monitor, a directional score monitor and a delayed-label monitor through e-values keeps the family-wise false-alarm rate at α and raises the optimal attacker's cost by [X] compared with any single monitor.
- **Differs from:** the CCWC paper, which *recommends* running a population and a directional monitor together but never evaluates or calibrates the combination.
- **Scores:** novelty 3, impact 4, feasibility 4, effort 3. Best folded into Idea 1 as the defence.

### Idea 5: The angle diagnostic: predicting any linear monitor's n* from (π, cos θ, D)
- **Claim:** We show that a two-number summary of a shift predicts each monitor's n* within [X]% across mimicry, legitimate-population shift and natural drift, and that it explains why Rabanser et al. found BBSD best while it fails on fraud mimicry.
- **Note:** the CCWC paper already has the angle result for FWDT (predicted 13,283 vs observed 13,335 in Base). Extending it to all monitors and reconciling with Rabanser is new, but modest.
- **Scores:** novelty 3, impact 3, feasibility 5, effort 2.

### Idea 6: A prevalence-robust directional test
- **Claim:** We show that FWDT confuses a rise in fraud prevalence (label shift) with mimicry. Projecting out the label-shift direction removes the confound at a cost of [X]% power.
- **Scores:** novelty 2, impact 3, feasibility 4, effort 2.

### Idea 7: An open benchmark protocol for fraud-model monitors
- **Content:** BAF and ULB with modern baselines (MD3, Detectron-XGB, D3M or a CBPE-type estimator), a published shift taxonomy and seeds.
- **Assessment:** necessary infrastructure, but not a contribution reviewers will credit on its own (G3).
- **Scores:** novelty 2, impact 3, feasibility 4, effort 3.

### Idea 8: Validation on a real bank's data
- **Assessment:** the only route to a "validated real-world result". It is infeasible under your stated constraints unless you have an industry contact (see question 3).
- **Scores:** novelty 4, impact 5, feasibility 1, effort 5.

### Ranking
| Rank | Idea | Novelty | Impact | Feasibility | Effort | Role |
|---|---|---|---|---|---|---|
| 1 | Rarity shield / evasion–detection frontier | 4 | 5 | 4 | 3 | **Core** |
| 2 | Label-delay crossover, sequential monitoring | 3 | 4 | 4 | 3 | **Supporting** |
| 3 | Prevalence-indexed detectability theorem | 3 | 3 | 5 | 2 | **Supporting (theory section)** |
| 4 | Monitor portfolio with e-values | 3 | 4 | 4 | 3 | Folded into 1 as the defence |
| 5 | Angle diagnostic, all monitors | 3 | 3 | 5 | 2 | Folded into evaluation |
| 6 | Benchmark protocol | 2 | 3 | 4 | 3 | Infrastructure |
| 7 | Prevalence-robust FWDT | 2 | 3 | 4 | 2 | Optional, short section |
| 8 | Real-bank validation | 4 | 5 | 1 | 5 | Only with a partner |

### Recommendation
**Core:** Idea 1. **Supporting:** Ideas 3 and 2.

The three answer one question from three angles: *how much fraud can hide from label-free monitoring, and what does it cost to stop hiding it?*
- Idea 2 gives the hard limit on detectability.
- Idea 1 turns that limit into an attacker's achievable damage and measures it with an exact optimal attacker.
- Idea 3 prices the defence: labels remove a √π of the shield, and the label delay decides when that matters.

Any single idea alone is weaker:
- Idea 1 alone invites "where does the bound come from, and what should a bank do about it?"
- Idea 2 alone is folklore.
- Idea 3 alone is an operations note.

Together they make a security paper with a theorem, an exact attack, a defence and an operating rule. Almost none of it overlaps the CCWC submission, so the "≈30% new material" bar is cleared easily (estimated >60% new).

---

## Phase 6: Journal plan

### Candidate journals
Scope and the existence of recent similar work were checked through Semantic Scholar venue-filtered searches, 2023 onward.

| Journal | Fit | Recent similar work (checked) | Conference-extension policy (checked) |
|---|---|---|---|
| **IEEE Transactions on Dependable and Secure Computing (TDSC)**: best fit | security of ML systems, adversarial evasion | "Self-Supervised Adaptation Method to Concept Drift for Network Intrusion Detection" (2025, DOI 10.1109/TDSC.2025.3599321); "Understanding Concept Drift With Deprecated Permissions in Android Malware Detection" (DOI 10.1109/TDSC.2026.3682216) | A current TDSC special-issue call asks for "approximately 30% new material", citing and attaching the conference version ([call](https://www.computer.org/digital-library/journals/tq/cfp-trust-privacy-security-agentic-systems), deadline 15 Jan 2027). The rule for regular submissions is **not confirmed**. IEEE-wide policy requires only "substantial" differences ([ComSoc note](https://comsoc.org/publications/journals/ieee-tcom/information-authors/conference-vs-journal-papers)). |
| **IEEE Transactions on Information Forensics and Security (TIFS)**: stretch | security + drift | "DriftTrace: Combating Concept Drift in Security Applications Through Detection and Explanation" (DOI 10.1109/TIFS.2026.3659398); "Robust Malicious Network Traffic Detection Framework With Automated Drift Detection…" (DOI 10.1109/TIFS.2026.3694664) | IEEE "substantial difference" rule. TIFS-specific percentage **not checked**. |
| **Expert Systems with Applications (ESWA)**: safest | applied ML; published the closest prior work (Sethi & Kantardzic 2018) | "Adversarial Vulnerability Under Temporal Concept Drift: A Longitudinal Study of Android Malware Detection" (2026, DOI 10.1016/j.eswa.2026.133560); "Cluster-specific localized drift detection…" (DOI 10.1016/j.eswa.2026.133370) | **Could not retrieve** (the ScienceDirect guide returned 403). A sister Elsevier journal (EJOR) does not consider extended conference papers, so email the ESWA editorial office before submitting. |

Fallbacks: Knowledge-Based Systems (Aguiar & Cano 2024 drift locality, DOI 10.1016/j.knosys.2024.111535) and Machine Learning (Springer; Korycki & Krawczyk 2023). The Machine Learning journal's ECML-PKDD track excludes extensions, and its 30% rule appears only in special-issue calls ([DS2025 call](https://ds2025.ijs.si/specialIssue/)).

**Advice:** write for TDSC. If the feature-space attacker turns out weak (a large gap to the bound), switch to ESWA or KBS with a monitoring-method framing.

### New material compared with the CCWC paper
| CCWC paper (cite, compress to about 1 page) | New in the journal version |
|---|---|
| π⁻² for first-moment monitors | Ω(π⁻²) for **all** label-free tests; Θ(π⁻¹) labelled; a tightness check |
| FWDT and its angle analysis | FWDT reframed as the Rao score test; used as the defender's best linear monitor |
| Naive, monitor-aware and white-box (no stealth) attackers | **Exact optimal stealth attacker** (LP/QP); feature-space realisation; knowledge ablation |
| Fixed-window power and n* | **Sequential detection delay at fixed ARL₀**; the label-delay crossover d* |
| PSI, KS, MMD, C2ST, BBSD, alert rate | + MD3, Detectron-XGB, D3M or a CBPE-type estimator, CDM (labelled), CUSUM variants |
| BAF only, 5 seeds | BAF + **ULB credit card** (config exists, not yet run); 20 seeds; disjoint fraud pools |
| Cost and fairness section | **Dropped** (or one appendix paragraph) |
| — | Monitor portfolio (e-values) as the defence; a randomised-window defence |

### Experiment plan
- **Datasets:**
  - BAF Base, IV and V for the core results, with I–III in an appendix;
  - ULB credit card (`configs/ulb_monitoring.yaml` exists; ~0.17% fraud per that config);
  - optional: IEEE-CIS Fraud (Kaggle; check its licence terms before use).
- **Baselines to reproduce** (verify code first):
  - **MD3** (Sethi & Kantardzic 2017): simple to implement, and the closest label-free score monitor.
  - **Detectron** (Ginsberg et al. 2023): `rgklab/detectron_xgb` supports gradient-boosted trees.
  - **D3M** (Nguyen et al. 2025) or **Amoukou et al. 2024**: whichever has released code.
  - Plus CDM with delayed labels as the labelled reference.
- **Ablations:**
  - attacker knowledge (full, wrong π, unknown n, unknown monitor set);
  - feasibility constraints (immutable features, cost budget);
  - number of score bins K ∈ {10, 20, 40};
  - FWDT one-sided vs two-sided;
  - monitor ensembles of size 1–4;
  - label delay d ∈ {0, 1, 2, 3} months;
  - window randomisation as a defence.
- **Statistics:**
  - 20 seeds, each with its own fraud pool (no resampling the same frauds across seeds);
  - a block bootstrap over fraud rows for 95% CIs;
  - paired Wilcoxon signed-rank tests with Holm correction across all detector comparisons;
  - a log-log slope with SE and a test against the theoretical slope;
  - for sequential results, ARL₀ calibrated on months 0–5 only, and mean detection delay with a bootstrap CI.
- **Expected figures and tables:**
  - F1: frontier of recall loss against monitor detection probability, one curve per monitor and ensemble;
  - F2: log-log plot of undetectable damage against π, BAF and ULB, with the theory line;
  - F3: detection delay against label delay, showing the crossover d*;
  - F4: gap between score-level bound and feature-space attack;
  - T1: all detectors including the new baselines, with n* or detection delay;
  - T2: knowledge ablation;
  - T3: summary of differences from the CCWC paper (some journals require it).

### Proposed title
**"Rarity as a Shield: Prevalence-Dependent Limits of Label-Free Monitoring against Fraud Mimicry"**

### Contribution bullets
1. A detectability theorem: any label-free monitor needs Ω(π⁻²) samples to see a shift confined to fraud, and a delayed-label monitor needs Θ(π⁻¹). The score test attains the label-free constant.
2. An exact optimal stealth attacker against score-based monitors, posed as a linear or convex program over score bins, together with a cost-bounded feature-space realisation. It shows how much recall an attacker can remove undetected as a function of π and window size.
3. A sequential analysis giving the label delay below which waiting for labels detects mimicry sooner than any label-free monitor.
4. An evaluation on two public fraud datasets against modern label-free monitors, including a monitor portfolio with false-alarm control as the defence.

### Draft abstract (≈200 words; [X] = placeholder, no results exist yet)
> Banks monitor fraud models with label-free drift monitors because confirmed fraud labels arrive weeks late. We ask how much fraud can hide from such monitors. When fraudsters imitate legitimate customers, the monitored distribution moves only through the fraud fraction π. We prove that any label-free monitor then needs Ω(π⁻²) observations, while a monitor that reads delayed labels needs Θ(π⁻¹), and we show that a fraud-directed score test attains the label-free limit. Turning the limit around, we formulate an exact optimal stealth attacker as a linear program over score bins and realise it with cost-bounded feature changes. On the Bank Account Fraud benchmark and the ULB credit-card data, the attacker removes [X]% of the model's recall at π = [X] and windows of [X] applications without raising any of [X] label-free monitors, including MD3, Detectron and a learned error proxy. The undetectable damage grows as π falls, with slope [X] against a predicted −1. Delayed labels cut this damage by [X]×, and a sequential analysis shows that they detect mimicry sooner whenever the label delay is below [X] periods. A monitor portfolio with e-value false-alarm control raises the attacker's cost by [X]. Rarity shields fraudsters from label-free monitoring; only labels, even late ones, remove the shield.

### Section outline
1. Introduction: dashboards without labels; the question; contributions; relation to the CCWC paper.
2. Related work: label-free and harmful-shift monitoring; imbalance-aware drift; adversarial drift and evasion; fraud monitoring; PSI statistics.
3. Setting and threat model: mixture model, monitors, attacker knowledge and capabilities, feasibility.
4. Limits of detectability: the theorem, the labelled rate, attainment by the score test (CCWC results recalled briefly).
5. The optimal stealth attacker: the LP/QP, the undetectable-damage bound, feature-space realisation.
6. Sequential monitoring and label delay: CUSUM, ARL₀, the crossover d*.
7. Defences: monitor portfolio with e-values, randomised windows.
8. Experimental setup: datasets, leakage rules, baselines, statistics.
9. Results: the frontier, scaling with π, the realisation gap, the delay crossover, the defences.
10. Discussion and limitations: semi-synthetic data, attacker knowledge, what banks should do.
11. Conclusion. Appendix: proofs, extra variants, full tables.

### "Reviewer 2" critique and how to head each point off
1. **"The theorem is a textbook Le Cam bound."** Say so first. Cite the classical sources, and make the claim the monitoring consequences (labels buy √π; the score test attains the constant) plus the empirical tightness.
2. **"A score-level attacker is fictional, since fraudsters edit features, not scores."** The feature-space realisation with immutable features and a cost budget is in the main text, and the gap to the bound is reported honestly.
3. **"An omniscient attacker is unrealistic."** Knowledge ablation, plus Kerckhoffs. Also show that targeting only the alert rate (the one monitor every bank runs) already gets [X]% of the damage.
4. **"BAF is GAN-generated and the shifts are injected."** Second dataset (ULB). State plainly that no real bank data was used. Keep the claims structural (scaling with π) rather than numeric.
5. **"This is the CCWC paper again."** A difference table (T3), CCWC material compressed to one page and cited, a new title and abstract.
6. **"The defender would just randomise windows or hide monitors."** Evaluated as a defence in Section 7, with its cost in detection delay.
7. **"Too few seeds; correlated windows."** 20 seeds with disjoint fraud pools, a block bootstrap and Holm-corrected paired tests.
8. **"Missing modern baselines."** MD3, Detectron and D3M or Amoukou, with code links and settings in the appendix.

### Week-by-week plan (12 weeks; adjust to your answer on time)
| Week | Work |
|---|---|
| 1 | Full-text reading of the 8 ★ papers; confirm the TDSC regular-submission policy and the ESWA policy by email; fix the threat model in `docs/theory.md`. |
| 2 | Write and check the proofs (theorem + undetectable-damage bound); add pytest checks of the bound on synthetic histograms. |
| 3 | LP/QP attacker in `src/fraudmon/attack_opt.py` with tests; run it on the Gaussian generator, comparing theory and LP. |
| 4 | LP attacker on BAF Base, IV and V, 5 seeds (pilot); frontier figure F1 (pilot). |
| 5 | Feature-space realisation (cost-bounded, feasibility constraints); measure the gap (F4). |
| 6 | Baselines: MD3 implementation; Detectron-XGB and D3M/Amoukou wrappers; pytest for each. |
| 7 | Run ULB monitoring (existing config), then the ULB attacker. |
| 8 | Sequential module: CUSUM, ARL₀ calibration on months 0–5, the label-delay crossover (F3). |
| 9 | Defences (e-value portfolio, randomised windows); knowledge ablation (T2). |
| 10 | Full 20-seed runs on Colab; inference script (bootstrap, Holm); all tables regenerated from `results/`. |
| 11 | Write Sections 3–9; update `results/SUMMARY.md` honestly, including any negative results. |
| 12 | Introduction, related work, abstract with real numbers, Reviewer-2 pass, difference table, submission. |

**Fallback (AGENTS.md Phase-9 spirit):** if the optimal attacker's undetectable damage is small, so that monitors are not easily evaded, that is the paper: "label-free monitors are harder to evade than feared once ensembled". It goes to ESWA or KBS with the same experiments and an honest frame.

---

## Not verified
- TDSC's rule for regular (non-special-issue) submissions.
- TIFS's and ESWA's extension policies; the ESWA guide was blocked (HTTP 403).
- The CCWC 2027 dates, which come from an aggregator site, and whether CCWC proceedings appear in IEEE Xplore.
- Code availability for D3M, Amoukou et al. and WATCH.
- The undetectable-damage scaling √(a/n)/π is my own derivation and needs a careful proof before it goes in the paper.
