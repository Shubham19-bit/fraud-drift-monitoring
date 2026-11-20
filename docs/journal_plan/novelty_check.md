# Novelty check of the Phase 5 ideas (2026-11-17)

This checks the ideas in `phase5-6_plan.md`, particularly the core idea and the two supporting ideas. Papers are tagged [abstract only] unless stated otherwise. No full texts were read in this pass.

## Searches run (in addition to the Phase 2 protocol)
1. `stealthy attack detectability performance tradeoff KL divergence chi-square detector stochastic control Bai Pasqualetti Gupta`
2. `Adversarial Evasion in Non-Stationary Malware Detection: Minimizing Drift Signals through Similarity-Constrained Perturbations`
3. `attacker evades drift detector while degrading classifier accuracy optimal undetectable distribution shift bound model monitoring` (extended)
4. `fraud detection adversarial attack evade model monitoring alert rate dashboard stealth constraint linear program score distribution` (extended)
5. `sample complexity detecting change in minority class distribution unlabeled versus labeled samples prevalence lower bound mixture "class prior" drift detection theory` (extended)
6. `verification latency delayed labels versus unsupervised drift detection detection delay tradeoff when to wait for labels concept drift` (extended)
7. `detecting adversarial mimicry camouflage fraudsters population-level statistical test undetectable rare class adversary …`
8. `Žliobaitė "Change with delayed labeling: when is it detectable?"`
9. `combining multiple drift detectors e-values false alarm control monitoring portfolio deployed model`
10. `label-free monitoring cannot detect class-conditional shift minority fraud undetectable recall loss bound prevalence …` (extended)

## New prior work found (not in the Phase 1–4 review)
| Paper | What it does | Threat to |
|---|---|---|
| Bai, Pasqualetti, Gupta, "Data-Injection Attacks in Stochastic Control Systems: Detectability and Performance Tradeoffs", arXiv:1704.00748 (Automatica 2017 per later citations; venue not confirmed) | Defines ε-stealthiness through a KL budget, independent of the detector, and bounds the damage an undetectable attacker can do | **Idea 1, concept**: "max damage under a detectability budget" is an established template |
| Russo & Proutiere, "Balancing detectability and performance of attacks on the control channel of MDPs", arXiv:2109.07171 | Information-theoretic trade-off between attack efficiency and detectability | Idea 1, concept |
| Acharya & Zhang, "Adversarial Evasion in Non-Stationary Malware Detection: Minimizing Drift Signals …", arXiv:2604.21310 (Apr 2026) | Adversarial malware that evades the classifier *and* keeps drift-monitor signals low (KL, ℓ2 and MMD regularisers); reports an evasion–detectability trade-off | **Idea 1, ML framing**: the same question in malware, empirical only, no prevalence, no optimal attacker, no bound |
| Carminati et al., "Security Evaluation of a Banking Fraud Analysis System", ACM TOPS 2018, DOI 10.1145/3178370 | Mimicry attacks against BankSealer on real data from a large Italian bank; feasibility and cost | **Mimicry in banking fraud is not new**. Their target is the per-user anomaly detector, not a population drift monitor |
| Grosse et al., "On the (Statistical) Detection of Adversarial Examples", arXiv:1702.06280 | MMD test on sample sets. Their own excerpt says the test is less confident when the adversarial share is small (dilution) | Idea 2: qualitative dilution effect, with no rate |
| Žliobaitė, "Change with Delayed Labeling: When is it Detectable?", ICDM Workshops 2010, DOI 10.1109/ICDMW.2010.49 | **Abstract not found.** The title asks the same question as Idea 3 | **Idea 3, possibly a direct overlap. Must read before claiming anything** |
| Solozobov, "Evidence Sufficiency Under Delayed Ground Truth", arXiv:2604.15740; "Label-Free Detection of Governance Evidence Degradation in Risk Decision Systems", arXiv:2604.17836 (2026) | Label-free proxy monitoring for fraud (IEEE-CIS) and credit (Lending Club) with injected drift; formalises how label latency degrades evidence | Idea 3 framing, and **gap G3** (label-free monitors *are* now evaluated on fraud data, though not under class-located shift) |
| Han et al., "Label Complexity of Useful Class-Conditional Prediction Sets under Distribution Shift", arXiv:2607.18088 | Label-free rules cannot identify class-conditional quantities; Θ(ε⁻²) labels per class | Idea 2, adjacent (coverage, not detection; no prevalence law) |
| Mendelson, Paouris, Vershynin, "Can we spot a fake?", arXiv:2410.18880 | Largest undetectable corruption radius ≈ twice the Gaussian width of the adversary's set | Idea 1, adjacent (a theory of undetectable fakes, not mixtures or prevalence) |
| Multi-stream e-detectors, arXiv:2501.04130 (title not recorded; seen in a search excerpt) | e-detectors with e-BH and e-Bonferroni for false-alarm control across streams | Idea 4: the combination machinery exists. Applying it to heterogeneous drift monitors appears not to have been done |

## Verdict per idea

### Idea 1: the stealth attacker / "rarity as a shield". **Novel in its specific form, not in concept.** Novelty drops from 4 to 3.
- **Already done:**
  - the detectability-versus-damage trade-off under an information budget (Bai et al. 2017; Russo & Proutiere 2021);
  - evading the classifier while keeping drift monitors quiet (Acharya & Zhang 2026, malware);
  - mimicry attacks on a bank's fraud system (Carminati et al. 2018);
  - undetected drift streams (Hinder et al. 2024).
- **Not found anywhere:**
  - (a) the fraud **prevalence π as a multiplier on the attacker's stealth budget**: undetectable fraud-conditional shift ∝ 1/(π√n) against label-free monitors versus ∝ 1/√(nπ) with labels;
  - (b) an **exact optimal attacker** against score-histogram monitors, posed as an LP/QP over score bins;
  - (c) measuring the gap between that bound and a feasible feature-space attack on tabular fraud data.
- **Required reframing:** the headline must not be "attackers can evade monitors" or "there is a stealth–damage trade-off". It must be "*rarity* inflates the stealth budget by 1/π, and here is the exact frontier". Cite Bai et al. as the template and position the work as bringing that template to class-imbalanced ML monitoring.
- **Risk:** the field is moving. Acharya & Zhang appeared in April 2026, and a prevalence analysis is an obvious next step for someone. Move fast.

### Idea 2: the Ω(π⁻²) label-free / Θ(π⁻¹) labelled theorem. **Unstated folklore.** Novelty 2.
- No paper found states it for monitoring. The mathematics is a standard Le Cam / mixture-χ² argument, and qualitative dilution is known (Grosse 2017; Korycki & Krawczyk 2021; CDM 2022).
- Keep it as a short proposition that supports Idea 1, cited to the classical sources. Never make it the headline.

### Idea 3: the label-delay crossover d*. **At risk.** Novelty 2–3, pending one paper.
- Žliobaitė 2010 asks "when is change detectable with delayed labels?" by its title. If it derives a detectability condition, Idea 3 shrinks to "the same question with prevalence and an adversary". Solozobov 2026 already formalises how label latency degrades evidence in fraud/credit monitoring, though without a detection-delay rule. Practitioner guidance is qualitative ("wait if labels are fast").
- **Action:** read Žliobaitė 2010 in full before investing any time. If it overlaps, keep only the π-dependence of d* as a corollary of Idea 1 rather than a separate contribution.

### Idea 4: monitor portfolio with e-values. **Probably new as an application, generic as a method.** Novelty 2–3. It stays as the defence section of Idea 1.

### Gap G3 (benchmark of monitors on fraud data)
- **Weakened.** Solozobov 2026 evaluates label-free monitors on IEEE-CIS and Lending Club with injected drift. What is still unaddressed is shift *located in the fraud class* (mimicry) on public banking data. Add both papers to related work.

## Bottom line
The package is still a journal paper, but the honest novelty claim is narrower than in `phase5-6_plan.md`:

> **New:** prevalence-indexed stealth budget; exact optimal attacker against score monitors; label-free vs labelled shield comparison on tabular fraud.
> **Not new (cite):** stealth–damage trade-offs (Bai 2017), evading drift monitors (Acharya & Zhang 2026; Hinder 2024), mimicry against bank fraud systems (Carminati 2018), dilution of population tests (Grosse 2017).

## Read in full before writing (in this order)
1. Žliobaitė 2010 (decides whether Idea 3 survives)
2. Acharya & Zhang 2026 (closest ML competitor for Idea 1)
3. Bai, Pasqualetti, Gupta 2017 (the template the bound must cite and differ from)
4. Carminati et al. 2018 (banking mimicry; the related-work positioning)

## Not verified
- The venue of Bai et al. (Automatica 2017 is assumed from later citations).
- The title and authors of arXiv:2501.04130.
- Žliobaitė 2010's content (title only).
- The "~3% ASR" in Acharya & Zhang, which comes from a third-party review and is not used here.
