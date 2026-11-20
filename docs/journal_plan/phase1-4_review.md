# Journal-extension review: Phases 1–4 (gaps, before ideas)

Date of search: 2026-11-17. Paper reviewed: `paper/main.tex`, "Monitoring Banking Fraud Models under Mimicry and Drift" (IEEEtran conference draft, 6 Nov 2026). Numbers about this paper come from `results/tables/macros.tex`.

**Assumptions** (the input fields were blank):
- Status: an earlier conceptual version ("Trustworthy AI for Banking Cybersecurity…") was rejected at IEEE UEMCON 2026 (`legacy/reviews.md`). The current draft is a full rewrite and has not been submitted.
- Target: not chosen. Journals come in Phase 6.
- Constraints: CPU/Colab compute, public data only (BAF, plus the ULB credit-card set already configured), a single author team, about 12 weeks.
- Fixed: BAF as the main benchmark, the LightGBM model, and the AGENTS.md rules (test months 6–7 only, no invented numbers).

---

## Phase 1: Taking the paper apart

**Problem.** How large does a window have to be before a drift monitor notices that fraudulent applications have started to look legitimate ("mimicry")? And which monitors are least blind to it?

**Claimed contributions.**
1. A π⁻² scaling law for the minimum detectable window of "population-level, first-moment" label-free monitors (PSI, a one-feature KS test, an alert-rate test) under a fraud-only shift. A labelled monitor scales as π⁻¹. The law is supported on a Gaussian generator (slopes −2.27 to −1.84) but not tested on BAF.
2. FWDT, a weighted score-bin test whose weights are w_b ∝ (f₁−f₀)/p_b, plus a delayed-label variant.
3. A BAF evaluation covering mimicry, a legitimate-population shift, natural drift, three attackers, and a cost/fairness simulation.

**Method.** Quantile-binned score histogram. FWDT is a linear statistic with a one-sided alarm. Thresholds come from the 95th percentile on null windows drawn from month 5.

**Assumptions.**
- *Stated:* the fraud-only shift leaves f₀ and π unchanged; mimicry has the form f₁′=(1−t)f₁+t f₀; the expansion holds for small |πη_b|; the angle analysis assumes an N(0,1) null.
- *Hidden:*
  - (a) π is known or stable within a window. A real prevalence change (label shift) moves the FWDT statistic in the same direction as mimicry.
  - (b) The reference f₁ is estimated from about 600–700 month-5 frauds and is treated as exact. That estimation noise is not in Var(T) for FWDT-static.
  - (c) Fixed-size windows are evaluated independently. Real monitoring is sequential, so what matters operationally is detection delay at a controlled false-alarm rate, not power at a fixed n.
  - (d) The mimicry transform moves features by quantile mapping toward the legitimate marginals. Each feature moves independently, which a real fraudster bound by feasibility constraints would not do.
  - (e) BAF is GAN-generated. Its "temporal drift" is whatever the generator preserved.

**Setup, metrics, baselines.** BAF variants Base, IV and V for monitoring; II and III added for cost. Metrics: power at 5% nominal false-alarm rate, n* (80% power), recall drop, cost ratio, FPR gap. Baselines: PSI, KS, MMD, C2ST, BBSD, alert rate, plus a labelled upper reference.

### Ten things a tough journal reviewer will attack

1. **The π⁻² law is close to textbook, and the paper's restriction to it is too weak.** For a fixed shift f₁→f₁′, the χ² (or Hellinger) divergence between the two mixtures is π²·χ²-type(f₁′,f₁ | p). By Le Cam's two-point argument, *every* label-free test then needs n ≳ c/π², not only first-moment ones. The draft says a non-linear test "may give a different exponent", and a statistically trained reviewer will say that is wrong in the fixed-shift regime and that the result is known from contamination/mixture testing. The null side is also not new: Yurdakul & Naranjo (2020) already give the asymptotic χ² null of rescaled PSI with size- and bin-dependent critical values. *(This is my own derivation. Check it before relying on it; see Phase 4, G1.)*
2. **FWDT is a known statistic under a new name.** Take the score of the mimicry parameter t at t=0. Under f₁′=(1−t)f₁+tf₀, the per-observation score is π(f₀−f₁)/p, which is exactly FWDT's weight vector with the sign flipped. FWDT is therefore the Rao score (locally most powerful) test for t. Calling it that is fine and is actually a stronger framing, but not saying it invites "renamed classical test".
3. **The method does not beat the simplest baseline significantly.** FWDT beats the alert rate in 15/15 variant–seed pairs, yet the Holm-adjusted p is 1.00, and five seeds cannot reach significance by construction (minimum sign-test p = 0.0625). FWDT-delayed is indistinguishable from the alert rate.
4. **There is one semi-synthetic benchmark, and the attack is synthetic.** All real-data results come from BAF, which is GAN-generated. The mimicry is injected, and the one "real" fraud-only shift (Variant V, columns x1/x2) is a column the benchmark itself appends. The scaling law cannot be tested on BAF at all.
5. **The baselines are a 2019-era set.** Missing:
   - margin-density drift detection (MD3; Sethi & Kantardzic, the closest label-free score monitor);
   - class-conditional monitoring with delayed labels (CDM, 2022);
   - label-free performance estimation (average confidence/CBPE, ATC, D3M);
   - sequential and anytime-valid monitors (Podkopaev & Ramdas 2022; Amoukou et al. 2024; WATCH 2025);
   - harmful-shift tests (Detectron 2023).
6. **The evaluation protocol is not the operational one.** Fixed windows with an n* grid of six points, interpolated and often right-censored. Practitioners and the sequential-monitoring literature report detection delay against average run length or false-alarm control. Realised false-alarm rates of 5.0–6.6% also exceed the nominal 5%.
7. **The statistics are fragile.** Five seeds. Windows at large nπ resample the same few hundred frauds, so they are correlated. MMD and C2ST run on only 50–100 windows (MC half-width 0.10–0.14). The number of bins K=20 was never varied.
8. **The threat model stops where it gets interesting.** The monitor-aware attacker constrains PSI, which was already blind, so the experiment shows nothing. The attacker that matters, one that keeps the *score* monitor below threshold while lowering recall, is explicitly left out. Prior work on distributional evasion (Kaya et al. 2022) and on drift adversarials (Hinder et al. 2024) makes this omission conspicuous.
9. **The focus is diluted.** The cost and fairness study is descriptive and single-setting: an assumed backlog price, credit limit as a loss proxy, months 4–5 reused. SHAP and cascade results exist in `results/` but not in the paper. The headline message gets lost in hedges.
10. **The related work is thin and self-described as an "informal search".** About 15 references. It misses fraud-specific monitoring (Feedzai's SAMM 2019 and Feature Monitoring 2022), imbalance-aware drift detection beyond one paper, the PSI-statistics line (Yurdakul & Naranjo, Taplin & Hunt, Potgieter et al.), adversarial drift (Sethi & Kantardzic 2018; Korycki & Krawczyk 2023) and both recent drift surveys.

What is genuinely good, and should be kept:
- The honest reporting.
- The clean finding that every input and score-distribution monitor is right-censored at π=0.03 with up to 50k applications, while recall drops by 0.16–0.25.
- The angle analysis, which predicts mimicry n* within about 5% (13,283 predicted vs 13,335 observed in Base).
- The observation that natural drift has the *opposite sign* to the fraud direction. That last one is a real, non-obvious empirical fact.

---

## Phase 2: Systematic search

### Protocol
- **Search strings** (Boolean; run on Semantic Scholar bulk search, years 2015 onward, plus web search across arXiv, PMLR, NeurIPS, IEEE and ScienceDirect landing pages):
  - `("drift detection" OR "concept drift" OR "dataset shift") AND fraud`
  - `"concept drift" AND (imbalanced OR "minority class") AND detection`
  - `("label-free" OR unlabeled OR "without labels") AND monitoring AND ("distribution shift" OR drift)`
  - `"population stability index"`
  - `"adversarial concept drift" OR "adversarial drift"`
  - `"harmful distribution shift" AND detection`
  - Targeted gap checks: `drift detector power prevalence minority sample size`; `directional/weighted score histogram test locally most powerful drift`; `Bank Account Fraud concept drift detection monitoring`; `evading drift detectors stealth`.
- **Sources:** Semantic Scholar (an index covering IEEE Xplore, ACM, Springer, Elsevier and arXiv metadata), arXiv API, Google-backed web search, PMLR/NeurIPS proceedings pages. Scopus and IEEE Xplore were not queried directly (no access from this environment).
- **Window:** 2015–2026 for screening. Foundational older work (Gama 2014, Dal Pozzolo 2014/2015, Donoho & Jin 2004) is kept from the existing bibliography.
- **Inclusion:**
  - (i) the paper monitors or detects shift in a deployed classifier, or studies fraud under drift, or covers PSI statistics, or covers adversarial evasion of monitors;
  - (ii) the method is empirical or theoretical with a stated evaluation;
  - (iii) English.
- **Exclusion:**
  - adaptation-only papers with no monitoring component (unless fraud-specific and highly cited);
  - non-ML "stability index" uses (ecology, neuroscience);
  - retracted papers;
  - pure application papers reporting only accuracy on the ULB dataset.

### Snowballing
Forward citations ("cited by") were pulled for five anchor papers: Rabanser et al. 2019; Sethi & Kantardzic 2017 (MD3); Korycki & Krawczyk 2021; Podkopaev & Ramdas 2022; Jesus et al. 2022 (BAF). Backward snowballing was done by reading the related-work lists of Amoukou 2024, du Pisanie 2023 and Korycki 2021, as cited in their abstracts and introductions.

### Counts (PRISMA-style)
| Stage | Count |
|---|---|
| Keyword records (Semantic Scholar, 6 queries) | 1,797 (1,749 unique) |
| Forward-citation records (5 anchors) | 907 unique |
| Web-search hits (24 searches) | ≈240 |
| **Found (total, before deduplication across channels)** | **≈2,890** |
| Kept after title screening (keyword rules + manual) | 120 + 168 + ≈40 web = **≈330** (overlapping) |
| Abstract read closely | **≈40** |
| Full text or key passages read | 1 (du Pisanie et al. 2023, PSI section and references) |
| **Included in synthesis matrix** | **20** |

**Honest caveat.** "Read closely" here means the abstract plus the excerpts the search returned. Ground rule 1 asks for 20 full-text reads, and I did not do that. Every matrix row below is tagged [abstract only] unless stated otherwise. A full-text pass on the 8 papers marked ★ is the first task before writing.

### Must-finds
- **State of the art, label-free harmful-shift monitoring:** Amoukou et al., NeurIPS 2024 (sequential, error-estimator proxy); Nguyen et al., NeurIPS 2025 (D3M, disagreement-based); Prinster et al., ICML 2025 (WATCH, weighted conformal martingales).
- **Latest surveys:** Hinder, Vaquet & Hammer 2024 (unsupervised drift monitoring, Frontiers AI, Parts A/B); Bayram et al. 2022 (performance-aware detectors, KBS); Aguiar, Krawczyk & Cano 2024 (imbalanced streams, Machine Learning).
- **Single closest paper:** Sethi & Kantardzic, "Handling adversarial concept drift in streaming data", *Expert Systems with Applications* 2018 (DOI 10.1016/j.eswa.2017.12.022). It frames drift as adversarial, designed to avoid unsupervised detectors, and uses a margin-density score monitor plus a small labelled budget. It does **not** model prevalence, give a scaling law, or use fraud data. For the "minority-class drift is invisible to pooled monitors" claim, the closest papers are Korycki & Krawczyk (ICDE 2021) and Stucchi et al. (CDM, IJCNN 2022), and both are qualitative.

---

## Phase 3: Synthesis

### Taxonomy
1. **Population input monitors.** PSI/CSI, KS, MMD, C2ST, streaming histogram tests (Feedzai FM). Label-free, model-agnostic, blind to minority-only shift.
2. **Model-output label-free monitors.**
   - (a) distribution tests on the score (BBSD);
   - (b) score-region counts (alert rate; MD3 margin density);
   - (c) performance estimators (average confidence/CBPE, ATC);
   - (d) disagreement or error-proxy monitors (D3M; Amoukou 2024);
   - (e) **directional score tests (FWDT)**.
3. **Label-based monitors.** Error-rate detectors (DDM/ADWIN family; Bayram survey), class-conditional monitors (CDM), sequential risk tests with confidence sequences (Podkopaev & Ramdas; Timans 2025).
4. **Imbalance-aware drift detection.** RBM-IM, class-wise streaming, locality analysis (Aguiar & Cano).
5. **Adversarial drift and evasion of monitors.** Predict-Detect (Sethi), poisoning-robust detection (Korycki 2023), drift adversarials (Hinder 2024), distributional evasion (Kaya 2022), evasion under drift in NIDS (Apruzzese 2024).
6. **Fraud-specific drift handling.** Delayed feedback (Dal Pozzolo 2015), incremental learning (Lebichot 2021), shift quantification (Lucas 2019), SAMM monitoring (Pinto 2019).
7. **PSI statistics.** Asymptotic χ² null (Yurdakul & Naranjo 2020), critiques and alternatives (du Pisanie 2020/2023; Taplin & Hunt 2019 PAI; Potgieter 2023 PRS).

### Comparison matrix (20 papers)
"Best result" is taken only from the source's abstract or search excerpt. "Qual." means no number appears there. All rows are [abstract only] unless marked.

| # | Ref | Year | Venue | Method | Data / setup | Metrics | Best result (source) | Key assumption | Limitation (vs. this paper) | Validation |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 ★ | Sethi & Kantardzic | 2018 | ESWA | Predict-Detect, margin-density adversarial drift detection | drift-induced + cybersecurity streams | detection, label budget | "operates with <6% labeled data, on average" (abstract) | adversary evades unsupervised detectors | no prevalence model, no fraud data, no optimality | real + synthetic streams |
| 2 ★ | Sethi & Kantardzic (MD3) | 2017 | ESWA | margin density as label-free drift signal | drift-induced + cybersecurity | false alarms | "significantly fewer false alarms" than feature-based detectors (qual.) | margin region carries drift signal | heuristic statistic; no π dependence | real + synthetic |
| 3 ★ | Korycki & Krawczyk | 2021 | ICDE | RBM-IM, per-class reconstruction error | multi-class imbalanced streams | detection | qual.: pooled detectors "biased towards the majority classes" | labels available in stream | needs labels; no scaling law | synthetic + real streams |
| 4 ★ | Stucchi, Frittoli, Boracchi (CDM) | 2022 | IJCNN | class-conditional QuantTree change detection | synthetic + real streams | delay, ARL | qual.: beats pooled monitoring when few classes drift | class labels available | label delay not modelled; imbalance not discussed | synthetic + real |
| 5 | Kannangara & Thayasivam | 2026 | AAIML | class-wise streaming wrapper for any detector | not stated in abstract | win/tie rate | "outperformed or matched … in 84.26%" of evaluations | labels per class | heuristic; small venue | not stated |
| 6 | Aguiar, Krawczyk, Cano | 2024 | Machine Learning | survey + benchmark of imbalanced stream learners | 515 streams, 24 algorithms (search excerpt) | many | — (survey) | — | learning, not monitoring | benchmark |
| 7 ★ | Amoukou et al. | 2024 | NeurIPS | sequential harmful-shift test via learned error proxy | covariate, label and natural shifts | power, false alarm | qual.: "high power and false alarm control" | error estimator transfers | balanced benchmarks; no adversary; no π | real data |
| 8 | Podkopaev & Ramdas | 2022 | ICLR | confidence-sequence risk tracking (labels) | simulated + real | power, FA control | qual. | labels arrive | needs labels; π cost not analysed | sim + real |
| 9 | Nguyen et al. (D3M) | 2025 | NeurIPS | disagreement-based deterioration monitor | benchmarks + internal-medicine data | FPR/TPR, sample complexity | qual. + "sample complexity bounds" | disagreement tracks error | not imbalanced or adversarial | real data |
| 10 | Prinster et al. (WATCH) | 2025 | ICML | weighted conformal test martingales | not in abstract | detection | qual. | exchangeability weights | not fraud or imbalanced | — |
| 11 | Ginsberg et al. (Detectron) | 2023 | ICLR | PQ-learning harmful covariate shift test | image/tabular benchmarks | power at small n | qual.: best "with about ten test examples" (search excerpt) | covariate shift | label/conditional shift not covered | real |
| 12 | Garg et al. (ATC) | 2022 | ICLR | thresholded confidence accuracy estimate | vision/NLP shifts | estimation error | "2–4× more accurate" than prior methods (abstract) | confidence calibrated under shift | fails under class-conditional shift by their own impossibility note | real |
| 13 | Kivimäki et al. | 2024 | JAIR | theory of average-confidence performance estimation | — | estimation | qual. | calibration | same as ATC | theory + exp. |
| 14 ★ | Hinder, Vaquet, Hammer | 2024 | arXiv (ESANN per S2) | constructing drift adversarials against window detectors | KS, ADWIN, Page-Hinkley | evasion | qual. | attacker controls the stream | unsupervised, generic data; no model-harm objective | theory + empirical |
| 15 | Kaya et al. (SIA) | 2022 | ICML | statistical-indistinguishability attack | DNN representations, images | samples to detect | ">1000 samples vs <50" (slides; **unverified**) | attacker knows representation | images, not tabular fraud | empirical |
| 16 | Korycki & Krawczyk | 2023 | Machine Learning | drift detection robust to poisoning | streams | detection | qual. | poisoning model | not evasion of monitors by mimicry | empirical |
| 17 | Pinto, Sampaio, Bizarro (SAMM) | 2019 | arXiv (Feedzai) | unsupervised streaming monitor + explanations | 5 real fraud datasets, >22M transactions | detection, explanations | qual. | — | no power analysis; no adversary | real fraud data |
| 18 | Dal Pozzolo et al. | 2015 | IJCNN | delayed-supervision adaptation | real card transactions | AP, alerts | qual. | feedback vs delayed labels | adaptation, not monitoring | real data |
| 19 ★ | Yurdakul & Naranjo (via du Pisanie 2023, full passage read) | 2020 | J. Risk Model Validation | asymptotic χ² null of rescaled PSI | — | critical values | critical values depend on n and #bins | iid, no shift structure | null only; no power vs π | theory |
| 20 | Jesus et al. (BAF) | 2022 | NeurIPS D&B | GAN-generated bank-account-fraud suite | 6 × 1M rows, 8 months | recall@5%FPR, FPR ratio | — (dataset) | generator preserves dynamics | semi-synthetic | dataset |

Also screened and cited in Phase 4 but not in the matrix: Rabanser 2019; Lipton 2018; Jang 2022 (sequential C2ST); Zhang 2023 (attributing shifts); Feng 2024 (score-based CUSUM, AISTATS); Taplin & Hunt 2019; Potgieter 2023; du Pisanie 2023; Conde 2022 (FM); Lucas 2019; Lebichot 2021; Cartella 2021; Kireev 2023; Apruzzese 2024; Timans 2025; Pereira 2025 (BAF, transfer learning); Ahmad 2026 (BAF, spiking transformer); Shen 2026 (KDD, label delay + drift); Ahmed 2026 (label-free monitoring audit, NIDS); Bayram 2022.

### Trends
1. The field is moving from "detect any shift" to "detect *harmful* shift" (Podkopaev, Ginsberg, Amoukou, D3M) and from fixed windows to **sequential, anytime-valid** tests (Podkopaev, WATCH, Timans, Feng's CUSUM).
2. Imbalance-aware detection exists, but it is **label-based** (RBM-IM, CDM, class-wise). Label-free monitoring of minority-class shift has no dedicated method.
3. Adversarial drift went quiet from 2018 to 2022 and came back in 2023–2024 (Korycki poisoning, Hinder drift adversarials, Apruzzese).
4. BAF is used for model, fairness and transfer-learning studies (Pereira 2025, Ahmad 2026), **not** for evaluating monitors.

### Contradictions
- Rabanser et al. find score-based BBSD the best general detector. This paper finds BBSD right-censored under fraud mimicry. Both can be true, because Rabanser's shifts are population-wide. That is a publishable reconciliation.
- Label-free performance estimators assume calibration carries over under shift. Garg et al. themselves note that accuracy estimation is impossible without assumptions on the shift, and class-conditional mimicry is exactly the case where confidence moves the wrong way. No paper tests this on fraud.

### Open problems the authors list themselves
- Korycki & Krawczyk 2021: robustness to adversarial drift (future work).
- Hinder et al.: robust detectors against drift adversarials.
- Apruzzese et al.: evasion under drift is "an open problem".
- This draft: a stealth-constrained score attacker.

---

## Phase 4: Gaps, each backed by evidence

Each gap below lists what is missing, evidence that it is still open, the exact searches run, and the closest work with where it falls short.

### G1. Theoretical: no prevalence-indexed detectability bound for label-free monitoring of a minority-class-only shift
- **What's missing:** a stated lower bound showing that *any* label-free monitor needs n = Ω(π⁻²) samples for a fixed minority-only shift, while labelled monitors need Θ(π⁻¹). Also matching upper bounds (the score test attains the constant), and how label delay d trades against them.
- **Still open per:** Korycki & Krawczyk 2021, CDM 2022 and Kannangara 2026 all state qualitatively that pooled detectors miss minority drift, with no rate. Yurdakul & Naranjo 2020 give only the PSI null. Hinder et al.'s survey covers unsupervised detection with no prevalence analysis [abstract only].
- **Searches run:** `drift detector power depends on class prevalence minority class shift sample size scaling "inverse square" label-free monitoring` (extended); `detecting class-conditional distribution shift unlabeled rare class prevalence detection power sample size` (extended); `minimax detection sparse contamination mixture proportion epsilon sample complexity …`; Semantic Scholar `concept drift imbalanced minority class detection` (38 hits) and `label-free model monitoring distribution shift detection` (19 hits). None returned a prevalence-indexed rate for monitoring.
- **Closest work:** the sparse-mixture and contamination detection theory (Donoho & Jin 2004; Ingster-type χ² lower bounds). It covers a different regime (contamination fraction shrinking with n) and is not connected to ML monitoring.
- **Caveat (be ready for it):** in the fixed-π regime the bound is a short consequence of Le Cam plus mixture χ² algebra. The contribution is the *monitoring statement and its consequences* (labels buy a power of π; directional tests attain the constant), not deep new mathematics. A stats reviewer may call it folklore, so present it as a proposition with a one-paragraph proof, not as the headline.

### G2. Methodological: no label-free monitor designed for, and shown optimal against, the fraud-to-legitimate direction
- **What's missing:** a monitor derived as the locally most powerful test for mimicry, with its known failure set (shifts with the opposite sign) characterised. FWDT is that, once it is framed as a Rao score test.
- **Still open per:** MD3 (Sethi 2017) counts scores in the margin heuristically [abstract only]. Alert-rate monitoring is a single indicator bin. BBSD tests the whole score distribution with no direction (Rabanser 2019).
- **Searches run:** `directional weighted score histogram test drift detection fraud direction score bins locally most powerful test model score monitoring` (extended; only blogs and repos computing score PSI came back); Semantic Scholar `drift detection fraud` (420 hits, screened by title: none directional).
- **Closest work:** MD3 margin density. It is a score-region statistic with no optimality or direction argument and no prevalence analysis.
- **Strength:** moderate. On its own this is incremental ("a better weighting of a score histogram"). It only carries weight together with G1 and G4.

### G3. Evaluation and dataset: no controlled benchmark of drift monitors on bank fraud separating fraud-only, legitimate-only and natural shift
- **What's missing:** a reproducible protocol on public banking data where the shift's location (fraud rows, legitimate rows, or both), its harm (recall vs FPR) and the monitor's alarm are measured jointly.
- **Still open per:** BAF follow-ups use it for transfer learning (Pereira et al., ECML-PKDD 2025) and model architectures (Ahmad et al. 2026), not monitor evaluation. SAMM (Pinto 2019) uses private data with no shift taxonomy.
- **Searches run:** `Bank Account Fraud dataset BAF concept drift detection monitoring evaluation 2024 2025` (found none); `Feedzai drift detection production fraud models feature monitoring arXiv`; forward citations of Jesus et al. 2022 (screened by title).
- **Closest work:** Rabanser et al. 2019, a broad shift-detection benchmark. It uses population-wide shifts on image data, with no class-located shift and no fraud data.

### G4. Empirical and security: what a stealth-constrained attacker can do against score-based monitors on tabular fraud is unknown
- **What's missing:** the attacker's frontier, meaning the largest recall loss achievable while keeping a given label-free monitor (alert rate, BBSD, FWDT, MD3) below its threshold. It should be measured on realistic tabular feasibility constraints and compared with the labelled monitor's detection delay.
- **Still open per:** this draft (model-aware attacker has no stealth constraint; "open"); Hinder et al. 2024 (window detectors on generic streams, no model-harm objective) [abstract only]; Kaya et al. 2022 (DNN representations, images) [abstract/slides only]; Sethi & Kantardzic 2018 (adversary evades *unsupervised feature* detectors; defence uses labels) [abstract only]; Kireev et al. 2023 (cost-aware tabular attacks on fraud data, but against the classifier, not the monitor) [abstract only]; Apruzzese et al. 2024 call evasion under drift open.
- **Searches run:** `evading concept drift detectors adversarial attack drift detection stealth 2023 2024`; `fraudsters adapt mimic legitimate behaviour adversarial concept drift fraud detection evaluation monitoring 2025` (extended); `"Generating Distributional Adversarial Examples to Evade Statistical Detectors"`; Semantic Scholar `adversarial concept drift` (264 hits, screened by title).
- **Closest work:** Hinder, Vaquet & Hammer 2024 (drift adversarials). It shows that window detectors can be evaded but does not couple evasion to the classifier's loss and does not involve rare classes or tabular feasibility.
- **Strength:** high. This is the gap the self-reported limitations and three independent papers point at, and the π analysis gives it a quantitative backbone: the attacker's "budget" of detectable signal scales with π².

### G5. Deployment: sequential, label-delay-aware monitoring for rare classes has not been analysed
- **What's missing:** expected detection delay as a function of (π, label delay d, attack strength) for label-free sequential monitors (CUSUM on the score statistic, conformal martingales) against delayed-label monitors, so a bank can see when waiting for labels beats watching scores.
- **Still open per:** Podkopaev & Ramdas 2022 (labels assumed); Amoukou 2024 and WATCH 2025 (no rare-class or delay analysis in their abstracts); Feng et al. 2024 (score-based CUSUM, clinical, performativity rather than prevalence) [abstract only].
- **Searches run:** `sequential harmful shift detection without labels NeurIPS 2024`; `Podkopaev Ramdas tracking the risk …`; `Feng monitoring … CUSUM score-based …`; `sequential covariate shift detection classifier two-sample tests …`; forward citations of Podkopaev & Ramdas.
- **Closest work:** Amoukou et al. 2024, label-free, sequential and harm-aware. It is not studied under heavy imbalance, label delay as a variable, or an adaptive adversary.

### Dropped (could not back them up)
- **Cost and fairness of drift-triggered retraining.** There is a large adaptation and fairness literature, and our evidence is single-setting and descriptive. Not a defensible gap.
- **SHAP stability under drift.** There is an existing critique literature, and our result is a stability check, not a finding.
- **"Harmful vs benign shift in fraud"** as a stand-alone gap. It is covered in general form by Podkopaev, Ginsberg, Amoukou and D3M. It survives only inside G3 and G5.

---

## References (opened via landing page, abstract or API record)
- Amoukou S. I. et al. Sequential Harmful Shift Detection Without Labels. NeurIPS 2024. arXiv:2412.12910 [abstract only]
- Aguiar G., Krawczyk B., Cano A. A survey on learning from imbalanced data streams. Machine Learning 113 (2024). DOI 10.1007/s10994-023-06353-6 [abstract/search excerpt]
- Apruzzese G., Fass A., Pierazzi F. When Adversarial Perturbations meet Concept Drift. AISec@CCS 2024. DOI 10.1145/3689932.3694757 [abstract only]
- Bayram F., Ahmed B. S., Kassler A. From concept drift to model degradation. KBS 245 (2022). arXiv:2203.11070 [abstract only]
- Cartella F. et al. Adversarial Attacks for Tabular Data: Application to Fraud Detection and Imbalanced Data. SafeAI 2021. arXiv:2101.08030 [abstract only]
- Conde J. et al. Lightweight Automated Feature Monitoring for Data Streams. 2022. arXiv:2207.08640 [abstract only]
- Dal Pozzolo A. et al. Credit card fraud detection and concept-drift adaptation with delayed supervised information. IJCNN 2015. DOI 10.1109/IJCNN.2015.7280527 [record only]
- du Pisanie J. et al. A critical review of existing and new population stability testing procedures in credit risk scoring. 2023. arXiv:2303.01227 [PSI section + references read]
- Feng J. et al. Monitoring ML-based risk prediction algorithms in the presence of performativity. AISTATS 2024, PMLR 238. arXiv:2211.09781 [abstract only]
- Garg S. et al. Leveraging Unlabeled Data to Predict Out-of-Distribution Performance. ICLR 2022. arXiv:2201.04234 [abstract only]
- Ginsberg T., Liang Z., Krishnan R. G. A Learning Based Hypothesis Test for Harmful Covariate Shift. ICLR 2023. arXiv:2212.02742 [abstract only]
- Hinder F., Vaquet V., Hammer B. One or two things we know about concept drift (Parts A/B). Frontiers in AI 2024. DOI 10.3389/frai.2024.1330257 [abstract only]
- Hinder F., Vaquet V., Hammer B. Adversarial Attacks for Drift Detection. 2024. arXiv:2411.16591 [abstract only]
- Jang S., Park S., Lee I., Bastani O. Sequential Covariate Shift Detection Using Classifier Two-Sample Tests. ICML 2022, PMLR 162 [abstract only]
- Jesus S. et al. Turning the Tables (BAF). NeurIPS D&B 2022. arXiv:2211.13358 [abstract only]
- Kannangara D., Thayasivam U. Class-Wise Streaming for Detecting Minority Class Drift. AAIML 2026. DOI 10.1109/AAIML67890.2026.11498204 [abstract only]
- Kaya Y. et al. Generating Distributional Adversarial Examples to Evade Statistical Detectors. ICML 2022, PMLR 162:10895–10911 [abstract/slides only]
- Kireev K., Kulynych B., Troncoso C. Adversarial Robustness for Tabular Data through Cost and Utility Awareness. NDSS 2023. arXiv:2208.13058 [abstract only]
- Kivimäki J. et al. Confidence-based Estimators for Predictive Performance in Model Monitoring. JAIR 2024. DOI 10.1613/jair.1.16709 [abstract only]
- Korycki Ł., Krawczyk B. Concept Drift Detection from Multi-Class Imbalanced Data Streams. ICDE 2021. arXiv:2104.10228 [abstract only]
- Korycki Ł., Krawczyk B. Adversarial concept drift detection under poisoning attacks. Machine Learning 2023. DOI 10.1007/s10994-022-06177-w [record only]
- Lebichot B. et al. Incremental learning strategies for credit cards fraud detection. IJDSA 12 (2021) [abstract only]
- Lucas Y. et al. Dataset Shift Quantification for Credit Card Fraud Detection. AIKE 2019. arXiv:1906.06977 [abstract only]
- Nguyen V. et al. Reliably Detecting Model Failures in Deployment Without Labels (D3M). NeurIPS 2025. arXiv:2506.05047 [abstract only]
- Pereira R. R. et al. Evaluating Transfer Learning Methods on Real-World Data Streams: Financial Fraud. ECML-PKDD 2025. arXiv:2508.02702 [abstract only]
- Pinto F., Sampaio M., Bizarro P. Automatic Model Monitoring for Data Streams (SAMM). 2019. arXiv:1908.04240 [abstract only]
- Podkopaev A., Ramdas A. Tracking the risk of a deployed model and detecting harmful distribution shifts. ICLR 2022. arXiv:2110.06177 [abstract only]
- Potgieter N. et al. The Population Resemblance Statistic. 2023. arXiv:2307.11878 [abstract only]
- Prinster D. et al. WATCH: Weighted-Conformal Martingales. ICML 2025. arXiv:2505.04608 [abstract only]
- Rabanser S., Günnemann S., Lipton Z. Failing Loudly. NeurIPS 2019. arXiv:1810.11953 [abstract only]
- Sethi T. S., Kantardzic M. On the reliable detection of concept drift from streaming unlabeled data. ESWA 2017. DOI 10.1016/j.eswa.2017.04.008 [abstract only]
- Sethi T. S., Kantardzic M. Handling adversarial concept drift in streaming data. ESWA 2018. DOI 10.1016/j.eswa.2017.12.022 [abstract only]
- Stucchi D., Frittoli L., Boracchi G. Class Distribution Monitoring for Concept Drift Detection. IJCNN 2022. arXiv:2210.08470 [abstract only]
- Taplin R., Hunt C. The Population Accuracy Index. Risks 7(2) 2019. RePEc gam:jrisks:v:7:y:2019:i:2:p:53 [abstract only]
- Timans A. et al. On Continuous Monitoring of Risk Violations under Unknown Shift. UAI 2025. arXiv:2506.16416 [abstract only]
- Yurdakul B., Naranjo J. Statistical properties of the population stability index. J. Risk Model Validation 14(4) 2020. **Not opened; content known only via du Pisanie 2023.**
- Zhang H. et al. "Why did the Model Fail?" Attributing Model Performance Changes to Distribution Shifts. ICML 2023. arXiv:2210.10769 [abstract only]

## Not verified
- Yurdakul & Naranjo 2020 itself (seen only through du Pisanie's summary).
- Kaya et al.'s ">1000 vs <50 samples" (search excerpt of slides).
- Aguiar et al.'s "515 streams, 24 algorithms" and Bayram et al.'s "66 methods" (search excerpts or a third-party summary).
- Ginsberg et al.'s "about ten test examples" (search excerpt).
- The venue of Hinder et al. 2024 (Semantic Scholar says ESANN; not confirmed).
- My claim that the π⁻² lower bound holds for all label-free tests is my own derivation, not a cited result.
- No full-text reads beyond du Pisanie 2023. The ★ rows need a full-text pass before any claim goes into the paper.
