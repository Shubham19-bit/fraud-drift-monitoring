# Theory: why input-drift monitors go blind to fraud-only shift

Notation. `π` is fraud prevalence, `f₀`, `f₁` the legitimate and fraud densities, `p = (1−π) f₀ + π f₁`
the reference mixture. `B` is the number of bins (deciles, `B = 10`), `p_b` the bin probabilities of
the reference, `n` the window size, `N` the reference size. Where this document quotes a number, it
is a mathematical constant computed by `fraudmon.scaling` (provenance noted); experimental numbers
are only in `results/` (see `TODO(result)` markers).

## 1. Fraud-only shift

A fraud-only shift replaces `f₁` by `f₁′` and leaves `f₀` and `π` unchanged. The window density is
`p′ = (1−π) f₀ + π f₁′`, so

    Δp = p′ − p = π (f₁′ − f₁),        Δ_b = π (f₁′_b − f₁_b) in bin b.

The shift in every bin is proportional to `π`. This is the origin of the scaling law.

## 2. Second-order expansion of PSI

For bin proportions `p` (reference) and `q` (window),

    PSI(p, q) = Σ_b (q_b − p_b) ln(q_b / p_b).

Put `q_b = p_b + δ_b` and expand `ln(1 + x) = x − x²/2 + O(x³)` with `x = δ_b / p_b`:

    (q_b − p_b) ln(q_b/p_b) = δ_b² / p_b − δ_b³ / (2 p_b²) + O(δ⁴),

hence

    PSI ≈ Σ_b δ_b² / p_b            (error O(Σ |δ_b|³ / p_b²)).

**Condition:** `|δ_b| ≪ p_b` in every bin. For the signal term `δ_b = π (f₁′_b − f₁_b)` and
`|f₁′_b − f₁_b| ≤ 1`, so the condition holds for small `π` whenever `p_b` is not tiny (deciles give
`p_b ≈ 0.1`). Empty or tiny reference bins violate it; the pseudocount (0.5) only guards `ln 0`.
The expansion also needs the sampling noise `√(p_b/n)` to be small relative to `p_b`, i.e. `n p_b ≫ 1`.

## 3. Signal term

With `δ = Δ` from §1,

    PSI_signal ≈ Σ_b Δ_b² / p_b = π² Σ_b (f₁′_b − f₁_b)² / p_b =: π² D.

`D` is a χ²-type divergence between the old and new fraud distributions on the bin grid, weighted
by `1/p_b`. It depends on the *size of the fraud shift*, not on `π` (to first order: `p_b` itself
depends on `π` weakly; for the Gaussian generator `D` for X1 under mimicry changes by under ~10%
between `π = 0.01` and `π = 0.1`, checked in `tests/test_scaling.py`).

## 4. Null behaviour and the finite-reference correction

Under no drift, window counts satisfy `n q ~ Multinomial(n, p)`, so `n Σ (q_b − p_b)²/p_b → χ²_{B−1}`
and for a known reference

    E[PSI | no drift] ≈ (B − 1) / n.

If the reference is itself a sample of size `N`, the difference `q − p̂` has covariance
`(1/n + 1/N)(diag(p) − p pᵀ)`, giving

    E[PSI | no drift] ≈ (B − 1)(1/n + 1/N).

`tests/test_detectors_basic.py::test_psi_null_mean_matches_chi_square_theory` checks this formula by
simulation (relative tolerance 6%) with the reference resampled in each replicate.
**TODO(verify):** compare against Yurdakul & Naranjo (2020), *Statistical properties of the
population stability index* — I recalled their result as a scaled χ² law of the same form but have
not re-read the paper; Phase 1 must confirm the constants before this is cited.

In the experiments the reference is *fixed* within a seed and the threshold is the 95th percentile
of null windows computed against that same reference. The reference error `ε` then shifts both null
and shifted windows (`q − p̂ = Δ + η − ε`), which is absorbed by the empirical threshold to first
order; a seed-specific cross-term `2 Δ·ε / p` remains and makes `n*` vary across seeds when `n`
approaches `N`. The theory line below uses the known-reference formula; seed-to-seed spread of
`n*` is reported rather than corrected.

## 5. Detectability and the π⁻² law

With a known reference, `n · PSI` for a shifted window is approximately non-central
`χ²_{B−1}(λ)` with `λ = n π² D`. A level-α test rejects when `n · PSI` exceeds the central
`χ²_{B−1}` quantile; power `1 − β` needs `λ ≥ λ*(B−1, α, β)`, the non-centrality at which that
quantile is exceeded with probability `1 − β`. Therefore

    n* ≈ λ* / (π² D)  =  c (B − 1) / (π² D),        c = λ* / (B − 1).

Constants (computed with `fraudmon.scaling.lambda_star`, α = 0.05, power = 0.8):

| test | df | λ* | c = λ*/df |
|---|---|---|---|
| PSI, 10 bins | 9 | 15.65 | 1.739 |
| one-degree-of-freedom test | 1 | 7.85 | 7.85 |

(The 1-df value equals `(z₀.₉₇₅ + z₀.₈)²`, a check run in `tests/test_scaling.py`.)

**Consequence (C1).** `log n*` is linear in `log π` with slope **−2**. For the Gaussian generator
under mimicry (m = 0.35) the exact `D` for X1 is ≈ 0.19 (`fraudmon.scaling.gaussian_psi_D`), so the
theory line is `n* ≈ 15.65 / (0.19 π²)`. That predicts `n*` of order 10⁴ at `π = 0.1`, 10⁵ at
`π = 0.02` and 10⁶ at `π = 0.01`: **at the plan's grid maximum (n = 500k) PSI on X1 is expected to be
right-censored for `π ≤ 0.01`.** Censored points are shown as hollow triangles, not fitted.
The exact theory values per `π` are written to `results/gaussian_scaling_theory.csv` by the run.

## 6. Alert-rate test and the universality of π⁻²

An alert-rate monitor counts scores above a threshold `τ` (false-positive rate `φ` on legitimate
traffic). The window alert rate is `a = (1 − π) φ + π r`, with `r` the fraud recall at `τ`.
Mimicry changes recall by `Δr`, so the signal in the alert rate is `π Δr`, and the binomial null
variance is `a(1 − a)/n`. A two-sided z-test reaches power `1 − β` at level α when

    n* ≈ (z_{1−α/2} + z_{1−β})² · a(1 − a) / (π Δr)².

Both monitors need `n* ∝ π⁻²`. The ratio does not depend on `π`:

    n*_alert / n*_PSI = (z_{1−α/2} + z_{1−β})² · a(1 − a) · D / (λ* Δr²).

So **the π⁻² slope is shared by every label-free monitor of a fraud-only shift; detectors differ
only in the constant.** The alert-rate test beats PSI when `7.85 · a(1−a) · D < 15.65 · Δr²`
(α = 0.05, power 0.8, 10 bins). The scaling law therefore explains *why small-fraud shift is hard
for monitors on the inputs and outputs of the model*, while detector choice moves the curve up or
down. The Gaussian experiment should show parallel lines of slope ≈ −2 for PSI, KS and alert-rate
(`TODO(result)` until run).

Contrast, a labelled monitor (delayed labels): among `nπ` observed frauds the recall estimate has
variance `r(1 − r)/(nπ)`, so detecting `Δr` needs `n* ≈ (z_{1−α/2} + z_{1−β})² r(1 − r) / (π Δr²)`,
slope **−1**. Labels buy one power of `π` at the price of the label delay.

## 7. FWDT: optimal linear weights

Consider statistics of the form `T = Σ_b w_b (q_b − p_b)`.

* Under no drift `E[T] = 0` and `Var(T) = (1/n) [Σ w_b² p_b − (Σ w_b p_b)²] =: σ_w² / n`
  (multinomial covariance).
* Under the fraud-only shift `E[T] = Σ w_b Δ_b`.

The signal-to-noise ratio is `SNR(w) = (Σ w_b Δ_b)² / σ_w²`. Define the `p`-covariance inner product
`⟨u, v⟩ = Σ u_b v_b p_b − (Σ u_b p_b)(Σ v_b p_b)`. Because `Σ Δ_b = 0`, `Σ w_b Δ_b = ⟨w, Δ/p⟩`, and
Cauchy–Schwarz gives the maximum at

    w*_b ∝ Δ_b / p_b ∝ (f₁′_b − f₁_b) / p_b,        SNR(w*) = Σ Δ_b² / p_b = π² D.

Adding a constant to `w` changes nothing (covariance form), so only the direction matters.
`n · SNR(w*)` is the non-centrality of a one-degree-of-freedom test, so the oracle needs
`n* = 7.85 / (π² D)` against PSI's `15.65 / (π² D)`: **about a factor 2 fewer samples**, purely from
spending one degree of freedom instead of `B − 1` on a known direction.

`f₁′` is unknown, so the weights must be a guess of the shift direction. If mimicry moves fraud toward legitimate behaviour as the interpolation
`f₁′ = (1 − t) f₁ + t f₀`, then `Δ_b = π t (f₀_b − f₁_b)` exactly and the optimal direction is
`w_b ∝ (f₁_b − f₀_b) / p_b` (sign aside), which is computable from the labelled reference. This is the
FWDT-static weight. For a weight vector at angle `θ` (in the `p`-covariance inner product) from the true
direction, the efficiency is `cos² θ`, so a misspecified direction needs `1/cos² θ` times as many
samples as the oracle. FWDT-static beats the alert-rate indicator exactly when its weights have the
smaller angle to the true shift direction.

The alert-rate test is the same construction with `w_b = 1[bin b above τ]`: FWDT generalises it by
weighting every score bin instead of one cut.

### 7b. FWDT-delayed: variance with estimated legitimate reference

Labels for traffic of an earlier window arrive after the delay. From it we estimate the legitimate
score-bin distribution `f̂₀` (from its `m₀` legitimate rows) and the prevalence `π̂` (from its `m`
rows). The expected window bins under "fraud unchanged" are `p̃ = (1 − π̂) f̂₀ + π̂ f₁`, with `f₁` from
the labelled reference (`n₁` frauds). Weights `w ∝ (f₁ − f̂₀)/p̃` (normalised so `Σ w² p̃ = 1`) and

    T = Σ_b w_b (q_b − p̃_b).

Treat `w` as fixed (its sampling error is second order for the test of a linear statistic). The three
independent sources of randomness are the window `q`, the labelled window (`f̂₀`, `π̂`) and the
reference `f₁`:

    Var(T) ≈ (1/n) [Σ w² p̃ − (Σ w p̃)²]                        (window multinomial)
           + (1 − π̂)² [Σ w² f₀ − (Σ w f₀)²] / m₀               (estimating f₀ from m₀ legit rows)
           + π̂²      [Σ w² f₁ − (Σ w f₁)²] / n₁                (f₁ from n₁ reference frauds)
           + [Σ w (f₁ − f₀)]² π̂(1 − π̂) / m.                    (prevalence from m rows)

`z = T / √Var(T)`; the code (`FWDTDelayed.z`) uses exactly these terms. The cross-covariance of
`π̂` and `f̂₀` is zero because `f̂₀` is computed conditional on the legitimate rows. Under benign
shift of the legitimate customers, if the labelled window shares that shift then `f̂₀` moves with
the window and `E[T] = 0`; a fraud-only shift leaves `f̂₀` unchanged and `E[T] = Σ w Δ ≠ 0`.
`tests/test_fwdt.py` checks `z ~ N(0, 1)` for this formula by simulation (mean and SD) and a
false-alarm rate ≤ 7% at a nominal 5% under legitimate-only shift on the Gaussian generator.

**Limitation to carry into the paper:** if the labelled window predates the window under test by a
period over which the legitimate customers drift further, `f̂₀` is stale and FWDT-delayed alarms
on that drift as well. The label delay `d` therefore trades power against false alarms; the
monitoring experiment sweeps it.

**Not yet derived:** the null variance of FWDT-static when `f₀`, `f₁` are estimated from a finite
labelled reference. The static `z` assumes a known reference; the reference-size effect is the
`(1/n + 1/N)` correction of §4 and is reported, not corrected.
