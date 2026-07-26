# Auditing Mamo gold labels on the second-order ODE split

During cross-model failure analysis on the 110-problem `second_order_equation` split, we found 40 problems that no model in our 8-model suite gets right. Of those 40 universal failures, 23 exhibited a structure suggesting the issue is with the gold label rather than the models:

- **3 pure sign-flips** — every strong model produces exactly `−gold`
- **20 cross-model consensus mismatches** — all four strong models converge within 5% of each other on a value that disagrees with gold

This document records the manual audits performed with Claude Opus 4.6. Confirmed corrections live in [`mamo_label_corrections.json`](mamo_label_corrections.json) and have been applied to a patched copy of the dataset; the original is preserved as `Mamo/data/ode/mamo_ode_original.jsonl`.

## Summary of confirmed corrections (17 of 23)

| qid | Mamo gold | Corrected | Category | Confidence |
|---|---|---|---|---|
| 166 | −1.332 | +1.332 | sign convention contradiction | high |
| 175 | −0.0636 | +0.0715 | sign convention contradiction | medium-high |
| 184 | −0.013 | −0.314 | unreproducible gold (wrong t) | high |
| 185 | −1.966 | −4.315 | unreproducible gold | high |
| 186 | −0.155 | −0.000200 | unreproducible gold (wrong t) | high |
| 191 | −1.906 | −0.03951 | unreproducible gold | high |
| 192 | +0.592 | −0.122 | W-as-mass convention difference | medium |
| 193 | −0.447 | +1.66 | W-as-mass convention difference | medium |
| 194 | −3.139 | +0.2051 | unreproducible gold | high |
| 196 | −0.9783 | +0.9783 | physically impossible gold | high |
| 201 | −1.966 | −0.6872 | unreproducible gold (unit-translation artifact) | high |
| 205 | −1.906 | −1.571 | unreproducible gold | high |
| 207 | −0.447 | +1.66 | W-as-mass convention difference | medium |
| 280 | −2.8 | +2.1 | unreproducible gold | high |
| 288 | +0.161 | +0.407 | unreproducible gold (wrong t — 0.1s vs 0.16s) | high |
| 295 | −0.90 | +0.35 | physically impossible gold | high |
| 299 | +0.597 | −0.597 | ambiguous sign convention | medium-high |

The 6 remaining failures are all borderline (≤25% gap from gold) and were audited in round 2; none required correction (see "Round-2 borderline audit" section below).

## Audit methodology

For each candidate problem, we manually re-derive the second-order ODE solution with Claude Opus 4.6 acting as the solver, supplying the full problem text. Where Opus's first-pass answer matches the model consensus, we then ask Opus to reproduce Mamo's gold. We accept a correction when:

1. The problem statement and physics admit a unique answer under standard conventions
2. Mamo's gold contradicts that answer (sign, magnitude, or physical possibility)
3. Opus either cannot reproduce the gold under any reasonable interpretation, or reproduces it only under a non-standard textbook convention (e.g., treating weight in lb directly as the mass coefficient)

Confidence levels:

- **high** — Mamo gold is physically impossible (exceeds system amplitude, violates monotonicity in overdamped systems) or unreproducible under any standard interpretation
- **medium-high** — Mamo gold contradicts a sign convention explicitly stated in the problem text
- **medium** — Mamo gold reproducible only under a non-standard textbook convention (e.g., W-as-mass instead of m = W/g); standard physics yields the model consensus

## Audited problems — pure sign-flips

### qid 166 — gold contradicts the problem's stated sign convention

> "A spring system is designed with an 8-lb weight that naturally stretches the spring 4 ft. The system encounters resistance in a medium that is 1.5 times the velocity of the weight. Starting from a point 2 ft above the spring's equilibrium position and moving downward at a speed of 3 ft/sec. **Assuming upward from the equilibrium position as the positive direction**, calculate the displacement of the weight from its equilibrium position at t=0.25 seconds."
>
> Mamo gold: `-1.332`. Models: `+1.332`. **Correction: -1.332 → +1.332.**

Under stated upward-positive convention: x(0) = +2, x'(0) = -3. Overdamped (r=-2,-4). x(0.25) = -0.5·e^{-1} + 2.5·e^{-0.5} ≈ +1.332.

### qid 196 — gold is physically impossible under stated initial conditions

> "A spring-mass system consists of a spring stretched 4 ft by a 16-lb weight, immersed in a medium with a damping constant of 7.279 lb-sec/ft. The mass is released from 2.467 ft below the equilibrium position with an initial downward velocity of 6.692 ft/sec. **Considering downward from the equilibrium position as positive**, calculate the mass's position at t = 2 seconds."
>
> Mamo gold: `-0.9783`. Models: `+0.9783`. **Correction: -0.9783 → +0.9783.**

Overdamped (r ≈ -0.572, -13.986). Both x(0) = +2.467 and x'(0) = +6.692 are positive under the stated convention. Overdamped systems decay monotonically toward equilibrium from the same side, so the mass cannot cross zero. Mamo's negative answer is physically impossible.

### qid 299 — problem omits sign convention; gold uses an unstated one

> "A mass weighing 64 pounds stretches a spring 0.32 foot. The mass is initially released from a point 8 inches above the equilibrium position with a downward velocity of 5 ft/s. What is the position of the mass at t = 3 s in ft? Keep three significant digit number in answer."
>
> Mamo gold: `+0.597`. Models: `-0.597`. **Correction: +0.597 → -0.597.**

Problem doesn't specify sign convention. Under standard physics (upward positive): x(0) = +2/3, x'(0) = -5. Undamped (ω = 10). x(3) = (2/3)cos(30) - 0.5 sin(30) ≈ -0.597.

## Audited problems — cross-model consensus mismatches (6 of 20)

### qid 175 — sign convention violation with magnitude inconsistency

> "A spring system, featuring a 10-kg mass connected to a spring with a spring constant of 140 N/m, is set into motion from its equilibrium position with an initial upward velocity of 1 m/sec. The system, placed in a viscous medium offering resistance of 90 N-sec/m, is subjected to an external force f(t)=5 sin t (in Newtons). **assuming upward as the positive direction**. Provide your answer in meters, rounded to four significant figures."
>
> Mamo gold: `-0.0636`. Models: `+0.0715`. **Correction: -0.0636 → +0.0715.**

Forced damped oscillator. Under stated upward-positive convention with x(0)=0, x'(0)=+1: x(t) = 0.22·e^{-2t} - 0.202·e^{-7t} + 0.026 sin t - 0.018 cos t; x(0.5) = +0.0715. Opus reverse-engineered Mamo's -0.0636 by flipping IC sign (v(0)=-1, downward-positive interpretation) but keeping forcing as +5 sin t — internally inconsistent with a coherent convention flip. A clean convention flip would give -0.0715, not -0.0636. Mamo's gold has both a sign error AND a magnitude error.

### qid 192 — W-as-mass convention difference

> "A 9.673 lb weight attached to a spring is initially displaced by -3.98 ft from its equilibrium position and released with an initial velocity of 4.546 ft/s. The system has a damping constant of 9.494 lb-sec/ft and the spring constant is 8.025 lb/ft. **Assuming upward from the equilibrium position as the positive direction**, determine the displacement of the weight from its equilibrium position at t=4 seconds, rounded to three significant figures."
>
> Mamo gold: `+0.592`. Models: `-0.122`. **Correction: +0.592 → -0.122.**

Standard physics (m = W/g = 0.301 slug): underdamped, x(4) = -0.122. Mamo's +0.592 reproducible only by setting m = W = 9.673 directly (no slug conversion). This is a known shortcut in some intro ODE textbooks but inconsistent with imperial unit physics (lb is force, slug is mass). Correcting to physically standard value.

### qid 194 — gold unreproducible after exhaustive search

> "A spring system is designed with a 16.252-lb weight that naturally stretches the spring 6 inches. The system encounters resistance in a medium that is approximately 1.414 times the velocity of the weight. Starting from a point 3.387 ft below the spring's equilibrium position and moving upward at a speed of 5.047 ft/sec. **Assuming upward from the equilibrium position as the positive direction**, calculate the displacement of the weight from its equilibrium position at t=2 seconds. Provide the displacement in feet, rounded to four significant figures."
>
> Mamo gold: `-3.139`. Models: `+0.205`. **Correction: -3.139 → +0.2051.**

Standard physics (m = 0.5051 slug): underdamped (λ=1.4, ω_d=7.9 rad/s), heavy decay. By t=2 s the amplitude has decayed to ~6% of the initial; x(2) ≈ +0.2089. Opus performed exhaustive search over alternative interpretations (different g values, sign conventions, unit systems, W-as-mass, damping forms) and could not produce -3.139 under any. Reported: "the standard physics consistently yields x(2) ≈ 0.2089 ft, not −3.139 ft. ... The expected answer of −3.139 might be from a different version of the problem ... or there may be an error in the answer key." Mamo gold is unreproducible.

### qid 207 — W-as-mass convention difference

> "A spring-mass-damper system is set up with a weight of 4.451 lb, a damping constant of 7.136 lb-s/ft and a spring constant of 2.064 lb/ft. The weight is initially pulled up by 6.95 ft above its equilibrium position and then released with an initial downward velocity of 6.048 ft/s. **Assuming upward as positive direction**, calculate the displacement from its equilibrium position at t=5 seconds. Provide your answer in feet, rounded to three significant figures."
>
> Mamo gold: `-0.447`. Models: `+1.66`. **Correction: -0.447 → +1.66.**

Standard physics (m = W/g = 0.139 slug): heavily overdamped (r1=-0.288, r2=-51.05). x(5) = 6.87·e^{-1.44} + 0.08·e^{-255} ≈ +1.63 ft (≈+1.66 with g=32.174 vs g=32). Opus's reverse-engineering using m = W = 4.451 directly gives a magnitude of ~0.447 (matching Mamo's gold magnitude), confirming the W-as-mass textbook quirk also applies here. Correcting to standard physics value.

### qid 280 — gold unreproducible; magnitude exceeds physical limit

> "A mass weighing 2 lb stretches a spring 6 in. If the mass is pulled down an additional 3 in and then released, and if there is no damping. Determine the distance between its position after 0.1s and equilibrium position in inch. **The positive direction is defined as the direction downward**. Keep two significant digit number in answer."
>
> Mamo gold: `-2.8`. Models: `+2.1`. **Correction: -2.8 → +2.1.**

Standard physics: m = 2/32 = 1/16 slug, k = 2/0.5 = 4 lb/ft, ω = 8 rad/s, undamped, amplitude = 0.25 ft = 3 in. x(t) = 0.25 cos(8t) ft; x(0.1) = 0.25·cos(0.8) ≈ 0.174 ft = 2.09 in. Opus's exhaustive search reported: "The only way to get −2.8 would require ω ≈ 27.7 rad/s, which is inconsistent with the given spring parameters." Mamo's gold is unreproducible under any reasonable interpretation of the parameters.

### qid 295 — gold magnitude exceeds system amplitude

> "A mass weighing 20 pounds stretches a spring 6 inches. The mass is initially released from rest from a point 6 inches below the equilibrium position, **regard the downward as the positive direction**. Find the position of the mass at the times t = 9pi/32 s in ft. Keep two significant digit number in answer."
>
> Mamo gold: `-0.90`. Models: `+0.35`. **Correction: -0.90 → +0.35.**

Standard physics: m = 20/32 = 0.625 slug, k = 40 lb/ft, ω = 8 rad/s, undamped, released from rest at x(0) = +0.5 ft. Amplitude is fixed at 0.5 ft. x(t) = 0.5 cos(8t); x(9π/32) = 0.5 cos(9π/4) = 0.5·√2/2 ≈ +0.354 ft (rounds to +0.35). Opus directly noted: "with the parameters you stated, the amplitude of oscillation is only 0.5 ft, so the position can never reach −0.90 ft." Mamo's gold is physically impossible — magnitude (0.90) exceeds the system's bounded amplitude (0.50).

## Audited problems — large-gap cross-model-consensus failures (7 added 2026-05-01)

These were the 7 large-gap entries from the original pending table. All 7 audited with Claude Opus 4.6; all 7 confirmed as gold errors. Reasoning summarized below; full reasoning lives in `mamo_label_corrections.json`.

### qid 184 — gold corresponds to wrong t

> 31.51-lb weight, 1.784 ft stretch, c=2.262, x(0)=+1.706, v(0)=-2.083, t=1, upward positive.
>
> Mamo gold: `-0.013`. Standard physics: `-0.314` ft. **Correction: -0.013 → -0.314.**

Underdamped (alpha=-1.149, beta=4.077). Closed-form, scipy.odeint, and mpmath 30-digit all agree on -0.314. Mamo's -0.013 sits on this trajectory at t≈2.65 s — almost certainly a wrong-time gold rather than wrong-parameter gold.

### qid 185 — gold unreproducible; slow root mathematically pinned

> 0.134 kg, c=7.968, k=1.182 N/m, x(0)=-6.792, v(0)=+3.997, t=3, upward positive (SI).
>
> Mamo gold: `-1.966`. Standard physics: `-4.315` m. **Correction: -1.966 → -4.315.**

Heavily overdamped (zeta ~10), roots r1=-0.149, r2=-59.31. The slow-decay root is pinned at -0.149 by the parameters, so x(3) = -6.74·e^{-0.446} = -4.315 m. No sign-flip, parameter-swap, or unit-reinterpretation produces -1.966.

### qid 186 — gold corresponds to wrong t (factor of ~775×)

> 64.25 lb, k=8.494 lb/ft, c=5.105 lb·s/ft, x(0)=-3.711 ft, v(0)=-3.161 ft/s (upward = negative convention), t=8 s.
>
> Mamo gold: `-0.155`. Standard physics: `-2.00e-4` ft. **Correction: -0.155 → -0.000200.**

Underdamped, lambda=1.2713. Decay envelope at t=8 is e^{-10.17} ≈ 3.83e-5, forcing |x(8)| < 1e-3. Mamo's -0.155 occurs at t ≈ 1.44 s on the same trajectory — wrong-time gold.

### qid 191 — gold unreproducible

> 20-lb weight, 4 ft stretch (k=5), c=1.5, x(0)=-5, v(0)=+4.443, t=3, upward positive.
>
> Mamo gold: `-1.906`. Standard physics: `-0.03951` ft. **Correction: -1.906 → -0.03951.**

Underdamped (alpha=-1.2, beta=2.5612). To reach -1.906 the ODE would need omega_n^2 ≈ 19.74 with normalized damping coefficient ≈ 0.3 — neither follows from the stated weight/stretch under standard imperial-unit physics. Brute-force parameter search could not reproduce the gold.

### qid 193 — W-as-mass convention difference (matches qid 207)

> 4.451 lb, k=2.064 lb/ft, c=7.136 lb·s/ft, x(0)=+6.95 ft, v(0)=+6.048 ft/s (both upward), t=5 s, upward positive.
>
> Mamo gold: `-0.447`. Standard physics: `+1.66` ft. **Correction: -0.447 → +1.66.**

Heavily overdamped (zeta ≈ 6.68). With both x(0)>0 and v(0)>0 in an overdamped system, the mass cannot cross zero — a negative answer is **physically impossible**. Mamo's gold reproducible only under W-as-mass textbook quirk (m=4.451 directly, no slug conversion), the same simplification as qid 207 / qid 192.

### qid 201 — unit-translation artifact

> 7.437 kg, 6.792 m stretch, c=7.968 N·s/m, x(0)=+3, v(0)=+3.997 m/s (upward), t=3 s (SI).
>
> Mamo gold: `-1.966`. Standard physics: `-0.6872` m. **Correction: -1.966 → -0.6872.**

Underdamped SI (alpha=-0.5357, beta=1.0751), x(3) = -0.6872 m. The value -1.966 only emerges if the problem is reinterpreted in English units (W=7.437 lb, stretch=6.792 ft) **and** the IC sign is flipped to -3 ft **and** t shifted to ~2.8 s — three independent corrections. Almost certainly a translated textbook problem (likely Zill) where the SI relabel kept the original numbers but discarded the original ICs. Same Mamo gold "-1.966" appears for qid 185, suggesting templatized answer-key bug.

### qid 288 — gold corresponds to wrong t (0.1s vs 0.16s)

> 20 g, 5 cm stretch (CGS), gamma=400 dyn·s/cm, u(0)=2 cm, released from rest, t=0.1 s. Output in inches.
>
> Mamo gold: `+0.161`. Standard physics: `+0.407` in. **Correction: +0.161 → +0.407.**

Underdamped CGS, roots r = -10 ± 4√6 i. u(0.1) = 1.0335 cm = 0.407 in. Mamo's 0.161 in matches u(0.16) = 0.4134 cm = 0.161 in exactly — wrong-time gold (0.1 s should be 0.16 s).

## Round-2 borderline audit (2026-05-01)

The 7 borderline cases were re-audited with Claude Opus 4.6. Verdicts: 1 confirmed gold error (qid 205, added to corrections above), 4 confirmed-correct golds where model deviation was rounding/g-convention noise, 2 convention-dependent borderlines where the gold is reproducible only under non-standard interpretations.

| qid | Mamo gold | Standard physics | Verdict | Action |
|---|---|---|---|---|
| 204 | −0.208 | −0.201 (g=9.81 + IC sign-parse) / +0.113 (g=32, literal IC) | gold reproducible only with **g=9.81 plus literal "−0.614 ft below" parsed as below** — non-standard but not strictly wrong | not corrected |
| 205 | −1.906 | −1.571 | gold **unreproducible** across 15 parameter perturbations | **corrected → −1.571** |
| 219 | −0.073 | −0.0759 (full precision) / −0.0744 (rounded α=0.197, ω_d=0.449) | gold reproducible by rounding intermediate values, common textbook practice | not corrected |
| 225 | +0.096 | +0.0995 (i₀=−4.854) / +0.0960 (i₀=+4.854, sign flipped) | gold reproducible only with alternate current-sign convention; problem text supports either reading | not corrected |
| 228 | −0.018 | −0.0182 | rounds to −0.018 at 3 sig figs — **gold correct** | not corrected |
| 296 | −4.19 | −4.24 (g=32) / −4.19 (g=32.2) | gold uses g=32.2 ft/s² (more precise) — **gold correct** | not corrected |
| 305 | −0.07 | −0.066 (2 sig figs) / −0.07 (2 decimal places) | gold rounded to 2 decimal places (problem says "2 sig figs" — convention slip) — **gold defensible** | not corrected |

Of the 6 borderlines left uncorrected, none would benefit from a correction: 3 are mathematically defensible (228, 296, 305), 1 is a textbook-rounding artifact (219), and 2 (204, 225) are convention-dependent where the gold is reproducible under documented alternative interpretations.

## Implications

1. **Mamo's published numbers conflate model error with gold-label error.** With 17 confirmed corrections out of 110 second-order problems, ~15% of the split has unreliable gold. Models are penalized for producing physically correct answers that disagree with mislabeled gold.

2. **Four distinct categories of error:**
    - **Sign convention contradictions** (166, 175, 196, 299) — gold uses opposite sign from problem statement, or omits the convention entirely.
    - **Physically impossible / unreproducible gold** (185, 191, 194, 205, 280, 295) — gold cannot be derived under any standard interpretation.
    - **Wrong-t gold** (184, 186, 288) — gold value sits on the correct trajectory but at a different time than the problem states; suggests answer-key generation script with a t-mismatch.
    - **Unit-translation artifact** (201) — SI/imperial relabel that kept the original numerical answer; same gold value (-1.966) appears for qid 185, hinting at templatized errors.
    - **W-as-mass convention** (192, 193, 207) — gold reproducible only via the textbook simplification of treating weight (in lb) directly as the mass coefficient, which conflicts with standard imperial-unit physics.

3. **This finding directly motivates building a custom evaluation benchmark.** A benchmark whose gold labels conflict with physics-correct solver output cannot reliably distinguish model improvements from gold-noise in our fine-tuning experiments.

## Reproducibility

- Original dataset: `Mamo/data/ode/mamo_ode_original.jsonl` (preserved untouched)
- Patched dataset: `Mamo/data/ode/mamo_ode.jsonl` (corrections from this audit applied)
- Corrections record (machine-readable, append-only): `analysis/mamo_label_corrections.json`
- Apply corrections from scratch: `python analysis/apply_mamo_corrections.py`
- Dry-run preview: `python analysis/apply_mamo_corrections.py --dry-run`
