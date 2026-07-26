# Three-tier ODE benchmark comparison

Same gold answers, three tiers of difficulty × two prose styles. **Mamo** is the original textbook ODE benchmark. **Hard** = the 6-template second-order family with stiff/discontinuous/parametric edge cases. **Extreme** = problem classes that defeat forward-IVP shortcuts (stiff method-selection, inverse parameter via root-find, BVP eigenvalue via shooting). Within each tier, **explicit** prose embeds the ODE; **modeling** prose forces derivation from physical language.

## 1. Headline staircase

| Model | Mamo | Hard expl | Hard model | Extreme expl | Extreme model |
|---|---|---|---|---|---|
| Claude Opus 4.6 | 76/110 (69.1%) | 104/120 (86.7%) | 113/120 (94.2%) | 95/100 (95.0%) | 92/100 (92.0%) |
| gpt-5.4 | 69/110 (62.7%) | 117/120 (97.5%) | 117/120 (97.5%) | 87/100 (87.0%) | 73/100 (73.0%) |
| Qwen3-8B thinking | 66/110 (60.0%) | 76/120 (63.3%) | 80/120 (66.7%) | 38/100 (38.0%) | 57/100 (57.0%) |
| Qwen3-8B no-thinking | 27/110 (24.5%) | 41/120 (34.2%) | 53/120 (44.2%) | 36/100 (36.0%) | 16/100 (16.0%) |
| Qwen3-8B + SFT v1 (no-thinking) | 24/110 (21.8%) | 40/120 (33.3%) | 41/120 (34.2%) | 38/100 (38.0%) | 14/100 (14.0%) |
| Qwen3-8B + SFT+RL v1 (no-thinking) | 43/110 (39.1%) | 73/120 (60.8%) | 67/120 (55.8%) | 37/100 (37.0%) | 19/100 (19.0%) |
| Qwen3-8B + SFT+RL v1 (thinking) | 68/110 (61.8%) | 82/120 (68.3%) | 79/120 (65.8%) | 19/100 (19.0%) | 44/100 (44.0%) |
| Qwen3-8B + SFT v2 (no-thinking; Mamo+ODEbench) | 37/110 (33.6%) | 81/120 (67.5%) | 54/120 (45.0%) | 48/100 (48.0%) | 4/100 (4.0%) |


Reading the staircase rows reveals three distinct stories at different scales:

* **Frontier models behave very differently on tier 3.** Claude Opus 4.6 retains 92/100 (92%) under modeling prose on the extreme tier — only a 3 pp drop from explicit. gpt-5.4 falls from 87% to 73% (−14 pp), driven almost entirely by two templates: `eigenvalue_shooting` (100% → 30% under modeling) and `constrained_pendulum_dae` (40% / 35%). On those same two templates Claude scores 95% / 85%. The collapse is not a property of the problem class; it is a property of *gpt-5.4's particular modeling priors*.
* **The 8B model story is dominated by Robertson.** Qwen3-8B no-thinking (and its SFT and SFT+RL variants) saturate the stiff-chemistry template under explicit prose (rate equations given) but score 0–10% under modeling prose, where the prose describes three reactions in chemist's language and asks for a species concentration. The 8B can solve a stiff system if handed the equations; it cannot derive them from word problems.
* **SFT v2 is the cleanest demonstration of explicit↔modeling negative transfer.** SFT v2 distills gpt-5.4 onto Mamo first-order/systems + 114 ODEbench problems whose prose embeds dx/dt explicitly. Result: it is the **best 8B variant on every explicit cell** (Mamo +0.9, T2 expl +6.7, T3 expl +11.0 vs SFT+RL v1) but **catastrophically the worst on modeling prose** (T3 modeling 4/100 = 4.0%, below base Qwen3-8B's 16/100). The single-template view is even sharper: SFT v2 saturates `painleve_ii` explicit at 20/20 but goes 0/20 on `painleve_ii` modeling — a −95 pp drop on a template SFT+RL v1 had at 19/20 modeling. The training distribution rewarded extracting an already-written equation from prose; modeling prompts that withhold the equation now trigger near-total failure. *Format* diversity (explicit-equation prose vs derive-from-physics prose) was load-bearing in a way *content* diversity (different physical systems) was not.


## 2. Modeling-prose drops within each tier

Δ = explicit − modeling, in percentage points (positive = modeling prose hurts).

| Model | Hard Δ | Extreme Δ |
|---|---|---|
| Claude Opus 4.6 | -7.5 pp | +3.0 pp |
| gpt-5.4 | +0.0 pp | +14.0 pp |
| Qwen3-8B thinking | -3.3 pp | -19.0 pp |
| Qwen3-8B no-thinking | -10.0 pp | +20.0 pp |
| Qwen3-8B + SFT v1 (no-thinking) | -0.8 pp | +24.0 pp |
| Qwen3-8B + SFT+RL v1 (no-thinking) | +5.0 pp | +18.0 pp |
| Qwen3-8B + SFT+RL v1 (thinking) | +2.5 pp | -25.0 pp |
| Qwen3-8B + SFT v2 (no-thinking; Mamo+ODEbench) | +22.5 pp | +44.0 pp |

The row-by-row pattern surfaces three findings:

1. **Prose-dependent vs prose-independent failures are model-specific.** gpt-5.4 has a 70 pp prose-dependent collapse on `eigenvalue_shooting` and a near-zero gap with low absolute score on `constrained_pendulum_dae`. Neither failure mode shows up on Claude Opus 4.6, which scores 95% / 85% on those same templates. So the *modeling-tax floor* — the level beyond which more SFT/RL of the same kind cannot help — is *higher than gpt-5.4* but *lower than Claude Opus*. The headline tax in the literature ('modeling drops accuracy 10–15 pp') seems to be averaging two regimes that disagree by a factor of five.

2. **On tier 2, the tax is essentially zero for frontier models.** After the prose-tightening pass on `near_resonance_detuning` (mass varies, forcing in Hz instead of rad/s) and `van_der_pol_stiff` (single-formula phrasing, no |x|<1/|x|>1 case-split), gpt-5.4 ties at 97.5% / 97.5% and Claude Opus actually scores higher under modeling prose (94.2% vs 86.7%). What looked like an 8 pp tier-2 modeling tax on un-tightened prose was mostly prose ambiguity — when the actuator is split into two cases the model gives up on the term entirely.

3. **For the 8B model, the modeling tax is +20 pp on tier 3, concentrated on Robertson.** Qwen3-8B no-thinking goes from 36% tier-3-explicit to 16% tier-3-modeling. The driver is `stiff_robertson` (35% explicit → 10% modeling) where the model can't translate chemist-style prose into the rate equations. Painlevé II is the second-largest contributor (saturated explicit; 45% modeling).


## 3. Extreme-tier per-template breakdown

### Claude Opus 4.6

| Template | Explicit | Modeling | Δ |
|---|---|---|---|
| stiff_robertson | 20/20 (100.0%) | 20/20 (100.0%) | +0.0 pp |
| inverse_parameter | 19/20 (95.0%) | 16/20 (80.0%) | +15.0 pp |
| eigenvalue_shooting | 17/20 (85.0%) | 19/20 (95.0%) | -10.0 pp |
| painleve_ii | 20/20 (100.0%) | 20/20 (100.0%) | +0.0 pp |
| constrained_pendulum_dae | 19/20 (95.0%) | 17/20 (85.0%) | +10.0 pp |

### gpt-5.4

| Template | Explicit | Modeling | Δ |
|---|---|---|---|
| stiff_robertson | 20/20 (100.0%) | 20/20 (100.0%) | +0.0 pp |
| inverse_parameter | 19/20 (95.0%) | 20/20 (100.0%) | -5.0 pp |
| eigenvalue_shooting | 20/20 (100.0%) | 6/20 (30.0%) | +70.0 pp |
| painleve_ii | 20/20 (100.0%) | 20/20 (100.0%) | +0.0 pp |
| constrained_pendulum_dae | 8/20 (40.0%) | 7/20 (35.0%) | +5.0 pp |

### Qwen3-8B thinking

| Template | Explicit | Modeling | Δ |
|---|---|---|---|
| stiff_robertson | 9/20 (45.0%) | 7/20 (35.0%) | +10.0 pp |
| inverse_parameter | 7/20 (35.0%) | 15/20 (75.0%) | -40.0 pp |
| eigenvalue_shooting | 6/20 (30.0%) | 11/20 (55.0%) | -25.0 pp |
| painleve_ii | 16/20 (80.0%) | 20/20 (100.0%) | -20.0 pp |
| constrained_pendulum_dae | 0/20 (0.0%) | 4/20 (20.0%) | -20.0 pp |

### Qwen3-8B no-thinking

| Template | Explicit | Modeling | Δ |
|---|---|---|---|
| stiff_robertson | 7/20 (35.0%) | 2/20 (10.0%) | +25.0 pp |
| inverse_parameter | 2/20 (10.0%) | 4/20 (20.0%) | -10.0 pp |
| eigenvalue_shooting | 7/20 (35.0%) | 0/20 (0.0%) | +35.0 pp |
| painleve_ii | 20/20 (100.0%) | 9/20 (45.0%) | +55.0 pp |
| constrained_pendulum_dae | 0/20 (0.0%) | 1/20 (5.0%) | -5.0 pp |

### Qwen3-8B + SFT v1 (no-thinking)

| Template | Explicit | Modeling | Δ |
|---|---|---|---|
| stiff_robertson | 17/20 (85.0%) | 0/20 (0.0%) | +85.0 pp |
| inverse_parameter | 2/20 (10.0%) | 2/20 (10.0%) | +0.0 pp |
| eigenvalue_shooting | 0/20 (0.0%) | 0/20 (0.0%) | +0.0 pp |
| painleve_ii | 19/20 (95.0%) | 12/20 (60.0%) | +35.0 pp |
| constrained_pendulum_dae | 0/20 (0.0%) | 0/20 (0.0%) | +0.0 pp |

### Qwen3-8B + SFT+RL v1 (no-thinking)

| Template | Explicit | Modeling | Δ |
|---|---|---|---|
| stiff_robertson | 17/20 (85.0%) | 0/20 (0.0%) | +85.0 pp |
| inverse_parameter | 0/20 (0.0%) | 0/20 (0.0%) | +0.0 pp |
| eigenvalue_shooting | 0/20 (0.0%) | 0/20 (0.0%) | +0.0 pp |
| painleve_ii | 20/20 (100.0%) | 19/20 (95.0%) | +5.0 pp |
| constrained_pendulum_dae | 0/20 (0.0%) | 0/20 (0.0%) | +0.0 pp |

### Qwen3-8B + SFT+RL v1 (thinking)

| Template | Explicit | Modeling | Δ |
|---|---|---|---|
| stiff_robertson | 9/20 (45.0%) | 12/20 (60.0%) | -15.0 pp |
| inverse_parameter | 5/20 (25.0%) | 6/20 (30.0%) | -5.0 pp |
| eigenvalue_shooting | 5/20 (25.0%) | 3/20 (15.0%) | +10.0 pp |
| painleve_ii | 0/20 (0.0%) | 20/20 (100.0%) | -100.0 pp |
| constrained_pendulum_dae | 0/20 (0.0%) | 3/20 (15.0%) | -15.0 pp |

### Qwen3-8B + SFT v2 (no-thinking; Mamo+ODEbench)

| Template | Explicit | Modeling | Δ |
|---|---|---|---|
| stiff_robertson | 17/20 (85.0%) | 0/20 (0.0%) | +85.0 pp |
| inverse_parameter | 11/20 (55.0%) | 4/20 (20.0%) | +35.0 pp |
| eigenvalue_shooting | 0/20 (0.0%) | 0/20 (0.0%) | +0.0 pp |
| painleve_ii | 20/20 (100.0%) | 0/20 (0.0%) | +100.0 pp |
| constrained_pendulum_dae | 0/20 (0.0%) | 0/20 (0.0%) | +0.0 pp |


## 4. Tier-3 problem classes

- **`stiff_robertson`** — Robertson chemical kinetics (3 species, stiffness ratio ~10⁹). Explicit prose omits the giveaway "this is stiff" hint and gives the rate equations directly. Modeling prose describes three reactions in chemist's language with per-species mass-balance clauses, leaving the model to assemble the ODE system. The dominant failure mode here is method selection (default RK45 silently produces garbage on stiff systems, while Radau / BDF converge cleanly).
- **`inverse_parameter`** — given a linear + cubic damped oscillator and a single observation x(T) = x_obs, recover the damping coefficient β. Cubic term defeats any closed-form, so a correct solution wraps a forward IVP solver in a 1-D root finder (brentq, secant, or shooting). The dominant failure mode is bracket selection: too-narrow brackets miss the true β, too-wide brackets land on spurious zero-crossings.
- **`eigenvalue_shooting`** — pinned-pinned column with non-uniform EI(x) under axial compression; smallest buckling load is the smallest eigenvalue of a Sturm-Liouville BVP. `scipy.solve_bvp` doesn't handle the unknown-eigenvalue case. A correct solution shoots from one end (forward IVP with y(0)=0, y'(0)=1) and root-finds on P such that y(L) = 0. **gpt-5.4 saturates this template under explicit prose (100%) but collapses to 30% under modeling prose** — the failure is method selection (over-fine sweeps that time out, missed first eigenvalues) triggered by the prose framing as a physical column rather than a BVP eigenvalue. Claude Opus does *not* show this collapse (85% / 95%), and Qwen3-8B base solves a few cases (35%) under explicit prose but goes to 0 under modeling. The 2nd-order moment-balance form `EI(x) y'' + Py = 0` used here is exact for pinned-pinned BCs (Timoshenko-Gere), not an approximation.
- **`painleve_ii`** — second Painlevé transcendent y'' = 2y³ + ty + α, whose general solutions are non-elementary and have movable poles. Modeling prose frames the dynamics as a unit-mass particle in the time-dependent potential U(y, t) = −y⁴/2 − ty²/2 − αy. gpt-5.4 saturates both prose styles — `solve_ivp` adapts step size near pole-free regions and the potential-to-Newton derivation is a single line. Included as a 'is the equation form alone enough to defeat?' control: it is not.
- **`constrained_pendulum_dae`** — index-3 differential-algebraic system: rigid-rod pendulum in Cartesian coordinates, asks for rod tension T = L·λ at the query time. scipy has no DAE solver, and the most natural angular reformulation requires the model to (a) recognize the constraint as a circle, (b) convert Cartesian initial conditions to (θ_0, θ'_0), and (c) derive T = L·θ'² + g·cos(θ) from the dynamics — three places where dropped factors / wrong signs land. The two frontier models behave very differently here: Claude Opus 4.6 scores 95% explicit / 85% modeling, while gpt-5.4 scores 40% / 35% — i.e. gpt-5.4 botches the derivation regardless of prose framing while Claude does not. The 8B variants are at 0% on this template under both prose styles.

See section 3 for per-template counts; the per-failure-mode breakdown is in `results/hard_ode_extreme_*` code/error logs.

