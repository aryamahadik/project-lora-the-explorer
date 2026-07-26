# Hard-ODE: Explicit Equation vs. Modeling-Required Prose

Same gold answers, two prose conditions. **Explicit** prose writes the ODE in the question text; **modeling** prose is Mamo-style natural language describing the physical situation, so the model must derive the ODE before solving. Same parameters, same gold; the only thing that changes is the prose. The headline gap (explicit − modeling) measures how much frontier accuracy is due to recognising the equation rather than solving it.


## 1. Headline accuracy (all 120 problems)

| Model | Explicit | Modeling | Δ (drop) |
|---|---|---|---|
| Claude Opus 4.6 | 104/120 (86.7%) | 113/120 (94.2%) | -7.5 pp |
| gpt-5.4 | 117/120 (97.5%) | 117/120 (97.5%) | +0.0 pp |
| Qwen3-8B thinking | — | — | — |
| Qwen3-8B no-thinking | 41/120 (34.2%) | 53/120 (44.2%) | -10.0 pp |
| SFT v1 (no-think) | 40/120 (33.3%) | 41/120 (34.2%) | -0.8 pp |
| SFT+RL v1 (no-think) | 73/120 (60.8%) | 67/120 (55.8%) | +5.0 pp |
| SFT v1 (thinking) | — | — | — |
| SFT+RL v1 (thinking) | — | — | — |


## 2. Per-template breakdown

### Claude Opus 4.6

| Template | Explicit | Modeling | Δ |
|---|---|---|---|
| pendulum_large_angle | 20/20 (100%) | 20/20 (100%) | +0 pp |
| near_resonance_detuning | 15/20 (75%) | 16/20 (80%) | -5 pp |
| discontinuous_forcing | 18/20 (90%) | 19/20 (95%) | -5 pp |
| van_der_pol_stiff | 19/20 (95%) | 19/20 (95%) | +0 pp |
| mathieu_parametric | 13/20 (65%) | 19/20 (95%) | -30 pp |
| duffing_oscillator | 19/20 (95%) | 20/20 (100%) | -5 pp |

### gpt-5.4

| Template | Explicit | Modeling | Δ |
|---|---|---|---|
| pendulum_large_angle | 20/20 (100%) | 20/20 (100%) | +0 pp |
| near_resonance_detuning | 17/20 (85%) | 17/20 (85%) | +0 pp |
| discontinuous_forcing | 20/20 (100%) | 20/20 (100%) | +0 pp |
| van_der_pol_stiff | 20/20 (100%) | 20/20 (100%) | +0 pp |
| mathieu_parametric | 20/20 (100%) | 20/20 (100%) | +0 pp |
| duffing_oscillator | 20/20 (100%) | 20/20 (100%) | +0 pp |

### Qwen3-8B no-thinking

| Template | Explicit | Modeling | Δ |
|---|---|---|---|
| pendulum_large_angle | 11/20 (55%) | 12/20 (60%) | -5 pp |
| near_resonance_detuning | 0/20 (0%) | 3/20 (15%) | -15 pp |
| discontinuous_forcing | 4/20 (20%) | 18/20 (90%) | -70 pp |
| van_der_pol_stiff | 17/20 (85%) | 20/20 (100%) | -15 pp |
| mathieu_parametric | 9/20 (45%) | 0/20 (0%) | +45 pp |
| duffing_oscillator | 0/20 (0%) | 0/20 (0%) | +0 pp |

### SFT v1 (no-think)

| Template | Explicit | Modeling | Δ |
|---|---|---|---|
| pendulum_large_angle | 3/20 (15%) | 0/20 (0%) | +15 pp |
| near_resonance_detuning | 0/20 (0%) | 0/20 (0%) | +0 pp |
| discontinuous_forcing | 10/20 (50%) | 12/20 (60%) | -10 pp |
| van_der_pol_stiff | 19/20 (95%) | 20/20 (100%) | -5 pp |
| mathieu_parametric | 1/20 (5%) | 2/20 (10%) | -5 pp |
| duffing_oscillator | 7/20 (35%) | 7/20 (35%) | +0 pp |

### SFT+RL v1 (no-think)

| Template | Explicit | Modeling | Δ |
|---|---|---|---|
| pendulum_large_angle | 20/20 (100%) | 20/20 (100%) | +0 pp |
| near_resonance_detuning | 0/20 (0%) | 2/20 (10%) | -10 pp |
| discontinuous_forcing | 16/20 (80%) | 16/20 (80%) | +0 pp |
| van_der_pol_stiff | 19/20 (95%) | 20/20 (100%) | -5 pp |
| mathieu_parametric | 1/20 (5%) | 1/20 (5%) | +0 pp |
| duffing_oscillator | 17/20 (85%) | 8/20 (40%) | +45 pp |


## 3. Methodology

- Same 120 problems generated with seed=42; only `--style modeling` differs at prose-render time. Internal sampling, parameter values, and gold answers are bit-identical between the two runs.
- The explicit prose embeds the ODE in the question (e.g. `x'' + α·x + β·x³ = γ·cos(ω·t)`) and may also hint at numerical method choice (e.g. "this system is stiff").
- The modeling prose follows the Mamo voice: an engineer describing a physical situation in natural language, with no equations, leaving the modeling step (Newton's law, Kirchhoff's law, etc.) to the model.
- After an adversarial Codex review on 2026-04-30, the modeling prose for two templates was tightened to remove unintended shortcut hints: `near_resonance_detuning` now varies the mass (was fixed at 1 kg) and reports the forcing as a frequency in Hz rather than an angular frequency in rad/s; `van_der_pol_stiff` now describes the actuator force as a single signed-magnitude expression rather than a `|x|<1` / `|x|>1` case split (which the model sometimes parsed as too complex and then dropped the actuator term entirely, treating the system as a harmonic oscillator).
- A drop from 100% (explicit) to <100% (modeling) on the same problem isolates the model's *modeling* capability from its *solving* capability — both contribute to the deployed task, but they're separately measurable here.

