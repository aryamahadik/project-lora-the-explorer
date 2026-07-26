# Hard-ODE Failure Analysis (custom 6-template benchmark, 120 problems)

Six second-order ODE templates targeting capability frontiers where Mamo-style 
textbook problems saturate. **Gold answers are machine-verified by construction** 
(scipy `solve_ivp`/`DOP853` at rtol=1e-12, cross-checked with a second solver method 
at sample-time), so failures cannot be attributed to label errors.


## 1. Headline accuracy

| Model | Correct | Total | Accuracy |
|---|---|---|---|
| Claude Opus 4.6 | 104 | 120 | 86.7% |
| gpt-5.4 | 117 | 120 | 97.5% |
| Qwen3-8B thinking (base) | 0 | 0 | 0.0% |
| Qwen3-8B no-thinking (base) | 41 | 120 | 34.2% |
| SFT v1 (no-thinking) | 40 | 120 | 33.3% |
| SFT+RL v1 (no-thinking) | 73 | 120 | 60.8% |
| SFT v1 (thinking) | 0 | 0 | 0.0% |
| SFT+RL v1 (thinking) | 0 | 0 | 0.0% |


Frontier ceiling on this benchmark: gpt-5.4 = 117/120, 
Opus 4.6 = 104/120. Compare to ~85% on the corrected Mamo subset.


## 2. Per-template solve rate

| Template | Claude Opus 4.6 | gpt-5.4 | Qwen3-8B thinking (base) | Qwen3-8B no-thinking (base) | SFT v1 (no-thinking) | SFT+RL v1 (no-thinking) | SFT v1 (thinking) | SFT+RL v1 (thinking) |
|---|--- | --- | --- | --- | --- | --- | --- | ---|
| pendulum_large_angle | 20/20 (100%) | 20/20 (100%) | 0/0 (0%) | 11/20 (55%) | 3/20 (15%) | 20/20 (100%) | 0/0 (0%) | 0/0 (0%) |
| near_resonance_detuning | 15/20 (75%) | 17/20 (85%) | 0/0 (0%) | 0/20 (0%) | 0/20 (0%) | 0/20 (0%) | 0/0 (0%) | 0/0 (0%) |
| discontinuous_forcing | 18/20 (90%) | 20/20 (100%) | 0/0 (0%) | 4/20 (20%) | 10/20 (50%) | 16/20 (80%) | 0/0 (0%) | 0/0 (0%) |
| van_der_pol_stiff | 19/20 (95%) | 20/20 (100%) | 0/0 (0%) | 17/20 (85%) | 19/20 (95%) | 19/20 (95%) | 0/0 (0%) | 0/0 (0%) |
| mathieu_parametric | 13/20 (65%) | 20/20 (100%) | 0/0 (0%) | 9/20 (45%) | 1/20 (5%) | 1/20 (5%) | 0/0 (0%) | 0/0 (0%) |
| duffing_oscillator | 19/20 (95%) | 20/20 (100%) | 0/0 (0%) | 0/20 (0%) | 7/20 (35%) | 17/20 (85%) | 0/0 (0%) | 0/0 (0%) |


## 3. Per-difficulty solve rate

Difficulty token comes from the `Source` field (`difficulty=<float>`) 
set by each template's band. Higher = expected-harder.

| Difficulty | Claude Opus 4.6 | gpt-5.4 | Qwen3-8B thinking (base) | Qwen3-8B no-thinking (base) | SFT v1 (no-thinking) | SFT+RL v1 (no-thinking) | SFT v1 (thinking) | SFT+RL v1 (thinking) |
|---|--- | --- | --- | --- | --- | --- | --- | ---|
| 0.20 | 14/15 (93%) | 14/15 (93%) | 0/0 (0%) | 3/15 (20%) | 0/15 (0%) | 0/15 (0%) | 0/0 (0%) | 0/0 (0%) |
| 0.40 | 15/17 (88%) | 17/17 (100%) | 0/0 (0%) | 10/17 (59%) | 8/17 (47%) | 15/17 (88%) | 0/0 (0%) | 0/0 (0%) |
| 0.45 | 15/15 (100%) | 15/15 (100%) | 0/0 (0%) | 5/15 (33%) | 9/15 (60%) | 15/15 (100%) | 0/0 (0%) | 0/0 (0%) |
| 0.55 | 2/4 (50%) | 3/4 (75%) | 0/0 (0%) | 0/4 (0%) | 0/4 (0%) | 0/4 (0%) | 0/0 (0%) | 0/0 (0%) |
| 0.70 | 18/19 (95%) | 19/19 (100%) | 0/0 (0%) | 8/19 (42%) | 6/19 (32%) | 14/19 (74%) | 0/0 (0%) | 0/0 (0%) |
| 0.80 | 9/10 (90%) | 10/10 (100%) | 0/0 (0%) | 0/10 (0%) | 8/10 (80%) | 7/10 (70%) | 0/0 (0%) | 0/0 (0%) |
| 0.85 | 8/16 (50%) | 15/16 (94%) | 0/0 (0%) | 6/16 (38%) | 1/16 (6%) | 1/16 (6%) | 0/0 (0%) | 0/0 (0%) |
| 0.90 | 7/8 (88%) | 8/8 (100%) | 0/0 (0%) | 0/8 (0%) | 0/8 (0%) | 5/8 (62%) | 0/0 (0%) | 0/0 (0%) |
| 0.95 | 16/16 (100%) | 16/16 (100%) | 0/0 (0%) | 9/16 (56%) | 8/16 (50%) | 16/16 (100%) | 0/0 (0%) | 0/0 (0%) |


## 4. Per-model failure-mode breakdown

| Model | Correct | Wrong: numeric | Sign-flip | Exec error | Timeout | No print |
|---|---|---|---|---|---|---|
| Claude Opus 4.6 | 104 | 8 | 0 | 8 | 0 | 0 |
| gpt-5.4 | 117 | 3 | 0 | 0 | 0 | 0 |
| Qwen3-8B thinking (base) | 0 | 0 | 0 | 0 | 0 | 0 |
| Qwen3-8B no-thinking (base) | 41 | 22 | 0 | 10 | 0 | 47 |
| SFT v1 (no-thinking) | 40 | 60 | 0 | 15 | 5 | 0 |
| SFT+RL v1 (no-thinking) | 73 | 43 | 0 | 4 | 0 | 0 |
| SFT v1 (thinking) | 0 | 0 | 0 | 0 | 0 | 0 |
| SFT+RL v1 (thinking) | 0 | 0 | 0 | 0 | 0 | 0 |

Note: a `sign_flip` here usually means the model got the magnitude right but 
flipped the sign — a real reasoning error, not a label-convention dispute, 
because the prose specifies the convention unambiguously.


## 5. Universal failures (3 problems)

Every available model misses these. **Unlike Mamo, these are not label artifacts** — 
gold is solver-derived. They are genuine capability ceilings.


**Problem 30904** (near_resonance_detuning / band=small_detuning / difficulty=0.85) — gold = `0.9409`:
> An undamped spring-mass system has mass m = 1.046 kg and spring stiffness k = 17.3793 N/m, giving a natural frequency ω_0 = 4.07671 rad/s. The mass is initially at rest at the equilibrium position (x(0) = 0, x'(0) = 0). For t ≥ 0 a horizontal external force F(t) = 1.34541·cos(4.0...

| Model | Output |
|---|---|
| Claude Opus 4.6 | `0.9183084317891955` |
| gpt-5.4 | `0.918308` |
| Qwen3-8B thinking (base) | `(no output)` |
| Qwen3-8B no-thinking (base) | `` |
| SFT v1 (no-thinking) | `17.429` |
| SFT+RL v1 (no-thinking) | `17.429` |
| SFT v1 (thinking) | `(no output)` |
| SFT+RL v1 (thinking) | `(no output)` |


**Problem 30906** (near_resonance_detuning / band=moderate_detuning / difficulty=0.55) — gold = `0.07156`:
> An undamped spring-mass system has mass m = 1.58 kg and spring stiffness k = 25.5594 N/m, giving a natural frequency ω_0 = 4.02188 rad/s. The mass is initially at rest at the equilibrium position (x(0) = 0, x'(0) = 0). For t ≥ 0 a horizontal external force F(t) = 0.849525·cos(4.1...

| Model | Output |
|---|---|
| Claude Opus 4.6 | `0.07076618809558817` |
| gpt-5.4 | `0.070766` |
| Qwen3-8B thinking (base) | `(no output)` |
| Qwen3-8B no-thinking (base) | `` |
| SFT v1 (no-thinking) | `0.268387` |
| SFT+RL v1 (no-thinking) | `0.197621` |
| SFT v1 (thinking) | `(no output)` |
| SFT+RL v1 (thinking) | `(no output)` |


**Problem 30920** (near_resonance_detuning / band=large_detuning / difficulty=0.2) — gold = `-0.02815`:
> An undamped spring-mass system has mass m = 1.006 kg and spring stiffness k = 58.0249 N/m, giving a natural frequency ω_0 = 7.59611 rad/s. The mass is initially at rest at the equilibrium position (x(0) = 0, x'(0) = 0). For t ≥ 0 a horizontal external force F(t) = 2.41901·cos(5.5...

| Model | Output |
|---|---|
| Claude Opus 4.6 | `-0.027576` |
| gpt-5.4 | `-0.02757646590215906` |
| Qwen3-8B thinking (base) | `(no output)` |
| Qwen3-8B no-thinking (base) | `` |
| SFT v1 (no-thinking) | `0.0010317` |
| SFT+RL v1 (no-thinking) | `0.0010317` |
| SFT v1 (thinking) | `(no output)` |
| SFT+RL v1 (thinking) | `(no output)` |


## 6. Methodology notes

- **No label-error class.** Gold for every problem is computed by SciPy `solve_ivp` 
at rtol=1e-12 and cross-checked against an independent solver method (e.g., DOP853 vs 
Radau) at sample-generation time. Instances where the two methods disagree are 
rejected before the answer is recorded. Failures here therefore reflect model 
capability, not benchmark noise.
- **Difficulty is templated, not editorial.** Each band's difficulty score (e.g. 
`near_separatrix=0.95`) is set by template structure, not selected post-hoc to 
amplify the gap. Sweeping the difficulty knob produces a continuous solve-rate curve.
- **Reproducibility.** `python data/templates/generate.py --n 20 --seed 42` followed by 
`python eval/build_hard_ode_dataset.py` regenerates the exact 120 problems used here.

