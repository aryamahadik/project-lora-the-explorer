# All eval runs — comprehensive matrix

Each row is one model variant. Each column is one benchmark cell. `c/t (pct)` reads as "correct / attempted (accuracy)".

- **Mamo** = 110 second-order problems out of the full 346-row Mamo benchmark (filtered at load time).
- **Synthetic 2nd-order** = the synthetic 2nd-order eval (count is /150 for original runs and /220 for runs that include pendulum_small_angle reruns; mismatch reflects whether the run was done before or after the pendulum linearization fix).
- **Tier-2** = 6 hard templates × 20 instances = 120 (pendulum_large_angle, near_resonance_detuning, discontinuous_forcing, van_der_pol_stiff, mathieu_parametric, duffing_oscillator).
- **Tier-3** = 5 extreme templates × 20 = 100 (stiff_robertson, inverse_parameter, eigenvalue_shooting, painleve_ii, constrained_pendulum_dae).
- **explicit** = ODE handed to the model in prose. **modeling** = prose describes the physics, model derives the ODE.

## Frontier

| Model | Mamo (2nd) | Synth 2nd | T2 expl | T2 model | T3 expl | T3 model |
|---|---|---|---|---|---|---|
| Claude Opus 4.6 | 76/110 (69.1%) | 145/150 (96.7%) | 104/120 (86.7%) | 113/120 (94.2%) | 95/100 (95.0%) | 92/100 (92.0%) |
| Claude Sonnet 4.6 | — | — | — | — | — | — |
| gpt-5.4 | 69/110 (62.7%) | 144/150 (96.0%) | 117/120 (97.5%) | 117/120 (97.5%) | 87/100 (87.0%) | 73/100 (73.0%) |

## Open-weights base (no fine-tune)

| Model | Mamo (2nd) | Synth 2nd | T2 expl | T2 model | T3 expl | T3 model |
|---|---|---|---|---|---|---|
| Qwen3-8B no-thinking | 27/110 (24.5%) | 49/150 (32.7%) | 41/120 (34.2%) | 53/120 (44.2%) | 36/100 (36.0%) | 16/100 (16.0%) |
| Qwen3-8B thinking | 66/110 (60.0%) | 105/150 (70.0%) | 76/120 (63.3%) | 80/120 (66.7%) | 38/100 (38.0%) | 57/100 (57.0%) |
| Llama-3.1-8B-Instruct | 6/110 (5.5%) | — | 44/120 (36.7%) | 19/120 (15.8%) | 14/100 (14.0%) | 0/100 (0.0%) |

## Fine-tuned v1 (Mamo first-order/systems only)

| Model | Mamo (2nd) | Synth 2nd | T2 expl | T2 model | T3 expl | T3 model |
|---|---|---|---|---|---|---|
| Qwen3-8B + SFT v1 (no-think) | 24/110 (21.8%) | 62/150 (41.3%) | 40/120 (33.3%) | 41/120 (34.2%) | 38/100 (38.0%) | 14/100 (14.0%) |
| Qwen3-8B + SFT v1 (thinking) | 66/110 (60.0%) | 121/220 (55.0%) | — | — | — | — |
| Qwen3-8B + RL v1 (no SFT prior) | 33/110 (30.0%) | — | 79/120 (65.8%) | 55/120 (45.8%) | 47/100 (47.0%) | 20/100 (20.0%) |
| Qwen3-8B + SFT+RL v1 (no-think) | 43/110 (39.1%) | 89/150 (59.3%) | 73/120 (60.8%) | 67/120 (55.8%) | 37/100 (37.0%) | 19/100 (19.0%) |
| Qwen3-8B + SFT+RL v1 (thinking) | 68/110 (61.8%) | 132/220 (60.0%) | 82/120 (68.3%) | 79/120 (65.8%) | 19/100 (19.0%) | 44/100 (44.0%) |

## Fine-tuned v2 (Mamo first-order/systems + ODEbench)

| Model | Mamo (2nd) | Synth 2nd | T2 expl | T2 model | T3 expl | T3 model |
|---|---|---|---|---|---|---|
| Qwen3-8B + SFT v2 (no-think) | 37/110 (33.6%) | — | 81/120 (67.5%) | 54/120 (45.0%) | 48/100 (48.0%) | 4/100 (4.0%) |
| Qwen3-8B + RL v2 (no SFT prior) | 32/110 (29.1%) | — | 83/120 (69.2%) | 62/120 (51.7%) | 44/100 (44.0%) | 30/100 (30.0%) |
| Qwen3-8B + SFT+RL v2 (no-think) | 36/110 (32.7%) | — | 85/120 (70.8%) | 56/120 (46.7%) | 52/100 (52.0%) | 4/100 (4.0%) |

## RL hyperparameter ablations (Mamo + synth 2nd only)

| Model | Mamo (2nd) | Synth 2nd | T2 expl | T2 model | T3 expl | T3 model |
|---|---|---|---|---|---|---|
| Qwen3-8B + RL dense reward | 32/110 (29.1%) | — | — | — | — | — |
| Qwen3-8B + SFT+RL @ step 25 | 43/110 (39.1%) | — | — | — | — | — |
| Qwen3-8B + SFT+RL @ step 50 | 24/110 (21.8%) | — | — | — | — | — |
| Qwen3-8B + SFT+RL @ step 100 | 28/110 (25.5%) | — | — | — | — | — |
| Qwen3-8B + SFT+RL kl=0.30 | 27/110 (24.5%) | — | — | — | — | — |
| Qwen3-8B + SFT+RL kl=0.90 (v2) | 38/110 (34.5%) | — | — | — | — | — |
| Qwen3-8B + SFT+RL seed=1 | 43/110 (39.1%) | — | — | — | — | — |
| Qwen3-8B + SFT+RL seed=2 | 36/110 (32.7%) | — | — | — | — | — |

## Curriculum / DPO ablations

| Model | Mamo (2nd) | Synth 2nd | T2 expl | T2 model | T3 expl | T3 model |
|---|---|---|---|---|---|---|
| Qwen3-8B + DPO v1 (from base, β=0.1) | 26/110 (23.6%) | — | 55/120 (45.8%) | 60/120 (50.0%) | 37/100 (37.0%) | 24/100 (24.0%) |
| Qwen3-8B + DPO from SFT v1 prior (β=0.01) | 26/110 (23.6%) | — | 42/120 (35.0%) | 42/120 (35.0%) | 36/100 (36.0%) | 15/100 (15.0%) |
| Qwen3-8B + SFT+RL 1st-order only → 2nd | 19/110 (17.3%) | — | — | — | — | — |
| Qwen3-8B + SFT+RL 1st-order only → sys | — | — | — | — | — | — |

## Other / non-staircase runs

| Run dir | correct/total |
|---|---|
| `anthropic_claude-opus-4-6` | 10/10 (100.0%) |
| `anthropic_claude-sonnet-4-6` | 4/5 (80.0%) |
| `hard_ode_extreme_modeling_openai_gpt-5-4.PRE_RERUN` | 73/100 (73.0%) |
| `hard_ode_extreme_openai_gpt-5-4.PRE_RERUN` | 84/100 (84.0%) |
| `hard_ode_extreme_tinker_qwen3-8b-dpo-sftprior-v1.PARTIAL_63` | 21/63 (33.3%) |
| `hard_ode_modeling_openai_gpt-5-4.PRE_HARDENING` | 110/120 (91.7%) |
| `hard_ode_modeling_tinker_qwen3-8b-rl-v1.RACE_CORRUPTED` | 51/118 (43.2%) |
| `hard_ode_openai_gpt-5-4.PRE_HARDENING` | 120/120 (100.0%) |
| `hard_ode_openai_gpt-5-4_duffing_oscillator_rerun` | 20/20 (100.0%) |
| `hard_ode_openai_gpt-5-4_mathieu_parametric_rerun` | 20/20 (100.0%) |
| `hard_ode_openai_gpt-5-4_nr_rerun` | 20/20 (100.0%) |
| `hard_ode_tinker_qwen3-8b-sft-rl-thinking-v1.PARTIAL_4096` | 21/54 (38.9%) |
| `lp_complex_lp_openai_gpt-5-4` | 78/211 (37.0%) |
| `lp_easy_lp_openai_gpt-5-4` | 576/652 (88.3%) |
| `ode_openai_gpt-5-4_odebench` | 111/114 (97.4%) |
| `ode_openai_gpt-5-4_scibench` | 43/55 (78.2%) |
| `ode_tinker_Qwen-Qwen3-8B-system` | 8/40 (20.0%) |
| `odebench_smoke` | 5/5 (100.0%) |
| `odebench_smoke_sys` | 5/5 (100.0%) |
| `openai_gpt-5-4` | 50/100 (50.0%) |
| `scibench_smoke` | 3/3 (100.0%) |
| `smoke_qwen3-8b-sft-v1` | 0/2 (0.0%) |
| `smoke_tinker_llama` | 0/2 (0.0%) |
| `smoke_tinker_qwen` | 0/2 (0.0%) |
| `smoke_tinker_qwen_thinking` | 0/2 (0.0%) |
| `synthetic_2nd_pendulum_claude-opus-4-6` | 29/30 (96.7%) |
| `synthetic_2nd_pendulum_gpt-5-4` | 27/30 (90.0%) |
| `synthetic_2nd_pendulum_qwen3-8b` | 28/30 (93.3%) |
| `synthetic_2nd_pendulum_sft-rl-v1` | 16/30 (53.3%) |
| `synthetic_2nd_pendulum_sft-v1` | 15/30 (50.0%) |
| `templates_2ndorder_smoke` | 15/15 (100.0%) |
| `templates_2ndorder_smoke_v2` | 15/15 (100.0%) |
| `templates_smoke` | 3/9 (33.3%) |
| `templates_smoke_bvp` | 5/5 (100.0%) |
| `templates_smoke_bvp_v2` | 5/5 (100.0%) |
| `templates_smoke_event` | 5/5 (100.0%) |
| `templates_smoke_event_v2` | 4/5 (80.0%) |
| `templates_smoke_stiff` | 5/5 (100.0%) |
