# LoRA-the-Explorer: Solver-Verified ODE Modeling from Natural Language

We test whether a small open-weights model (Qwen3-8B at LoRA cost) can translate natural-language ODE problems into executable SciPy code that produces the right numeric answer. Correctness is binary and automated: the harness runs the generated script, captures stdout, and matches a numeric answer against gold to four significant figures. There is no judge model, no rubric ambiguity.

This isolates *modeling* from *solving*. Frontier models can solve almost any well-stated ODE. The harder skill is formulating it from a physical description, and that's where small open models drop tens of percentage points.

We probe this with a three-tier benchmark and a paired prose ablation (explicit-equation prose vs. Mamo-style modeling-required prose, *same gold*), and fine-tune Qwen3-8B with SFT, on-policy RL with execution reward, and DPO ablations.

## Project history

The original proposal targeted the full Mamo benchmark, including LP/MILP optimization splits. We narrowed to ODE only after two findings.

1. Frontier ODE accuracy was lower than expected on second-order problems (gpt-5.4 49.1% pre-audit), so an 8B model had real headroom.
2. LP correctness verification is structurally harder, because a single LP has many equivalent formulations and a wrong formulation can still produce the right optimal value.

ODE correctness via SciPy `solve_ivp` numeric output is closer to a binary, formulation-faithful check.

A second pivot landed mid-project. Cross-model failure analysis on the Mamo second-order split surfaced 17 problems where all three frontier models (gpt-5.4, Claude Opus 4.6, Qwen3-8B-thinking) agreed on an answer that differed from Mamo's gold. Manual physics audit confirmed sign-convention contradictions, unreproducible golds, and W-as-mass vs. $W = m \cdot g$ convention errors. Post-audit numbers appear in the Evaluation section.

## Evaluation

Three tiers, each with two prose styles. Same gold answers in each tier. Only the prose changes.


| Tier | Set                 | n   | Source                     | What it isolates                           |
| ---- | ------------------- | --- | -------------------------- | ------------------------------------------ |
| 1    | Mamo (second-order) | 110 | Mamo benchmark             | textbook ODE word problems                 |
| 2    | Hard custom         | 120 | 6 second-order families    | nonlinear / stiff / parametric oscillators |
| 3    | Extreme custom      | 100 | 5 distinct problem classes | classes that defeat forward-IVP shortcuts  |


Tier-2 templates (20 each): pendulum (large-angle), near-resonance detuning, discontinuous forcing, van der Pol (stiff), Mathieu, Duffing.

Tier-3 templates (20 each): Robertson stiff chemistry, inverse-parameter (root-find composed with forward IVP), eigenvalue shooting (buckling load), Painlevé II transcendent, constrained-pendulum DAE (index-3, rod-tension query).

**Prose styles.** Explicit prose embeds the ODE in the question text and may hint at numerical method. Modeling prose is a Mamo-style framing with a physical scenario and no equations, so the model has to derive the ODE itself. Same parameters and same gold across the two styles, so the gap measures the modeling tax alone.

**Scoring.** A single Python script per problem, executed in a sandbox with a 30-second timeout. The model's stdout must contain a number within 1% of the 4-sig-fig gold. Datasets at `data/templates/` are parameterised; gold values are computed by SciPy DOP853/Radau and cross-checked with an independent method.

![Frontier baseline: gpt-5.4 zero-shot on Mamo first-order vs. second-order](figures/1_frontier_gpt54_mamo_splits.png)

*Figure 1. Executable rate stays high (>91%) on every split; semantic accuracy drops sharply on ODE 2nd-order and LP-complex. The gap is the modeling tax — code that runs but is wrong.*

GPT-5.4 saturates Mamo first-order at 82.1% but drops to 49.1% on second-order against the original gold (figure above). Post-audit, gpt-5.4 second-order moves to 62.7%, Claude Opus 4.6 from 56.4% to 69.1%, and our best 8B (SFT+RL v1 thinking) from 50.0% to 61.8%. Either way the second-order split is the right hold-out for fine-tuning a small open-weights model.

**Mamo gold-label audit.** The cross-model consensus cluster identified 17 problems with bad gold:

- 4 sign-convention contradictions
- 7 unreproducible golds
- 3 W-as-mass vs. $W = m \cdot g$ convention errors
- 2 physically-impossible golds
- 1 ambiguous sign convention

The original split is preserved at `Mamo/data/ode/mamo_ode_original.jsonl`. Corrections are tracked in `analysis/mamo_label_corrections.json` with per-item physics justification, and `analysis/regrade_mamo_results.py` re-grades existing model outputs against the corrected gold. Tier-2/3 cells are unaffected since template ids are 30001–31599, disjoint from Mamo's 1–346.

## Training

Base: Qwen/Qwen3-8B, served on Tinker (LoRA-only fine-tuning).

**SFT v1 (no-thinking).** 189 (prompt, code) pairs from gpt-5.4's correct zero-shot solutions to the first-order and system subsets of Mamo (second-order is held out for eval). LoRA rank 32, batch 16, 9 epochs, cosine LR $2 \times 10^{-4}$. The non-thinking renderer (`qwen3_disable_thinking`) emits direct code with no `<think>` trace.

**SFT v1 (thinking).** Same data prep, with targets sampled-and-filtered from Qwen3-8B-thinking traces (170 examples that produced correct answers, kept with full reasoning chain). Self-distilling correct rollouts into a separate LoRA isolates the thinking-mode contribution.

**SFT v2 (no-thinking, +ODEbench).** Same recipe as SFT v1 plus 114 ODEbench problems (RC circuits, Lotka-Volterra, FitzHugh-Nagumo, ...), a "real-physics" augmentation hypothesis. 300 (prompt, code) pairs total.

**RL with execution reward.** GRPO-style on-policy RL using the harness's binary execution-correct signal as the only reward. Group size 8, batch 8 problems, importance-sampling loss, LoRA rank 32, LR $4 \times 10^{-5}$, 30 iterations. Four configurations: RL v1 (from base, Mamo first-order/systems), SFT+RL v1 (warm-started from SFT v1, both no-thinking and thinking variants), RL v2 (from base, Mamo + ODEbench), SFT+RL v2 (warm-started from SFT v2, expanded pool).

**DPO ablations.** Off-policy preference learning on (chosen=correct, rejected=wrong) pairs sampled from base Qwen3-8B itself, scored by the harness execution scorer. DPO v1 from base ($\beta=0.1$), DPO-sftprior from SFT v1 ($\beta=0.01$, testing the slide hypothesis "DPO failed because no SFT prior").

**Hyperparameter ablations** (Mamo-only): RL with dense reward (0.3 partial credit for executable-but-wrong), four SFT data sizes (25 / 50 / 100 / 189), three random seeds for SFT+RL, two KL anchor values (0.30 / 0.90), and a curriculum probe (SFT+RL on first-order Mamo only, eval on second-order and systems).

**Held-out splits.** All training data is first-order or system Mamo + (for v2) ODEbench. The `second_order_equation` Mamo split (110 problems) and our custom tier-2/tier-3 benchmarks are never seen during training. Custom-tier datasets are parametrically resampled, so contamination is structurally impossible.

**Reproducing.** Entry points are `sft/train.py`, `rl/train.py`, `dpo/train.py` for training (configs under each directory). The eval scorer is `harness/run_mamo_ode.py` (Mamo and parameterised tier-2/3 datasets); `eval/run_*.sh` are the per-cell drivers that wrap it for tier × prose-style × model. See per-script docstrings for arguments.

To reproduce one row of the staircase (e.g. eval our SFT+RL v1 thinking checkpoint on Mamo 2nd-order):

```bash
python harness/run_mamo_ode.py \
    --provider tinker --model tinker://<sampler-path> \
    --base-model Qwen/Qwen3-8B --renderer qwen3 \
    --type second_order_equation --num 110
```

The harness loads `Mamo/data/ode/mamo_ode.jsonl` (audit-corrected gold) by default; `mamo_ode_original.jsonl` is preserved if you want to score against pre-audit gold. `analysis/regrade_mamo_results.py` is only for re-scoring previously cached eval outputs after a gold change.

## Results

### Three-way comparison

The required comparison on the held-out 110-problem second-order Mamo split (post-audit):


| Configuration                                | Mamo (post-audit) |
| -------------------------------------------- | ----------------- |
| Frontier: Claude Opus 4.6                    | 69.1%             |
| Frontier: gpt-5.4                            | 62.7%             |
| Open base: Qwen3-8B no-thinking              | 24.5%             |
| **Our best: Qwen3-8B + SFT+RL v1 thinking**  | **61.8%**         |
| Our best (no-thinking): Qwen3-8B + SFT+RL v1 | 39.1%             |


In thinking mode we land within ~1pp of gpt-5.4. In no-thinking mode (much cheaper to serve at inference) we close roughly 38% of the base-to-gpt-5.4 gap. Llama-3.1-8B-Instruct (5.5%) is included as a same-size cross-architecture baseline.

### Full staircase

![Headline staircase: 8B variants vs. frontier across all five evaluation cells](figures/5_gap_to_frontier.png)

*Figure 5. No-thinking pipeline closes ~38% of the base→gpt-5.4 gap (14.5/38.2 pp). Thinking pipeline closes 98% — within 1 pp of gpt-5.4 (62.7%) on the held-out 2nd-order Mamo split.*


| Model                                        | Mamo (n=110)       | Hard expl (n=120)  | Hard model (n=120) | Extreme expl (n=100) | Extreme model (n=100) |
| -------------------------------------------- | ------------------ | ------------------ | ------------------ | -------------------- | --------------------- |
| Claude Opus 4.6                              | 76/110 (69.1%)     | 104/120 (86.7%)    | 113/120 (94.2%)    | 95/100 (95.0%)       | 92/100 (92.0%)        |
| gpt-5.4                                      | 69/110 (62.7%)     | 117/120 (97.5%)    | 117/120 (97.5%)    | 87/100 (87.0%)       | 73/100 (73.0%)        |
| **Qwen3-8B (thinking, base)**                | 66/110 (60.0%)     | 76/120 (63.3%)     | 80/120 (66.7%)     | **38/100 (38.0%)**   | **57/100 (57.0%)**    |
| Qwen3-8B (no-thinking, base)                 | 27/110 (24.5%)     | 41/120 (34.2%)     | 53/120 (44.2%)     | 36/100 (36.0%)       | 16/100 (16.0%)        |
| Llama-3.1-8B-Instruct                        | 6/110 (5.5%)       | 44/120 (36.7%)     | 19/120 (15.8%)     | 14/100 (14.0%)       | 0/100 (0.0%)          |
| **v1 pipeline (Mamo first-order + systems)** |                    |                    |                    |                      |                       |
| Qwen3-8B + SFT v1 (no-think)                 | 24/110 (21.8%)     | 40/120 (33.3%)     | 41/120 (34.2%)     | 38/100 (38.0%)       | 14/100 (14.0%)        |
| Qwen3-8B + SFT v1 (thinking)                 | 66/110 (60.0%)     | 75/120 (62.5%)     | 75/120 (62.5%)     | 42/100 (42.0%)       | 45/100 (45.0%)        |
| Qwen3-8B + RL v1 (from base)                 | 33/110 (30.0%)     | 79/120 (65.8%)     | 55/120 (45.8%)     | 47/100 (47.0%)       | 20/100 (20.0%)        |
| Qwen3-8B + SFT+RL v1 (no-think)              | 43/110 (39.1%)     | 73/120 (60.8%)     | **67/120 (55.8%)** | 37/100 (37.0%)       | 19/100 (19.0%)        |
| Qwen3-8B + SFT+RL v1 (thinking)              | **68/110 (61.8%)** | 82/120 (68.3%)     | **79/120 (65.8%)** | 19/100 (19.0%)       | 44/100 (44.0%)        |
| **v2 pipeline (+ ODEbench)**                 |                    |                    |                    |                      |                       |
| Qwen3-8B + SFT v2 (no-think)                 | 37/110 (33.6%)     | 81/120 (67.5%)     | 54/120 (45.0%)     | 48/100 (48.0%)       | 4/100 (4.0%)          |
| Qwen3-8B + RL v2 (from base)                 | 32/110 (29.1%)     | 83/120 (69.2%)     | 62/120 (51.7%)     | 44/100 (44.0%)       | 30/100 (30.0%)        |
| Qwen3-8B + SFT+RL v2 (no-think)              | 36/110 (32.7%)     | **85/120 (70.8%)** | 56/120 (46.7%)     | **52/100 (52.0%)**   | 4/100 (4.0%)          |
| **DPO ablations**                            |                    |                    |                    |                      |                       |
| Qwen3-8B + DPO v1 (β=0.1)                    | 26/110 (23.6%)     | 55/120 (45.8%)     | 60/120 (50.0%)     | 37/100 (37.0%)       | 24/100 (24.0%)        |
| Qwen3-8B + DPO-sftprior (β=0.01)             | 26/110 (23.6%)     | 42/120 (35.0%)     | 42/120 (35.0%)     | 36/100 (36.0%)       | 15/100 (15.0%)        |


The Mamo column reflects the 17-correction audit. Tier-2/3 cells are unaffected.

### Findings

**1. SFT and RL are synergistic, not additive.** SFT v1 alone moves Mamo by $-2.7$ pp (24.5 → 21.8). RL alone from base moves it $+5.5$ pp (24.5 → 30.0). Stacking them gives $+14.6$ pp (24.5 → 39.1). The SFT prior compresses code-format errors (no-output, SyntaxError) from ~45/110 to ~5/110. That format-floor effect gives binary execution-reward RL a signal-rich pool of "almost right" rollouts where within-group advantage has variance to learn from.

**2. Thinking-mode is the single biggest lever, and our fine-tuning hurts in thinking mode on tier-3.** Qwen3-8B base in thinking mode (no fine-tuning) is the strongest 8B configuration we recorded. It hits 60.0% Mamo, 63.3% / 66.7% on tier-2 explicit/modeling, and 38.0% / 57.0% on tier-3 explicit/modeling. The 57/100 on tier-3 modeling is the highest 8B result in the project. SFT+RL v1 thinking only beats thinking-base on T2 explicit ($+5$ pp) and Mamo ($+1.8$ pp). On tier-3 cells the SFT+RL pipeline regresses (T3 explicit 38% → 19%, T3 modeling 57% → 44%). Across all no-thinking variants tier-3 modeling clusters in [0%, 30%], and only RL v2 from base (30%) and the thinking variants escape. When rollouts on hard problems are already mostly correct, the binary reward has nothing to push on except shape, and the policy collapses onto a narrower mode.

![Thinking-base vs. SFT+RL v1 thinking across the staircase](figures/8_thinking_base_vs_sftrl_thinking.png)

*Figure 8. Thinking renderer alone is the strongest 8B configuration on tier-3 modeling (57%). Our SFT+RL pipeline adds value only on T2 explicit (+5pp); on T3 cells it actively hurts.*

**3. ODEbench helps explicit prose, hurts modeling prose, and the SFT prior is the trap.** The v2 SFT pool added 114 ODEbench problems whose prompts embed `dx/dt` explicitly:


| Cell        | SFT v1 | SFT v2 (+ODEbench) | Δ       |
| ----------- | ------ | ------------------ | ------- |
| Mamo        | 21.8%  | 33.6%              | +11.8 ✓ |
| T2 explicit | 33.3%  | 67.5%              | +34.2 ✓ |
| T2 modeling | 34.2%  | 45.0%              | +10.8 ✓ |
| T3 explicit | 38.0%  | 48.0%              | +10.0 ✓ |
| T3 modeling | 14.0%  | 4.0%               | −10.0 ✗ |


SFT v2 became the best 8B variant on every explicit-prose cell. On tier-3 modeling, where the model has to derive an ODE from prose with no equation given, it collapsed below base Qwen3-8B. ODEbench prompts are uniformly shaped ("Consider system X. State variables $x_0$. $dx_0/dt = a - b x_0$. Find $x_0(t=10)$."), and SFT v2 fitted to that shape: extract the equation from the prompt, translate to scipy. On modeling prompts that withhold the equation, the resulting outputs reference a $dx/dt$ that the prose never defined. SFT v2 saturates `painleve_ii` explicit at 20/20 and scores 0/20 on `painleve_ii` modeling, a $-95$ pp single-template collapse.

Running RL on top of SFT v2 with the same expanded data pool does not recover. SFT+RL v2 on tier-3 modeling is also 4/100. Running RL from base on the identical pool sidesteps the trap entirely: RL v2 (no SFT prior) hits 30/100 on tier-3 modeling, the second-best 8B variant. RL with execution reward cannot un-bake an SFT prior that has narrowed the policy distribution onto an out-of-distribution prompt shape.

**4. DPO does not move the needle.** DPO from base ($\beta=0.1$) sits 0.9 pp below base on Mamo (23.6% vs. 24.5%), and DPO from SFT v1 ($\beta=0.01$) lands at SFT v1's level on every cell. Both flavours of off-policy contrastive learning are no-ops compared to on-policy execution-reward RL (RL v1 alone gives $+5.5$ pp on Mamo, SFT+RL v1 gives $+14.6$ pp). DPO from base outperforms DPO-sftprior on every staircase cell, possibly because DPO from base trains on preference pairs sampled from a more diverse policy.

### Per-template tier-3 evidence

The most diagnostic single-template result is `painleve_ii` (potential-only prose forces $y''$ derivation):


| Model                       | painleve_ii explicit | painleve_ii modeling | Δ        |
| --------------------------- | -------------------- | -------------------- | -------- |
| Claude Opus 4.6             | 100%                 | 100%                 | 0        |
| gpt-5.4                     | 100%                 | 100%                 | 0        |
| Qwen3-8B no-thinking (base) | 100%                 | 45%                  | −55      |
| SFT v1 no-think             | 95%                  | 60%                  | −35      |
| SFT+RL v1 no-think          | 100%                 | 95%                  | −5       |
| **SFT v2 no-think**         | 100%                 | **0%**               | **−100** |
| SFT+RL v2 no-think          | 100%                 | 95%                  | −5       |


SFT v2 saturates explicit prose at 20/20 and scores 0/20 on the same physics under modeling prose: same model, same gold, prose only differs. This template is not in any training set in any pipeline.

### Mamo-only ablations

We ran these on Mamo only because re-running each ablation across all four staircase cells would have cost ~30 hours of additional Tinker compute, and the trends are clear from Mamo alone.


| Variant                                 | Group             | Mamo 2nd-order               |
| --------------------------------------- | ----------------- | ---------------------------- |
| RL v1 (no SFT prior)                    | RL hyperparams    | 33/110 (30.0%)               |
| RL v1 + dense reward                    | RL hyperparams    | 32/110 (29.1%)               |
| SFT (25 ex) + RL v1                     | SFT data quantity | 43/110 (39.1%)               |
| SFT (50 ex) + RL v1                     | SFT data quantity | 24/110 (21.8%)               |
| SFT (100 ex) + RL v1                    | SFT data quantity | 28/110 (25.5%)               |
| SFT (189 ex) + RL v1, kl=0.30           | RL hyperparams    | 27/110 (24.5%)               |
| SFT (189 ex) + RL v1, kl=0.90           | RL hyperparams    | 38/110 (34.5%)               |
| SFT+RL v1 seed=0 / 1 / 2                | Seed variance     | 43 / 43 / 36 (39 / 39 / 33%) |
| SFT+RL 1st-order-only (eval: 2nd-order) | Curriculum probe  | 19/110 (17.3%)               |
| SFT+RL 1st-order-only (eval: systems)   | Curriculum probe  | 4/40 (10.0%)                 |
| DPO v1 / DPO-sftprior                   | DPO               | 26 / 26 (23.6 / 23.6%)       |


*Data quantity is non-monotone.* 25 examples nearly matches 189 (39.1% each); 50 drops to 21.8%, 100 to 25.5%, and 189 recovers to 39.1%. Final SFT NLL falls monotonically ($0.214 \to 0.130 \to 0.040 \to 0.015$), but downstream SFT+RL accuracy does not track NLL. The 25-example run keeps generation diverse enough for RL to find correct rollouts; the 50- and 100-example runs collapse it before RL recovers.

*First-order-only curriculum is a strong negative-transfer probe.* Training SFT+RL on first-order Mamo only and evaluating on the held-out second-order split drops accuracy to 17.3% (below base's 24.5%), and on systems to 10.0%. The pipeline absorbed a "one state variable" inductive bias from the training distribution and that bias generalises poorly to higher-order or multi-variable problems.

*Dense reward is a wash.* 30.0% binary vs. 29.1% dense. Most failures are either cleanly correct or fail at the formulation step before execution, so partial credit on the runnable-but-wrong band does not add a meaningful gradient.

The full matrix including the staircase rows is at `analysis/all_runs_matrix.md`.

## Token Economics

Tinker bills three token buckets at two rates: Training and Sampling at $0.400/M, Sampler Prefill at $0.130/M.

| Bucket                                       | Tokens     | Share | Cost       |
| -------------------------------------------- | ---------- | ----- | ---------- |
| Training (SFT epochs + RL gradient steps)    | 44.08M     | 44.2% | $17.63     |
| Sampler Prefill (RL rollouts + eval prompts) | 31.09M     | 31.2% | $4.04      |
| Sampling (RL rollouts + eval output)         | 24.47M     | 24.6% | $9.78      |
| **Grand total Tinker**                       | **99.64M** | 100%  | **$31.45** |

Single-rate fallback: $0.316/M. Per-model split: Qwen3-8B is $31.35 / 99.19M, Llama-3.1-8B-Instruct is $0.10 / 0.45M (one staircase eval pass). Spending concentrates on 2026-04-29 ($22.68 / 71M tokens) when the staircase + ablation evals ran in parallel. The other 7 active days each contributed under $6. Frontier API spend (Claude Opus 4.6, gpt-5.4) is separately metered and not included.

Inference cost ($13.82 prefill + sampling combined) is dominated by thinking-mode runs at the $0.40/M sampling rate. SFT+RL v1 thinking alone produces long generations across 30 RL iterations and the 5-cell staircase eval at 16K max-tokens, accounting for the bulk of the sampling bucket. The cheapest training-eval cycle is SFT v2: roughly $0.73 to train plus a small share of the matrix-wide eval pass on 04-29, so under $1.50 to add a fully-evaluated row to the matrix end-to-end.

Per-pipeline training cost (training-bucket only, from `metrics.jsonl`):

| Pipeline | Training tokens | Steps | ≈ Cost |
|---|---:|---:|---:|
| SFT v1 (no-think) | 1.10M | 99 | $0.44 |
| SFT v1 (thinking) | 5.53M | 90 | $2.21 |
| SFT v2 | 1.82M | 162 | $0.73 |
| RL v1 / RL dense / RL v2 (each) | ~1.55M | 30 | ~$0.62 |
| SFT+RL v1 (no-think) | 1.36M | 30 | $0.54 |
| SFT+RL v1 (thinking) | 7.31M | 30 | $2.92 |
| SFT+RL v2 | 1.37M | 30 | $0.55 |
| Ablation sweep (8 runs: kl, data-size, seeds, 1st-order-only) | ~9M | 240 | ~$3.60 |

## Conclusions

The explicit-vs-modeling ablation is a clean method for separating "the model can solve this once it knows the equation" from "the model can formulate the equation". Both are real skills. Small open-weights models lose ground primarily on the second.

SFT-then-RL on the no-thinking renderer transfers from first-order/system Mamo to the held-out second-order split (Mamo 24.5% → 39.1%, tier-2 explicit 34.2% → 60.8%), even though the eval problems are structurally distinct from the training pool. The win comes from the interaction between the two stages; neither alone moves the needle. In thinking mode the same recipe lands SFT+RL v1 at 61.8% Mamo and 65.8% tier-2 modeling, but only the Mamo and T2-explicit gains are real — on tier-3 the pipeline underperforms thinking-base alone. We pitched SFT+RL v1 thinking as the headline at the slide stage; after the full eval, the thinking renderer is the lever and fine-tuning redistributes its wins.

ODEbench augmentation was an unexpected negative-transfer result. We hypothesised that 114 named real-world systems would teach the prose-to-derive-ODE skill. They taught translation instead. ODEbench's uniformly-shaped prompts trained the model to expect the equation and translate it, suppressing the derivation behavior the base model already had. SFT v2 became the strongest 8B on every explicit cell and the worst on every modeling cell. Adding RL on top does not recover; the SFT prior persists. The fix is either to curate training data whose prompt format matches the eval format, or to skip SFT entirely and train RL from base on the same data pool. We did the latter and it produced the second-best 8B tier-3-modeling result (RL v2 = 30/100).

Some failure modes do not yield to more execution-reward RL. On `constrained_pendulum_dae`, gpt-5.4 fails at 35–40% under both prose styles, Claude Opus 4.6 solves it at 85–95%, and every 8B variant we trained sits at 0%. Solver-selection failures (RK45 silently producing garbage on a stiff system) are fixable by RL because correct rollouts exist in the policy distribution. Recognising that an index-3 DAE needs either reformulation or a specialised solver is not in the 8B base policy, and execution reward alone cannot put it there.

### Unplanned detours

The Mamo benchmark had labeling errors. We caught this because cross-model failure analysis flagged a consistent cluster that all three frontier models got wrong simultaneously. Auditing cost roughly two days, and post-audit every model in the matrix moves up. The van der Pol prose rewrite was a similar detour. The original modeling prose used a case-split on $|x|<1$ vs. $|x|>1$ that gpt-5.4 occasionally read as a piecewise harmonic oscillator, dropping the nonlinear term. A one-line rewrite eliminated an 8 pp artificial gap on that template. Two rules of thumb. If multiple frontier models fail the same problem, check the gold. If only one model shows a large prose-style gap on a single template, re-read the prose.

### If we had 10× compute

Distil thinking-mode chain-of-thought from a larger model (Claude Opus 4.6 with extended thinking, or gpt-5.4 with reasoning summaries) into the Qwen3-8B-thinking SFT pool. The current `sft-thinking-v1` distillation is self-distillation from Qwen3-8B-thinking's own correct rollouts (170 of ~1000 sampled). A larger teacher's reasoning chains would put problem types currently outside Qwen3's correct-rollout distribution into the SFT corpus, especially on tier-3 templates where Claude is at 95%+ and Qwen-thinking is at 0–20%.

### If we had 1000× compute

Joint training across (ODE, LP, MILP) on the same multi-tier explicit/modeling split. The modeling-tax phenomenon almost certainly generalises — sign-convention errors, dropped unit conversions, and template-format dependence are not ODE-specific. A held-out DAE-or-equivalent tier in each domain (in the direction of `constrained_pendulum_dae`) directly measures derivation-vs-method-selection failures. The 1000× envelope would also enable seed sweeps on every cell and a step-level reward (e.g. unit-correctness via Pint, or formulation-correctness via a CAS pass) on top of the binary execution reward.

## Repo layout

```
data/             ODE templates, ODEbench / SciBench JSONL, v2 RL pool
harness/          run_mamo_ode.py — execution scorer
sft/ rl/ dpo/     LoRA training entry points (checkpoints + data gitignored, regenerable)
eval/             per-cell driver scripts (tier × prose × model)
analysis/         audit script, regrade script, runs-matrix builder, figures script
figures/          README figures
Mamo/             upstream Mamo benchmark with original gold preserved
```

Run outputs (`results/`) and training artifacts (`sft/checkpoints/`, etc.) are gitignored — regenerate via the entry points above.

## AI Usage

This project was built with support from Claude Code (Opus 4.6/4.7). Claude wrote the 18 ODE templates including gold-computation pipelines and the `_render_explicit` / `_render_modeling` prose pairs, the harness, the eval scripts, the analysis scripts and chart generator, and the SFT/RL/DPO training entry points. Claude was most useful for generating complete working implementations of well-scoped tasks and for debugging via traceback. The prose-style ablation as a benchmark instrument originated from a Claude design proposal, and when the SFT v2 modeling collapse landed Claude proposed the RL-from-base-on-same-data control that disambiguated "ODEbench is the problem" from "any SFT prior is the problem".

The training pipeline needed careful review. An adversarial Codex pass during the project flagged two concrete bugs — a stale `all.jsonl` mixing train and eval splits, and a Mamo-split-mismatch where the SFT data loader was pulling from the wrong subset — both of which would have silently corrupted results. The Mamo label audit was a Claude-assisted cross-model failure analysis. Claude revealed the consensus-failure cluster, and the physics judgment on whether a specific gold was wrong was entirely human. The most important calibration was learning which tasks to hand off entirely (template generation, chart code, eval scaffolding) and which required close human review (training pipeline correctness, benchmark label validity, physics sign conventions, experimental design choices like the v2 data composition).