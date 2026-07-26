# RL for Qwen3-8B on Mamo ODE

LoRA reinforcement learning of `Qwen/Qwen3-8B` on Tinker with **executable reward**: a generated solution scores 1 if its code runs and the printed numeric answer is within tolerance of Mamo's ground truth, 0 otherwise. A small format penalty (`format_coef=0.1`, inherited from `ProblemEnv`) discourages outputs without a python code fence.

Holds out `second_order_equation` entirely — same as SFT — so the harness baselines stay an apples-to-apples comparison.

## Why RL after SFT v1 mostly stalled

SFT v1 fit 189 gpt-5.4-correct completions to NLL 0.015 but only added +0.9pp accuracy on the held-out second-order split (19.1% → 20.0%). The training signal was teaching surface form, not the part that's actually broken (turning a problem statement into the right IVP). RL with executable reward sidesteps that:

- **No labels needed.** Reward comes from running the code; we don't need a reference completion that "shows the right reasoning."
- **The reward landscape is the actual eval.** When the model writes code that prints the right number, it gets credit, regardless of how it got there.
- **Generalisation comes for free if it comes at all.** We never train on second-order, but if executable-reward RL improves general second-order *capability* (vs. surface mimicry), it should transfer.

## Two configurations

1. **`qwen3-8b-rl-v1`** — RL from the Qwen3-8B base checkpoint.
2. **`qwen3-8b-sft-rl-v1`** — RL initialized from the SFT v1 sampler. Same RL loop, just `load_checkpoint_path=tinker://<sft-run-id>/weights/final`.

The split tests whether SFT distillation + RL composes (initial behavior is closer to gpt-5.4's code style → easier for RL to make incremental improvements) or whether SFT just bakes in surface patterns that RL has to undo.

## Layout

```
rl/
  README.md
  ode_env.py          OdeEnv (ProblemEnv subclass) + OdeDataset + OdeDatasetBuilder
  train.py            tinker_cookbook.rl.train blueprint
  checkpoints/
    qwen3-8b-rl-v1/         metrics.jsonl, checkpoints.jsonl, config.json
    qwen3-8b-sft-rl-v1/     same, but starting from SFT v1 weights
```

`OdeEnv.check_answer` writes the model's code to a temp file and runs it via `subprocess.run` with a 30s timeout — same scoring as the harness (`is_correct_numeric`, 1% tolerance, last-line numeric parse).

`OdeDatasetBuilder` parameters (overridable via env vars in `train.py`):

| Env var | Default | Purpose |
|---|---|---|
| `HOLDOUT_TYPES` | `second_order_equation` | comma-joined Mamo Types to hold out (item 5 uses `second_order_equation,system_equation`) |
| `DENSE_REWARD` | `0` | `1` gives 0.3 partial credit for executable-but-wrong (item 4) |
| `FORMAT_COEF` | `0.1` | format penalty coefficient |
| `RL_SEED` | `0` | dataset shuffle seed (item 2 sweeps this) |
| `RENDERER_NAME` | `qwen3_disable_thinking` | pass `qwen3` to enable thinking mode |
| `NUM_EPOCHS` | `1` | dataset cycles through batches; combine with `max_steps=N*30` for N epochs |
| `KL_REF_BASE_MODEL` | unset | enable KL anchor (item 6) by setting both this and `KL_REF_CHECKPOINT` |
| `KL_REF_CHECKPOINT` | unset | sampler-weights path (`sampler_weights/final`, not `weights/final`) |

## Configuration (defaults in `train.py`)

| Setting | Value | Note |
|---|---|---|
| Base model | `Qwen/Qwen3-8B` | matches harness baselines |
| Renderer | `qwen3_disable_thinking` | same regime as the no-thinking baseline + SFT v1 |
| LoRA rank | 32 | |
| Batch (problems) | 8 | unique problems per iter |
| Group size | 8 | rollouts per problem (advantage centering across the group) |
| Loss | `importance_sampling` | cookbook RL default |
| Learning rate | 4e-5 | cookbook RL default |
| Max generation tokens | 2048 | code completions are usually <1k |
| `save_every` | 10 iters | |
| `eval_every` | 0 | eval happens externally via the harness |

## Running

```bash
# Base RL
.venv/bin/python rl/train.py max_steps=30

# SFT + RL: warm-start from SFT v1 weights
.venv/bin/python rl/train.py max_steps=30 \
    log_path=$(pwd)/rl/checkpoints/qwen3-8b-sft-rl-v1 \
    load_checkpoint_path="tinker://<SFT_RUN_ID>:train:0/weights/final"

# Item 2: seed variance
RL_SEED=1 .venv/bin/python rl/train.py max_steps=30 \
    log_path=$(pwd)/rl/checkpoints/qwen3-8b-sft-rl-seed1 \
    load_checkpoint_path="tinker://<SFT_RUN_ID>:train:0/weights/final"

# Item 4: dense reward, RL from base
DENSE_REWARD=1 .venv/bin/python rl/train.py max_steps=30 \
    log_path=$(pwd)/rl/checkpoints/qwen3-8b-rl-dense

# Item 5: hold out two types, RL on top of first-order-only SFT
HOLDOUT_TYPES=second_order_equation,system_equation \
.venv/bin/python rl/train.py max_steps=30 \
    log_path=$(pwd)/rl/checkpoints/qwen3-8b-sft-rl-first-order-only \
    load_checkpoint_path="tinker://<FOO_SFT_RUN_ID>:train:0/weights/final"

# Item 6: 90 iterations with KL anchor against SFT v1 sampler weights
NUM_EPOCHS=3 \
KL_REF_BASE_MODEL=Qwen/Qwen3-8B \
KL_REF_CHECKPOINT=tinker://<SFT_RUN_ID>:train:0/sampler_weights/final \
.venv/bin/python rl/train.py max_steps=90 kl_penalty_coef=0.01 \
    log_path=$(pwd)/rl/checkpoints/qwen3-8b-sft-rl-90kl-v2 \
    load_checkpoint_path="tinker://<SFT_RUN_ID>:train:0/weights/final"
```

Note `load_checkpoint_path` takes the **training weights path** (`weights/final`), but `KL_REF_CHECKPOINT` takes the **sampler weights path** (`sampler_weights/final`). The cookbook validates this and will 400 if you mix them up.

## Eval

After training, point the harness at the new sampler:

```bash
.venv/bin/python harness/run_mamo_ode.py --provider tinker \
    --model "tinker://<RL_RUN_ID>:train:0/sampler_weights/final" \
    --base-model Qwen/Qwen3-8B \
    --num 200 --type second_order_equation \
    --results-dir results/ode_tinker_qwen3-8b-rl-v1
```

## What we'll be watching

- **`env/all/correct`** — mean reward per iteration. Should trend up if RL is doing anything useful.
- **`env/first_order_equation/correct` vs `env/system_equation/correct`** — different problem types might learn at different rates.
- **`optim/kl_sample_train_v1`** — should stay below ~0.01. Higher means the policy is drifting fast and the importance-sampling loss is getting noisy.
- **`optim/entropy`** — collapse here means the model is converging to a deterministic (often bad) local optimum.
- **Held-out second-order accuracy** — the only number that actually matters. Eval via the harness after the run finishes.

## Results — RL v1 and SFT+RL v1 (2026-04-24)

Both ran 30 iterations (one full pass over the 236-problem train set at batch 8) on the same hyperparameters. Eval is the held-out second_order_equation split (110 problems) through the harness, with the existing baselines for comparison.

| | Accuracy | Executable | Δ over base |
|---|---|---|---|
| Qwen3-8B base (no-thinking) | 19.1% | 75.5% | — |
| Qwen3-8B SFT v1 | 20.0% | 80.0% | +0.9 |
| Qwen3-8B RL v1 (from base) | 20.0% | 76.4% | +0.9 |
| **Qwen3-8B SFT+RL v1** | **32.7%** | **95.5%** | **+13.6** |
| Qwen3-8B thinking (baseline) | 48.2% | 92.7% | +29.1 |
| gpt-5.4 (frontier) | 49.1% | 96.4% | +30.0 |
| **Claude Opus 4.6 (frontier)** | **56.4%** | — | +37.3 |

The "1+1=13" effect. SFT alone and RL alone each move the held-out score by ~+1pp. Stacking them adds ~+13pp. Two ways to read this:

1. **SFT clears the format floor; RL works on real mistakes.** Per the training metrics, base Qwen3-8B no-thinking is correct on ~48% of training rollouts at step 0; SFT v1 starts at ~95%. When 5% of rollouts are wrong instead of 50%, the advantage signal in those rollouts has much higher quality — RL can focus its gradient on actual modeling errors instead of arbitrary surface mistakes.
2. **Executable reward needs a strong prior to be a useful signal.** A binary "did the script run + match ground truth" reward is sparse; on a base model producing messy outputs, most rollouts in a group fail and the within-group advantage is mostly noise. SFT compresses the policy into "almost right" so the rollout group has informative variance.

The follow-up ablations below were designed to distinguish reading 1 from reading 2.

## Item 2 — Seed variance on SFT+RL (2026-04-28)

Re-ran the SFT+RL v1 recipe with `RL_SEED=1` and `RL_SEED=2`. Same SFT v1 weights, same hyperparameters, only the dataset shuffle order changes.

| Seed | Accuracy |
|---|---|
| 0 (v1) | 32.7% |
| 1 | 32.7% |
| 2 | 30.0% |
| **mean ± std** | **31.8 ± 1.5pp** |

The +13pp jump reproduces. The "1+1=13" headline isn't a single-seed artifact.

Sampler checkpoints:
- seed 1: `tinker://02f953b7-0ca3-5f8f-a022-03ff77f0ecf9:train:0/sampler_weights/final`
- seed 2: `tinker://cb1f8f35-83b6-53ad-b6f7-a39b44c025ec:train:0/sampler_weights/final`

## Item 3 — SFT data quantity ablation (2026-04-28)

Subsample the SFT corpus deterministically (seed=0) to N examples and run the full SFT+RL pipeline at each. Tests whether the SFT prior really only needs to clear a format floor, or whether more distillation helps RL generalize.

| SFT examples | Final SFT NLL | SFT+RL accuracy |
|---|---|---|
| 25 | 0.214 | **33.6%** |
| 50 | 0.130 | 19.1% |
| 100 | 0.040 | 20.0% |
| 189 (v1, mean of 3 seeds) | 0.015 | 31.8 ± 1.5 |

Striking and non-monotonic. **25 examples are enough** to get the +13pp jump (33.6%, matching v1 within seed noise) — strong evidence for the format-floor reading. But the 50 and 100 datapoints land near baseline. Two readings:

1. **Run-to-run variance is larger than the seed1/seed2 measurement implied.** With one seed each at 50/100, we may have just hit the bad tail. The 25- and 189-point SFTs both work; the middle two might not be intrinsically broken.
2. **Memorization tradeoff.** The SFT@100 model memorized to NLL 0.04 — close to v1's 0.015. The SFT@25 model only got to 0.21 (under-fit). Maybe an under-fit SFT prior leaves more room for RL to push the policy in useful directions, while a tight SFT prior + RL just oscillates around the SFT manifold.

Either reading suggests the v1 picture ("more SFT is better") is not the full story. The minimum useful SFT corpus is much smaller than 189.

Sampler checkpoints:
- SFT @ 25 → SFT+RL: `tinker://7f1ade75-912d-5e71-bfb2-8dd034e6d7ab:train:0/sampler_weights/final`
- SFT @ 50 → SFT+RL: `tinker://6e98f637-3913-5983-8c90-1e57301e6bb2:train:0/sampler_weights/final`
- SFT @ 100 → SFT+RL: `tinker://06d7b2a6-2702-5bce-93a3-96c5a07d0f91:train:0/sampler_weights/final`

## Item 4 — Dense reward, RL from base (2026-04-28)

Replace binary correctness with a denser signal: 0.0 if not executable, 0.3 if executable but wrong, 1.0 if executable and correct. Same run-from-base recipe as RL v1, just with `DENSE_REWARD=1`.

| | Accuracy |
|---|---|
| RL v1 from base (binary reward) | 20.0% |
| **RL from base + dense reward** | **22.7%** |
| SFT+RL v1 (mean) | 31.8% |

A +2.7pp improvement over binary RL. The dense reward gives the policy a signal whenever the script runs at all, not only when it gets the exact right number — that's enough to push the model from base toward "produces executable code with reasonable structure," which closes a small fraction of the SFT+RL gain *without any SFT distillation at all*.

This is a partial refutation of reading 2 ("RL needs a strong prior to be useful"): even from a messy base model, you can extract some gradient signal if you make the reward less sparse. But it doesn't fully replace the SFT prior — SFT+RL still beats dense-from-base by ~9pp. So the SFT prior is doing something beyond format compliance, just less than the v1 number suggested.

Sampler checkpoint: `tinker://17433aa3-13d8-5fcc-8262-a1407469c906:train:0/sampler_weights/final`

## Item 5 — Generalization probe: hold out two types (2026-04-28)

Train SFT+RL on `first_order_equation` only, holding out **both** `second_order_equation` AND `system_equation`. Eval on each held-out type to test whether SFT+RL learns a generic "ODE-coding" capability or a type-specific pattern.

| | Accuracy |
|---|---|
| Base Qwen3-8B (no-thinking), second_order | 19.1% |
| **First-order-only SFT+RL → second_order** | **14.5%** |
| Base Qwen3-8B (no-thinking), system_equation | 20.0% |
| **First-order-only SFT+RL → system_equation** | **10.0%** |

**Negative transfer on both held-out splits.** Training on first-order alone hurts performance on the other types — by 4-10pp. The model overfits to first-order patterns (single state variable, simple solver call structure) and loses capability on the structurally different splits.

Compare to SFT+RL v1 (which trained on first_order + system_equation): it gets 32.7% on the held-out second_order. So **system_equation training data was essential** for getting v1's second_order generalization. The "good ODE coder" hypothesis is false: SFT+RL doesn't learn a generic skill, it learns the union of the patterns its training set covers.

Eval set sizes: second_order has 110 problems; system_equation has 40 (so the system_equation numbers carry wider CIs).

Sampler checkpoint: `tinker://9eeaa08e-4fd5-535f-8917-2c853395af49:train:0/sampler_weights/final`

## Item 6 — Long RL + KL anchor (2026-04-28)

Two configurations, both starting from SFT v1 weights with `kl_penalty_coef=0.01` against the SFT v1 sampler:

| | Iterations | Accuracy |
|---|---|---|
| 30-iter SFT+RL + KL anchor | 30 (1 epoch) | 20.0% |
| **90-iter SFT+RL + KL anchor** | 90 (3 epochs) | **30.9%** |
| SFT+RL v1 (no KL) | 30 (1 epoch) | 32.7% |

The KL anchor is *hurting*, not helping. The 30-iter run with KL drops all the way back to SFT-v1 alone (20.0%) — the anchor was strong enough to undo most of the RL gradient in one epoch. Three epochs eventually claw most of it back (30.9%, within seed noise of the no-KL v1) but never beat it.

Reading: the SFT v1 weights aren't a useful reference policy in this regime. The whole point of RL on top of SFT is to *move away* from the SFT prior on the cases SFT got wrong; anchoring to SFT regularizes the gradient toward staying put. `kl_penalty_coef=0.01` is too high here. A useful anchor would either be the base model (so RL is free to drift away from SFT but not the original capability) or much smaller (`kl_penalty_coef ≤ 0.001`).

Sampler checkpoints:
- 30-iter + KL: `tinker://522d3209-5705-58b8-811b-6c893d4f53fe:train:0/sampler_weights/final`
- 90-iter + KL (`-v2` log dir): `tinker://d7bbb918-2a6a-5315-bf04-4d32519473e4:train:0/sampler_weights/final`

The 90-iter run also implicitly tests "does longer RL training help?" — the answer is no, at this dataset size the policy is converged at 30 iters.

## Item 7 — Qualitative failure analysis (2026-04-28)

Two illustrative second_order problems, picked from the cross-model outcome map.

**Problem 178 — LRC circuit (SFT+RL is the unique fine-tune winner).** All Qwen variants except SFT+RL fail in distinct ways:

| Variant | Output | Failure mode |
|---|---|---|
| base Qwen3-8B | (syntax error) | wrote `di dt = ...` — invalid Python identifier |
| RL v1 (from base) | (syntax error) | same `di dt` mistake — RL alone didn't fix surface form |
| SFT v1 | -5.68 | code runs but ODE is `dI/dt = (E/R) - (1/C)*q - (R/L)*i` — wrong coefficient placement |
| **SFT+RL v1** | **4.76** ✓ | wrote `d²q/dt² = (E/L) - (R/L)*i - (1/(L*C))*q` — canonical form, including a comment with the equation |
| gpt-5.4 | 4.76 ✓ | similar canonical formulation |

This is the "1+1=13" mechanism in one problem: SFT cleared the syntax error, RL on top fixed the modeling. Either alone is insufficient.

**Problem 218 — RLC circuit with implicit inductance (frontier-only solve).** Problem statement embeds the inductance L=6.112 as "voltage drop across the inductor proportional to 6.112 times the rate of change of current." Qwen-thinking and gpt-5.4 parse this correctly; SFT+RL v1 misreads it as L=1 and treats 6.112 as an unused parameter, getting `0.000653` instead of `0.042`. The frontier solve depends on parsing dense English physics into the right coefficient assignment — exactly what an explicit reasoning step (thinking mode) lets the model double-check before coding.

This is the kind of remaining gap that direct-code SFT+RL can't close. The follow-up direction is thinking-mode SFT+RL.

## Cost / wall time

| Run | Wall time | Per-iter |
|---|---|---|
| RL v1 (from base) | ~50 min | ~100s |
| SFT+RL v1 (30 iter, no KL) | ~85 min | ~170s |
| SFT+RL seed 1 / seed 2 | ~75 min each | ~150s |
| RL from base + dense | ~50 min | ~100s |
| SFT+RL @25 / @50 / @100 | ~75 min each | ~150s |
| First-order-only SFT+RL | ~75 min | ~150s |
| 30-iter SFT+RL + KL | ~75 min | ~150s |
| 90-iter SFT+RL + KL (cycling dataset) | ~3.5 hr | ~140s |

Per-run token cost is ~$1-3 for 30-iter runs and ~$5 for the 90-iter run. Total Tinker spend across all 11 RL runs in this section is approximately $20-25.

## What we'd try next

- **Thinking-mode SFT+RL.** The remaining 16-pp gap to the no-thinking → thinking gap (and 25pp to Claude Opus 4.6) is consistent with what problem 218 above shows: the model needs an explicit reasoning step to parse complex problem statements. Data prep is in `sft/data/train_thinking.jsonl` (169 sampled-and-filtered Qwen3-8B-thinking rollouts). RL training would need `max_tokens=8192` to avoid mid-thought truncation (P95 of correct teacher rollouts is 6676 tokens).
- **Item 3 with multiple seeds.** The non-monotonic SFT-quantity result (25 ✓, 50 ✗, 100 ✗, 189 ✓) needs ≥3 seeds at each size before the curve is interpretable. ~$9 of additional Tinker spend.
- **Smaller KL coefficient.** Item 6 used `kl_penalty_coef=0.01` and saw the anchor dominate the gradient. Worth trying `0.001` or anchoring to the base model rather than SFT v1.
- **Increase `group_size`.** 8 rollouts per problem is on the noisy side for a binary reward. 16-32 would tighten advantage estimates at the cost of proportional Tinker spend.
