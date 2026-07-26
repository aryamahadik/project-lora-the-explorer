# DPO for Qwen3-8B on Mamo ODE

Direct Preference Optimization on `Qwen/Qwen3-8B`, using preference pairs constructed from the model's own rollouts: chosen = a sample that ran and produced the right answer, rejected = a sample on the same prompt that didn't. Same task, same scoring function, same training pool as the RL runs in `rl/README.md`.

The proposal feedback specifically suggested DPO ("RL plan… is well-suited to this task — would encourage trying it"). The cookbook supports DPO via `tinker_cookbook.preference.train_dpo`, so this experiment is a head-to-head with RL-from-base under matched data conditions: same correctness signal, same start (Qwen3-8B base), different update rule (off-policy preference loss vs on-policy importance-sampling RL).

## How the data is built

`prepare_data.py` for each training problem:

1. Sample `Qwen3-8B` (no-thinking renderer) `N=4` times at temperature 1.0.
2. Score each rollout with the harness execution scorer (subprocess execute, 1% numeric tolerance).
3. If the problem has at least one correct AND at least one incorrect rollout, emit every (correct, wrong) pair as a `LabeledComparison` with `label="A"` (chosen = correct).
4. Skip problems where all rollouts agree (no preference signal).

Output goes to `dpo/data/train.jsonl` in the cookbook's `ComparisonBuilderFromJsonl` format:

```json
{
  "comparison": {
    "prompt_conversation": [{"role": "user", "content": "..."}],
    "completion_A": [{"role": "assistant", "content": "<correct rollout>"}],
    "completion_B": [{"role": "assistant", "content": "<wrong rollout>"}]
  },
  "label": "A",
  "metadata": {"id": 42, "type": "first_order_equation"}
}
```

Yields about 400 pairs from 120 mixed-outcome problems (out of 236 in the training pool — the rest are all-correct or all-wrong at temperature 1).

## Layout

```
dpo/
  README.md
  prepare_data.py     sample base Qwen3-8B 4× per problem, score, emit (correct, wrong) pairs
  train.py            tinker_cookbook.preference.train_dpo blueprint
  data/
    train.jsonl       400 LabeledComparisons from 120 mixed-outcome training problems
  checkpoints/
    qwen3-8b-dpo-v1/  metrics.jsonl, checkpoints.jsonl
```

## Configuration (defaults in `train.py`)

| Setting | Value | Note |
|---|---|---|
| Base model | `Qwen/Qwen3-8B` | matches RL-from-base for direct comparison |
| Renderer | `qwen3_disable_thinking` | same regime as RL v1 |
| LoRA rank | 32 | matches RL v1 |
| Batch size | 16 | preference pairs |
| `dpo_beta` | 0.1 | cookbook default; KL penalty against the reference policy |
| Learning rate | 1e-5 | cookbook DPO default; ~5× lower than RL |
| LR schedule | linear | |
| Max length | 4096 | covers prompt + ~2× rollout |
| `save_every` | 50 steps | one mid-run sampler |

## Running

```bash
# 1. Build preference pairs (~$0.50, 10–15 min on Tinker; sequential per-problem inference)
.venv/bin/python dpo/prepare_data.py --num-samples 4 --out dpo/data/train.jsonl

# 2. Train (defaults above; outputs to dpo/checkpoints/qwen3-8b-dpo-v1/)
.venv/bin/python dpo/train.py max_steps=50

# Override anything via chz blueprint CLI
.venv/bin/python dpo/train.py max_steps=100 dpo_beta=0.05 learning_rate=5e-6
```

The runner expects `TINKER_API_KEY` in `.env` at the repo root (already loaded via `python-dotenv`).

## Eval

```bash
.venv/bin/python harness/run_mamo_ode.py --provider tinker \
    --model "tinker://<DPO_RUN_ID>:train:0/sampler_weights/final" \
    --base-model Qwen/Qwen3-8B \
    --num 200 --type second_order_equation \
    --results-dir results/ode_tinker_qwen3-8b-dpo-v1
```

## Results — DPO v1 (2026-04-29)

| | Accuracy on second_order |
|---|---|
| Base Qwen3-8B (no-thinking) | 19.1% |
| **DPO v1 from base** | **18.2%** |
| RL v1 from base (binary, on-policy) | 20.0% |
| RL from base + dense reward (on-policy) | 22.7% |
| SFT+RL v1 (mean of 3 seeds) | 31.8% |

DPO didn't beat the base. The training loss decreased and `chosen_reward - rejected_reward` (margin) increased as expected, but on the held-out second_order split the policy ended up essentially unchanged from base.

Why DPO underperforms on-policy RL with the same correctness signal:

1. **Off-policy data quality.** Pairs are sampled from base Qwen3-8B at temperature 1. A "correct" rollout in this set isn't necessarily a *good* rollout — it's a lucky one. The DPO loss can't distinguish "lucky correct" from "robustly correct"; it just pushes the policy toward whatever the chosen completions look like. RL with on-policy rollouts re-samples the policy at each iteration, so good rollouts are weighted by *current* policy probability — a stronger signal.
2. **`beta=0.1` may be too high without an SFT prior.** The DPO KL penalty against the reference (initial) policy keeps the policy close to base. Combined with `lr=1e-5` (cookbook default) and only 400 pairs, the policy doesn't move enough to clear the format-floor problem that even RL with binary reward has.
3. **No format gradient.** The on-policy RL variants implicitly learn format compliance because format failures get reward 0 and feed gradient. DPO trains on already-formatted (chosen) and already-incorrect (rejected) responses — both came from the same base model and likely have similar format quality, so the loss pushes content but not format.

Sampler checkpoint: `tinker://bc3dacdb-a570-5ff1-a649-d96e8f9673cf:train:0/sampler_weights/final`

## What we'd try next

- **DPO on top of SFT v1** instead of from base. The cookbook's `load_checkpoint_path` lets us start from SFT v1 weights. The reference policy then becomes "almost-right SFT v1," which is a much better starting point for the off-policy contrastive loss. Predicted: closer to SFT+RL v1's 32.7%, possibly competitive.
- **Lower `dpo_beta`** (0.01 or 0.05). The reference-policy KL penalty is currently dominating; relaxing it might let the policy actually move.
- **Mix in pairs from SFT v1's outputs.** Sample SFT v1 multiple times; SFT v1 gets ~95% of training problems right, so pairs come from the few problems where SFT still makes mistakes — which are also the ones where RL gets gradient. Predicted: better than DPO from base, since pairs are higher-quality.
- **Re-run RL from base + dense reward with multiple seeds** to tighten the comparison. The 22.7% number for dense-RL is one seed.
