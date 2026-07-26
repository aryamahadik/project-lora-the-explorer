# SFT for Qwen3-8B on Mamo ODE

LoRA supervised fine-tuning of `Qwen/Qwen3-8B` on Tinker. Training data is gpt-5.4's correct zero-shot Mamo ODE generations from `results/ode_openai_gpt-5-4/`, restricted to `first_order_equation` and `system_equation`. The `second_order_equation` split is held out entirely so we can compare against the baselines in `harness/README.md`.

## Why this setup

The harness baselines on the `second_order_equation` split (110 problems) put open-weights 8B models here:

| Model | Accuracy |
|---|---|
| gpt-5.4 (frontier reference) | 49.1% |
| Qwen3-8B (thinking) | 48.2% |
| Qwen3-8B (no-thinking) | 19.1% |
| Llama-3.1-8B-Instruct | 4.5% |

Qwen3-8B in non-thinking mode is the cheapest serving regime but loses 29 points to its own thinking mode. SFT v1 distills gpt-5.4's correct direct-code completions into Qwen3-8B in non-thinking mode, asking: how much of that 29-point gap can we close without a reasoning trace?

## Layout

```
sft/
  README.md
  prepare_data.py            build train.jsonl from Mamo questions + gpt-5.4 correct code
  prepare_data_thinking.py   sample-and-filter Qwen3-8B-thinking on training problems
  train.py                   tinker_cookbook blueprint for LoRA SFT on Qwen3-8B
  data/
    train.jsonl              189 (prompt, code) pairs — 161 first_order + 28 system
    train_25/50/100.jsonl    deterministic subsamples for the data-quantity ablation
    train_first_order_only.jsonl  161 first-order pairs (item 5 generalization probe)
    train_thinking.jsonl     169 thinking-mode SFT examples (sampled-and-filtered Qwen3-8B-thinking)
  checkpoints/               per-run log dirs (metrics.jsonl, checkpoints.jsonl, config.json)
```

`prepare_data.py` accepts `--num-examples N` (deterministic seed-shuffled subsample) and `--holdout-types A,B,...` (comma-separated Mamo Types to exclude). The training pipeline reads `TRAIN_DATA`, `LOG_DIR`, `RENDERER_NAME`, `SFT_NUM_EPOCHS`, and `SFT_MAX_LENGTH` from env vars so each ablation run can point at its own data without forking `train.py`.

## Configuration (defaults in `train.py`)

| Setting | Value | Note |
|---|---|---|
| Base model | `Qwen/Qwen3-8B` | matches the harness baselines |
| Renderer | `qwen3_disable_thinking` | training data is direct code; no `<think>` traces |
| Train-on-what | `ALL_ASSISTANT_MESSAGES` | only one assistant turn per example anyway |
| LoRA rank | 32 | Tinker docs default; cheap to bump later |
| Batch size | 16 | small dataset (189 ex), so smaller batch → more steps |
| Epochs | 9 | ~108 steps total, hits the docs' "≥100 steps" guideline |
| Learning rate | 2e-4 | from the cookbook's `sl_basic.py` recipe |
| LR schedule | cosine | |
| Max length | 4096 | prompt is ~700 tokens, code completions usually <1k |
| `save_every` | 25 steps | one mid-run sampler snapshot per ~2 epochs |

## Running

```bash
# 1. Build training data (idempotent; rerun if results/ode_openai_gpt-5-4/ updates)
.venv/bin/python sft/prepare_data.py

# 2. Train (defaults above, output to sft/checkpoints/qwen3-8b-sft-v1/)
.venv/bin/python sft/train.py

# 3. Override anything via chz blueprint CLI
.venv/bin/python sft/train.py num_epochs=15 learning_rate=1e-4 lora_rank=64
.venv/bin/python sft/train.py log_path=$(pwd)/sft/checkpoints/qwen3-8b-sft-v2

# Data-quantity ablation (item 3 — pair each with an RL run on top)
.venv/bin/python sft/prepare_data.py --out sft/data/train_25.jsonl --num-examples 25
TRAIN_DATA=$(pwd)/sft/data/train_25.jsonl \
LOG_DIR=$(pwd)/sft/checkpoints/qwen3-8b-sft-25 \
.venv/bin/python sft/train.py

# Generalization probe (item 5 — hold out two types)
.venv/bin/python sft/prepare_data.py --out sft/data/train_first_order_only.jsonl \
    --holdout-types second_order_equation,system_equation
TRAIN_DATA=$(pwd)/sft/data/train_first_order_only.jsonl \
LOG_DIR=$(pwd)/sft/checkpoints/qwen3-8b-sft-first-order-only \
.venv/bin/python sft/train.py

# Thinking-mode SFT data (slow; ~3 hr of Qwen3-8B thinking-mode inference)
.venv/bin/python sft/prepare_data_thinking.py --out sft/data/train_thinking.jsonl --resume
SFT_MAX_LENGTH=8192 RENDERER_NAME=qwen3 \
TRAIN_DATA=$(pwd)/sft/data/train_thinking.jsonl \
LOG_DIR=$(pwd)/sft/checkpoints/qwen3-8b-sft-thinking-v1 \
.venv/bin/python sft/train.py
```

The runner expects `TINKER_API_KEY` in `.env` at the repo root (already loaded via `python-dotenv`). All compute runs on Tinker; the local machine only sends/receives tokens.

## After training

Each run writes:
- `metrics.jsonl` — per-step training metrics (NLL, learning rate, token counts)
- `checkpoints.jsonl` — `tinker://...` paths to weight checkpoints
- The final log line includes the `sampler_path`, e.g. `tinker://<run_id>/sampler_weights/final` — that's what we'll plug into the harness for evaluation.

## Eval

The harness now accepts a `tinker://` sampler path via `--model` together with a `--base-model` for tokenizer/renderer:

```bash
.venv/bin/python harness/run_mamo_ode.py --provider tinker \
  --model "tinker://<run_id>:train:0/sampler_weights/final" \
  --base-model Qwen/Qwen3-8B \
  --num 200 --type second_order_equation \
  --results-dir results/ode_tinker_qwen3-8b-sft-v1
```

## Results — SFT v1 (2026-04-24)

| | Correct (/110) | Accuracy | Executable rate | Final train NLL |
|---|---|---|---|---|
| Qwen3-8B (no-thinking, baseline) | 21 | 19.1% | 75.5% | — |
| **Qwen3-8B SFT v1 (no-thinking)** | **22** | **20.0%** | **80.0%** | 0.015 |
| Qwen3-8B (thinking, baseline) | 53 | 48.2% | 92.7% | — |

Sampler checkpoint: `tinker://2139c3f5-a149-5b95-9a67-909b887178b1:train:0/sampler_weights/final`

Training NLL collapsed from 0.95 to 0.015 over 99 steps — the model essentially memorized the 189 training examples. On the held-out second_order split, that translated to:
- +4.5pp executable rate (75.5% → 80.0%) — the model writes more reliably runnable code
- +0.9pp correctness (19.1% → 20.0%) — the underlying second-order setup didn't really improve

The gap to thinking-mode baseline (48.2%) is essentially unchanged. Distilling direct code is teaching surface form, not the part that's actually broken: turning a word problem into the right IVP.

## Results — SFT data quantity ablation (2026-04-28)

Subsample the SFT corpus deterministically (seed=0) to N examples and record the final training NLL. Each is paired with an RL run on top in `rl/README.md` (item 3).

| Run | Examples | Final train NLL | Sampler checkpoint |
|---|---|---|---|
| sft-25 | 25 | 0.214 | `tinker://9296a3cc-5d82-5a40-9b1c-32249b1661c8:train:0/sampler_weights/final` |
| sft-50 | 50 | 0.130 | `tinker://a107ffba-507b-53eb-aeb7-b015e0e07701:train:0/sampler_weights/final` |
| sft-100 | 100 | 0.040 | `tinker://c9e2def3-2ddc-5cb5-bea0-7cd727875b57:train:0/sampler_weights/final` |
| sft-v1 | 189 | 0.015 | `tinker://2139c3f5-a149-5b95-9a67-909b887178b1:train:0/sampler_weights/final` |
| sft-first-order-only | 161 (first_order only) | 0.020 | `tinker://650133b9-f28d-5f16-8cbb-ec8d8d7590b2:train:0/sampler_weights/final` |

NLL falls monotonically with more data, as expected. Whether the SFT+RL accuracy follows it is *not* monotonic — see `rl/README.md` § Item 3 for the full picture.

## Next experiments to try

1. **SFT v2 — thinking-mode distillation.** Data is prepped (`sft/data/train_thinking.jsonl` — 169 sampled-and-filtered Qwen3-8B-thinking rollouts) but training not yet run. Use `RENDERER_NAME=qwen3 SFT_MAX_LENGTH=8192` so the long reasoning traces aren't truncated (P95 of correct teacher rollouts is 6676 tokens). Hypothesis: directly teaching the reasoning step is what closes the no-thinking → thinking gap.

2. **Multiple seeds at each data size.** The non-monotonic result in item 3 (25 ✓, 50 ✗, 100 ✗, 189 ✓) is one seed each; need ≥3 seeds at 50 and 100 to know whether the dip is real.

3. **Mix in held-out-family data, drop second_order entirely from training.** v1 already does this. The first-order-only ablation (item 5 in `rl/README.md`) shows SFT+RL on first-order alone causes negative transfer to system_equation — system_equation training data is essential for second_order generalization, not just nice-to-have.
