# Mamo benchmark harness

A minimal harness for evaluating frontier models on Mamo's ODE and LP benchmarks. Supports OpenAI (Responses API) and Anthropic (Messages API). Zero-shot pass@1.

## Layout

```
harness/
  common.py             shared: providers, env loading, numeric comparison, fence extraction
  prompt.py             ODE prompt (zero-shot, adapted from Mamo)
  prompt_lp.py          LP prompt (zero-shot, adapted from Mamo)
  run_mamo_ode.py       ODE harness entry point
  run_mamo_lp.py        LP harness entry point
  solve_lp_worker.py    subprocess worker that solves one .lp file (isolation)
  requirements.txt
```

## Setup

The Mamo dataset should be cloned at `Mamo/` (already checked in as a submodule-like directory).

```bash
# one-time
python3 -m venv .venv
.venv/bin/pip install -r harness/requirements.txt

# .env at repo root, with whichever keys you need
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
```

## Running

```bash
# ODE (defaults: openai / gpt-5.2 / second_order_equation / 5 problems)
.venv/bin/python harness/run_mamo_ode.py --provider openai --num 5

# LP (defaults: openai / gpt-5.2 / easy_lp / 5 problems)
.venv/bin/python harness/run_mamo_lp.py --provider openai --num 5

# Specific model + full dataset
.venv/bin/python harness/run_mamo_lp.py --provider openai --model gpt-5.4 --num 10000 --difficulty easy_lp
.venv/bin/python harness/run_mamo_lp.py --provider openai --model gpt-5.4 --num 10000 --difficulty complex_lp

# Anthropic
.venv/bin/python harness/run_mamo_lp.py --provider anthropic --model claude-opus-4-6 --num 20

# Tinker — open-weights 8B baselines (served from Tinker, not local)
.venv/bin/python harness/run_mamo_ode.py --provider tinker --model meta-llama/Llama-3.1-8B-Instruct --num 200 --type second_order_equation
.venv/bin/python harness/run_mamo_ode.py --provider tinker --model Qwen/Qwen3-8B --num 200 --type second_order_equation
# Qwen3-8B with thinking mode enabled (needs higher max_tokens)
.venv/bin/python harness/run_mamo_ode.py --provider tinker --model Qwen/Qwen3-8B --renderer qwen3 --max-tokens 16384 --num 200 --type second_order_equation --results-dir results/ode_tinker_Qwen-Qwen3-8B-thinking
```

Flags:
- `--provider` — `openai`, `anthropic`, or `tinker`
- `--model` — model ID (defaults per provider)
- `--num` — max problems to run (use a large number for the full set)
- `--difficulty` (LP only) — `easy_lp` or `complex_lp`
- `--type` (ODE only) — `first_order_equation`, `second_order_equation`, `system_equation`, or `all`
- `--results-dir` — override output directory (default `results/{task}_{provider}_{model-slug}/`)
- `--renderer` (Tinker only) — override the chat-template renderer. Qwen3-8B defaults to `qwen3_disable_thinking`; pass `qwen3` to enable thinking mode.
- `--max-tokens` (Tinker only) — max generation tokens per call. Default 4096; bump to 16384+ when running Qwen3 in thinking mode.

## Scoring

- **Execution / feasibility**: did the generated code run, and did the solver find an optimal solution?
- **Correctness**: answer within 1% relative tolerance of Mamo's ground truth (zero answers use absolute tolerance of 1e-4).
- **Executable rate**: fraction of problems where the model's output ran through the solver without error.
- **Accuracy**: fraction of problems that are both executable and correct.

LP solving uses `python-mip` with CBC, run in an isolated subprocess per problem — this is important because malformed .lp output from a model can trigger a C-level assertion in CBC (`Cbc_readLp: duplicates in objective and matrix`) that would otherwise abort the whole run.

## Results

### Full Mamo LP on gpt-5.4 (zero-shot, 2026-04-23)

| Split | Total | Executable | Correct | Accuracy | Executable rate |
|---|---|---|---|---|---|
| Easy_LP | 652 | 644 | 576 | **88.3%** | 98.8% |
| Complex_LP | 211 | 193 | 78 | **37.0%** | 91.5% |

The Easy/Complex gap is the interesting finding. Executable rate stays above 91% in both splits, so the model reliably produces syntactically valid .lp files. Where it falls apart on Complex is *semantic* modeling: the solver runs, returns an optimal objective, but the objective is wrong because the constraints or objective function don't actually match the problem.

Artifacts:
- `results/lp_easy_lp_openai_gpt-5-4/` — 652 `.lp` files, `results.jsonl`, `summary.json`
- `results/lp_complex_lp_openai_gpt-5-4/` — 211 `.lp` files, `results.jsonl`, `summary.json`

Error buckets to mine for frontier-failure examples in the proposal:
- 8 unexecutable Easy + 18 unexecutable Complex (syntax-level failures)
- 68 executable-but-wrong Easy + 115 executable-but-wrong Complex (the "right-shape wrong-formulation" category)

### Full Mamo ODE on gpt-5.4 (zero-shot, 2026-04-23)

| Type | Total | Executable | Correct | Accuracy | Executable rate |
|---|---|---|---|---|---|
| first_order_equation | 196 | 195 | 161 | **82.1%** | 99.5% |
| second_order_equation | 110 | 106 | 54 | **49.1%** | 96.4% |
| system_equation | 40 | 40 | 28 | **70.0%** | 100.0% |
| **All ODE** | **346** | **341** | **243** | **70.2%** | 98.6% |

Second-order is the clear weak spot — nearly half the error drop between first- and second-order happens even though the model still produces runnable code 96% of the time. Same pattern as LP: syntactic fluency stays high, semantic correctness drops with problem complexity. System equations recover somewhat (70%) probably because the small sample (40) skews toward simpler multi-variable setups that mirror first-order patterns.

Artifacts:
- `results/ode_openai_gpt-5-4/` — 346 `.py` files, `results.jsonl`, `summary.json`

Error buckets for the proposal's frontier-failure examples:
- 5 unexecutable total (1 first-order, 4 second-order, 0 system) — syntax/runtime failures
- 98 executable-but-wrong (34 first-order, 52 second-order, 12 system) — the ODE model "runs but is wrong" bucket

### 8B open-weights baselines + frontier — second_order_equation (zero-shot, 2026-04-24/29)

Baselines we fine-tune against, plus a second frontier reference. Inference served by Tinker (open-weights) or the respective provider (frontier); the harness only runs generated code locally to score it. Same split gpt-5.4 struggles on (49.1%).

| Model | Correct | Accuracy | Executable | Executable rate |
|---|---|---|---|---|
| **Claude Opus 4.6 (frontier)** | 62/110 | **56.4%** | — | — |
| gpt-5.4 (frontier reference) | 54/110 | **49.1%** | 106/110 | 96.4% |
| Qwen/Qwen3-8B (thinking) | 53/110 | **48.2%** | 102/110 | 92.7% |
| **Qwen3-8B SFT+RL v1 (no-thinking)** | 36/110 | **32.7%** | 105/110 | 95.5% |
| Qwen3-8B SFT+RL seed 1 | 36/110 | 32.7% | — | — |
| Qwen3-8B SFT+RL seed 2 | 33/110 | 30.0% | — | — |
| Qwen3-8B SFT@25 + RL | 37/110 | **33.6%** | — | — |
| Qwen3-8B SFT@50 + RL | 21/110 | 19.1% | — | — |
| Qwen3-8B SFT@100 + RL | 22/110 | 20.0% | — | — |
| Qwen3-8B SFT+RL + KL anchor (90 iter) | 34/110 | 30.9% | — | — |
| Qwen3-8B SFT+RL + KL anchor (30 iter) | 22/110 | 20.0% | — | — |
| Qwen3-8B RL from base + dense reward | 25/110 | **22.7%** | — | — |
| Qwen3-8B RL v1 (from base, binary) | 22/110 | 20.0% | 84/110 | 76.4% |
| Qwen3-8B SFT v1 (no-thinking, distilled from gpt-5.4) | 22/110 | 20.0% | 88/110 | 80.0% |
| Qwen3-8B DPO from base | 20/110 | 18.2% | — | — |
| Qwen/Qwen3-8B (no-thinking) | 21/110 | 19.1% | 83/110 | 75.5% |
| Qwen3-8B SFT (first-order only) + RL → second_order | 16/110 | 14.5% | — | — |
| meta-llama/Llama-3.1-8B-Instruct | 5/110 | 4.5% | 47/110 | 42.7% |

Generalization probe (item 5) — same first-order-only SFT+RL evaluated on system_equation (40 problems):

| Model | Correct | Accuracy |
|---|---|---|
| gpt-5.4 | 28/40 | 70.0% |
| Qwen/Qwen3-8B (no-thinking, baseline) | 8/40 | 20.0% |
| Qwen3-8B SFT (first-order only) + RL → system_equation | 4/40 | 10.0% |

**SFT v1.** LoRA SFT (rank 32, 99 steps, batch 16) on 189 gpt-5.4-correct first_order + system_equation generations moves Qwen3-8B no-thinking from 19.1% → 20.0% on the held-out second_order split. +4.5pp executable rate (75.5% → 80.0%). Surface form, not formulation.

**RL v1 (from base).** LoRA RL (rank 32, 30 iters, batch 8 × group 8 = 64 trajectories/iter, binary executable reward) starting from the Qwen3-8B base also lands at 20.0% — the same +0.9pp delta SFT got. Executable rate slightly *worse* than SFT v1 (76.4% vs 80.0%): RL alone can't reliably learn surface code conventions starting from a base model with ~25% non-executable outputs.

**SFT+RL v1 — the "1+1=13" headline.** Same RL recipe, `load_checkpoint_path` set to the SFT v1 weights. Result: 32.7% — a +12.7pp jump over SFT-only and +13.6pp over the base, on a held-out split neither training stage ever saw. Executable rate climbs to 95.5%, basically matching gpt-5.4. SFT and RL each contributed ~+1pp alone; together +13pp. Reproducibility check (item 2): seed 0 = 32.7%, seed 1 = 32.7%, seed 2 = 30.0%, mean 31.8 ± 1.5pp — the jump is real, not a single-seed artifact.

**Why it composes — items 3 and 4 distinguish hypotheses.**

Two competing readings of the +13pp jump:
1. *SFT clears the format floor; RL gets to learn the actual modeling step.* On training problems, base Qwen3-8B no-thinking is correct ~48% of the time; SFT v1 is correct ~95% (per `rl/checkpoints/qwen3-8b-sft-rl-v1/metrics.jsonl` step 0). RL on the base wastes gradient on closing format gaps; RL on top of SFT can focus on the harder cases where the formulation is wrong.
2. *Executable reward without a strong prior is a sparse, hard-to-shape signal.* When most rollouts are wrong in arbitrary ways, the advantage signal is mostly noise. SFT compresses the policy into a region where most rollouts are *almost* right, which makes the gradient much more informative.

Item 4 (dense reward, RL from base, no SFT) gets 22.7% — partial refutation of reading 2: even from a messy base, you can extract gradient if you make the reward less sparse. But not full replacement of SFT — SFT+RL still beats dense-from-base by ~9pp.

Item 3 (SFT data quantity) is more ambiguous: SFT@25 + RL = 33.6% (matches v1!) supports reading 1 (a tiny SFT prior is enough to clear the format floor). But SFT@50 + RL = 19.1% and SFT@100 + RL = 20.0% are unexpectedly low — possibly run-to-run variance is wider than the seed1/seed2 measurement implied at these other data sizes, or there's a tradeoff where over-fit SFT priors leave less room for RL to improve. Either reading suggests "more SFT is better" is wrong as stated; the minimum useful corpus is small.

**Item 5 (generalization probe).** Hold out *both* second_order *and* system_equation; train on first-order only. Result: **negative transfer** on both held-out splits (14.5% on second_order, 10.0% on system) vs base (19.1% / 20.0%). SFT+RL on first-order alone overfits to first-order patterns. The "good ODE coder" hypothesis is false: SFT+RL learns the union of patterns its training set covers, not generic ODE-modeling skill. v1's ability to handle held-out second_order depended on having system_equation in training as a structural neighbor.

**Item 6 (long RL + KL anchor).** `kl_penalty_coef=0.01` against SFT v1 sampler weights. 30-iter run drops back to SFT-only (20.0%) — anchor too strong, undid the RL gradient. 90-iter run claws back to 30.9% (within seed noise of v1 at 32.7%). Net: KL anchor hurts at this coefficient; longer training without it doesn't help either.

**DPO from base.** 18.2% — essentially baseline. Sampled 4 rollouts per training problem from base Qwen3-8B, kept 400 (correct, wrong) pairs from 120 problems, trained DPO with `dpo_beta=0.1, lr=1e-5` for 50 steps. Direct head-to-head with same-start RL variants:

| Same-data start (base Qwen3-8B) | Accuracy |
|---|---|
| RL v1 (binary, on-policy) | 20.0% |
| RL + dense reward (on-policy) | 22.7% |
| **DPO (off-policy preference)** | 18.2% |

The on-policy RL variants extract more value from the same correctness signal than off-policy preference loss. With DPO `beta=0.1` and no SFT prior, the policy doesn't move enough to help on the held-out split. See `dpo/README.md`.

Setup details: `sft/README.md` (SFT v1 + data ablation), `rl/README.md` (all RL ablations), `dpo/README.md` (DPO).

Sampler checkpoints (key runs):
- SFT v1: `tinker://2139c3f5-a149-5b95-9a67-909b887178b1:train:0/sampler_weights/final`
- RL v1: `tinker://7298d4b4-2f55-5cb5-8e92-2b441b2fc1a0:train:0/sampler_weights/final`
- SFT+RL v1: `tinker://482a1da2-d9cd-5de7-920e-c0056910ea34:train:0/sampler_weights/final`
- SFT+RL seed 1: `tinker://02f953b7-0ca3-5f8f-a022-03ff77f0ecf9:train:0/sampler_weights/final`
- SFT+RL seed 2: `tinker://cb1f8f35-83b6-53ad-b6f7-a39b44c025ec:train:0/sampler_weights/final`
- RL + dense: `tinker://17433aa3-13d8-5fcc-8262-a1407469c906:train:0/sampler_weights/final`
- 90-iter SFT+RL + KL: `tinker://d7bbb918-2a6a-5315-bf04-4d32519473e4:train:0/sampler_weights/final`
- DPO v1: `tinker://bc3dacdb-a570-5ff1-a649-d96e8f9673cf:train:0/sampler_weights/final`

Things worth calling out.

Claude Opus 4.6 is now the strongest frontier baseline at 56.4%, ahead of gpt-5.4 (49.1%). Our SFT+RL v1 closes 50% of the gap from base (19.1%) to gpt-5.4 (49.1%), but only 35% of the gap to Claude. Frontier moves; our headline gain stays.

Qwen3-8B in thinking mode essentially ties gpt-5.4 (48.2% vs 49.1%, within single-sample noise on a 110-problem eval). That's the "free 29pp" sitting on the same weights — and the obvious next direction. Thinking-mode SFT data is prepped (169 sampled-and-filtered Qwen3-8B-thinking rollouts in `sft/data/train_thinking.jsonl`) but not yet trained.

Llama-3.1-8B-Instruct is basically unusable here — 57% of outputs fail to execute, mostly bugs like calling `round_to_significant_figures` before defining it, or printing prose such as `"The final answer is …"` that the scorer can't parse. Its 4.5% correctness is a different regime from the Qwen runs.

Thinking-mode inference cost: ~72s/problem wall-clock on Tinker vs ~8s for no-thinking, so ~9× the inference time (and a similar factor in tokens billed).

Artifacts (key directories):
- `results/ode_anthropic_claude-opus-4-6/` — 110 `.py` files, `results.jsonl`, `summary.json`
- `results/ode_tinker_Qwen-Qwen3-8B-thinking/` — 110 `.py` files
- `results/ode_tinker_Qwen-Qwen3-8B/` — 110 `.py` files
- `results/ode_tinker_qwen3-8b-sft-rl-v1/` — SFT+RL v1
- `results/ode_tinker_qwen3-8b-sft-rl-seed1/`, `…-seed2/` — seed variance
- `results/ode_tinker_qwen3-8b-sft-rl-25/`, `…-50/`, `…-100/` — data ablation
- `results/ode_tinker_qwen3-8b-rl-dense/` — dense reward
- `results/ode_tinker_qwen3-8b-sft-rl-90kl-v2/` — 90-iter + KL
- `results/ode_tinker_qwen3-8b-sft-rl-first-order-only-second-order/` and `…-system/` — gen probe
- `results/ode_tinker_qwen3-8b-dpo-v1/` — DPO from base
- `results/ode_tinker_meta-llama-Llama-3-1-8B-Instruct/` — Llama baseline

## Adding a new provider

Drop a new subclass in `common.py`:

```python
class YourProvider(ModelProvider):
    def __init__(self, model: str) -> None:
        self.model = model
        self.client = ...  # your SDK

    def call(self, prompt: str) -> str:
        return ...  # return the model's text output
```

Then add it to `build_provider`, `DEFAULT_MODELS`, and `REQUIRED_ENV_VAR`.
