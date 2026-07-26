# Proposal A: Solver-verifiable mathematical modeling from natural language

## Capability

We want to test whether small open-weights models can translate natural-language science and engineering problems into executable formal models (ODE systems, linear programs, mixed-integer programs) that a solver can actually run and get the right answer from. Correctness is binary and automated: run the generated code, check the solver output against ground truth, done. No judge model, no rubric ambiguity.

Current models are bad at this in ways that are hard to catch by reading their output. The code runs, the solver doesn't crash, but the formulation is wrong: flipped sign conventions in an ODE, a missing constraint in an LP, a dropped unit conversion when a problem mixes SI and imperial. On the full Mamo benchmark, Mamo's paper reports Llama-3.1-8B-Instruct at roughly 48% overall. To pin down the frontier baseline ourselves, we ran gpt-5.4 zero-shot over the entire Mamo benchmark (see next section) — it reaches 70.2% on ODE and only 37.0% on Complex_LP. Plenty of room for a fine-tuned 4–8B model to make measurable progress.

## Evidence of frontier failure

We built a minimal harness (`harness/run_mamo_ode.py`, `harness/run_mamo_lp.py`) that runs a frontier model zero-shot over a Mamo split, executes the generated code, and scores it against ground truth. Full gpt-5.4 results on the complete Mamo benchmark:

| Split | Total | Executable | Correct | Accuracy |
|---|---|---|---|---|
| Mamo ODE (first_order) | 196 | 195 | 161 | 82.1% |
| Mamo ODE (second_order) | 110 | 106 | 54 | **49.1%** |
| Mamo ODE (system) | 40 | 40 | 28 | 70.0% |
| Mamo ODE (all) | 346 | 341 | 243 | 70.2% |
| Mamo Easy_LP | 652 | 644 | 576 | 88.3% |
| Mamo Complex_LP | 211 | 193 | 78 | **37.0%** |

Executable rate stays above 91% across every split — the model reliably produces syntactically valid code. What collapses on the harder splits (second-order ODE, Complex_LP) is semantic correctness: the solver runs, returns a number, and the number is wrong because the formulation doesn't match the problem. That's the exact failure mode this project targets.

Five concrete failures pulled from the gpt-5.4 run (full prompts, generated code, solver output, and correct answers are in `results/…`):

1. **Easy_LP id=2 — "budget" misread as dollars.** "The total budget for both channels combined is constrained to a maximum of $2000." gpt-5.4 encoded this as `50 x + 100 y <= 2000` (a cost cap), making the LP infeasible because the cost floor from the other constraints is ~$8350. The correct reading is that $2000 is an effort-unit cap (`x + y <= 2000`). Expected: 8350. Got: INFEASIBLE.

2. **Complex_LP id=1 — diet-planning LP, wrong optimum.** Six-food minimum-cost diet with protein/carb/calorie floors. gpt-5.4 produced an LP that solved to 53.90. Ground truth optimum: 57.00. The generated formulation satisfies the solver but not the problem — a constraint was tightened or loosened incorrectly relative to the natural-language spec.

3. **Complex_LP id=41 — warehouse redistribution, infeasible.** Six-warehouse product allocation with supply/demand targets. gpt-5.4 wrote flow constraints that the solver declared INFEASIBLE, while a correct formulation gives 2114.

4. **ODE id=156 — spring oscillation, second order.** "An 8-kg mass on a spring, stretched 0.4m by 32N, released from equilibrium at 1 m/s. Find position at t=3s." gpt-5.4's code runs and prints `0.9604`. Ground truth: `-0.0196`. Almost certainly a sign-convention or phase error in the oscillator — the magnitude is plausible but the sign and scale are both wrong.

5. **Planned: "wrong formulation, right objective" (adversarial construction).** Cases where two structurally different LPs yield the same optimal objective value but different decision-variable values. Pure answer-matching scores them as correct, but the model encoded the wrong problem. We'll construct ≥10 such pairs in the eval set by starting from a correct LP and deriving a systematic perturbation (e.g., collapsing two constraints, redistributing slack, reparameterizing) that preserves the optimum. OptiBench flagged this failure mode; we want to measure it directly.

## Eval plan

**Input:** A natural-language problem description (1–3 paragraphs) with all numerical parameters and units specified. Problems are categorized by type (ODE, LP, MILP) and difficulty (single-step, multi-step, multi-step with mixed units).

**Output:** The model produces a self-contained Python script using SciPy (for ODEs) or PuLP / .lp-format (for LP/MILP). When executed, it prints the answer as `ANSWER: 42.5 kg`.

**Scoring (all automated):**

- Does the script run without error?
- Does the solver find a feasible, optimal solution?
- Is the numerical answer within 1% of ground truth? (zero answers use absolute tolerance 1e-4)
- Are the units correct? (checked programmatically via Pint)
- For LP/MILP problems tagged with known unique optima: do decision variables match ground truth, not just the objective value? This is what catches the "wrong formulation, right objective" failure mode.

Primary metric is pass@1 rate (all checks must pass). We also report per-category breakdowns, executable rate, and unit-error rate separately so we can see where gains come from.

**Benchmark size:** 80–120 problems with ground-truth executable solutions verified by the team. At least 10 of these are "wrong formulation, right objective" adversarial pairs so we can measure that failure mode directly rather than relying on anecdotes.

**Contamination defense:** All problems are parameterized — numerical values are resampled at eval time from predefined ranges, so exact wordings don't appear in training corpora. Eval *templates* are held out entirely from training data generation (never used to synthesize training examples).

**Train/eval structural independence.** Held-out numerical values aren't sufficient if eval templates share structural patterns with training templates — the model could learn template-level regularities rather than genuine formulation ability. We mitigate this by partitioning on problem *family* rather than just template. Example: if training includes any "two-compartment pharmacokinetic" template, no two-compartment ODE appears in eval under any wording; training-family "blending LP" means no blending-structure LP appears in eval. This is a deliberate generalization test, and we expect it to tighten the pass-rate gap between in-family and held-out-family problems.

**Baselines:** gpt-5.4 zero-shot (already measured: see table above), Claude zero-shot, Qwen3.5-4B and Llama-3.1-8B base (zero-shot and few-shot), Mamo published baselines where problem categories overlap, and our fine-tuned model.

## Data plan

**Training data comes from three sources:**

1. **Problem templates we write ourselves.** Parameterized templates for each problem category (blending LPs, scheduling MILPs, compartment ODEs, heat transfer, etc.) with symbolic parameters, unit annotations, and deterministic solution scripts.

2. **Synthetic instantiation.** For each template, we sample 5–10 sets of random numerical values and unit system variations (SI, imperial, mixed), then attach the corresponding solution script. This follows the same synthesis-with-verification approach used in OptMATH. It scales cheaply.

3. **Mamo data.** We'll use a curated Mamo subset for additional training, with strict family-level separation: any problem family used in training is excluded from our held-out eval (and vice versa).

**Size:** 300–500 training pairs (problem text to solution script), plus the 80–120 held-out eval problems. Our gpt-5.4 baseline run already produced 863 solved LP and 346 solved ODE problem prompts plus correctness labels, which we can use as additional negative/positive training signal.

**Training approach:**

- **SFT (primary).** Fine-tune Qwen3.5-4B (and possibly Llama-3.1-8B) using LoRA on Tinker, iterating on rank, learning rate, and data mix (ODE-heavy vs. optimization-heavy vs. balanced).

- **RL with executable reward (main experiment).** Binary reward — script runs + solver succeeds + answer correct → 1, anything else → 0. Since the reward is fully programmatic, no human labels or judge models are needed. Our primary RL method is PPO, because Tinker supports it natively. If Tinker adds DPO/direct-preference support during the project window, we'll also run DPO on self-generated (correct, incorrect) solution pairs as a comparison.

- **Scaffolding ablation.** Test a structured prompting schema ("list variables with units, then constraints, then objective, then code") without any fine-tuning, as a controlled comparison against the fine-tuned model. This tells us how much of the gain is from fine-tuning vs. prompting structure.

**Budget:** A 500-example SFT run on a 4B model costs roughly $0.25 on Tinker, so we can run 40+ training experiments within the $100 budget with room for PPO runs and eval inference across baselines.
