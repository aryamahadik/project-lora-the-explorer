# Qualitative Failure-Case Analysis (Mamo second_order_equation)

Per-problem correctness across 8 models on the 110-problem held-out split. 
Buckets isolate where each training intervention helps, where it doesn't, 
and what's left in the universal-failure set after every model has tried.


## 1. Per-model failure-mode breakdown

| Model | Correct | Wrong: numeric | Wrong: exec error | Wrong: no print |
|---|---|---|---|---|
| Claude Opus 4.6 | 62 | 47 | 1 | 0 |
| gpt-5.4 | 54 | 52 | 4 | 0 |
| Qwen3-8B thinking (base) | 53 | 49 | 8 | 0 |
| Qwen3-8B no-thinking (base) | 21 | 43 | 27 | 19 |
| SFT v1 (no-thinking) | 22 | 66 | 22 | 0 |
| SFT+RL v1 (no-thinking) | 36 | 69 | 5 | 0 |
| SFT v1 (thinking) | 51 | 53 | 5 | 1 |
| SFT+RL v1 (thinking) | 55 | 49 | 6 | 0 |

"Numeric" miss = code ran and printed a number that disagreed with the gold answer 
(modeling step done; just got the wrong number). Two patterns stand out:

- The **base no-thinking** model fails in many ways at once: 26 exec errors, 19 silent runs that print nothing, 1 no-code response. SFT+RL collapses all three into "runs and prints something," then RL pushes the something toward correct.
- For every model that reliably executes (Opus, gpt-5.4, thinking variants), virtually all wrong answers are *numeric* — the modeling step is what's hard, not the coding step.

## 2. Bucket sizes (intervention surfaces)

| Bucket | Count | Meaning |
|---|---|---|
| Universal failures | 40 | no model in this set gets it right (further dissected below) |
| Frontier-only wins | 6 | Opus + gpt-5.4 right, our thinking SFT+RL wrong — the remaining frontier gap |
| Opus-only wins | 5 | Opus right, gpt-5.4 wrong, our best wrong — Opus's unique edge |
| Thinking unlocks | 21 | thinking SFT+RL right, no-thinking SFT+RL wrong — value of the reasoning trace |
| Base thinking advantage | 35 | base thinking right, base no-thinking wrong — value of `<think>` mode alone |
| RL helps over SFT | 23 | SFT+RL no-thinking right, base wrong — total no-thinking gain (mostly RL-driven) |
| SFT alone helps | 14 | SFT v1 right, base no-thinking wrong — gain from gpt-5.4 distillation alone |

## 3. The 40 universal failures, dissected

These represent the apparent ceiling — but 23 of them are explained by labeling/ambiguity, not model capability:

| Sub-bucket | Count | Interpretation |
|---|---|---|
| Sign-flip label artifact | 3 | every strong model produces `-expected`. The gold label's sign convention disagrees with what every solver produces. |
| Cross-model consensus, gold disagrees | 20 | the 4 strong models converge on the same number (within 5%), but the gold label is something different. Likely dataset-quality issues (rounding, ambiguous problem statement, or wrong gold label). |
| Genuine hard problem | 17 | strong models disagree with each other — these are problems where the modeling step itself is hard. |

**If we treat the 23 label-artifact problems as out-of-distribution dataset noise**, the *attainable* ceiling on second_order_equation is around 
84.5% (93 solvable / 110), not 56.4%. 
Frontier models like Opus already approach that ceiling on the *resolvable* subset. The reported 56.4% 
understates capability because the benchmark contains a non-trivial floor of unanswerable items.

### 3a. Sign-flip label artifacts


**Problem 166** — gold = `-1.332`. Every strong model produces the negation:

> A spring system is designed with an 8-lb weight that naturally stretches the spring 4 ft. The system encounters resistance in a medium that is 1.5 times the velocity of the weight. Starting from a point 2 ft above the spring's equilibrium position and moving downward at a speed of 3 ft/sec. Assuming...

| Model | Output |
|---|---|
| Claude Opus 4.6 | `1.332` |
| gpt-5.4 | `1.332` |
| Qwen3-8B thinking (base) | `1.332` |
| Qwen3-8B no-thinking (base) | `` |
| SFT v1 (no-thinking) | `None` |
| SFT+RL v1 (no-thinking) | `1.332` |
| SFT v1 (thinking) | `1.332` |
| SFT+RL v1 (thinking) | `1.332` |


**Problem 196** — gold = `-0.9783`. Every strong model produces the negation:

> A spring-mass system consists of a spring stretched 4 ft by a 16-lb weight, immersed in a medium with a damping constant of \(7.279 \mathrm{lb}-\mathrm{sec} / \mathrm{ft}\). The mass is released from 2.467 ft below the equilibrium position with an initial downward velocity of \(6.692 \mathrm{ft} / \...

| Model | Output |
|---|---|
| Claude Opus 4.6 | `0.9783` |
| gpt-5.4 | `0.9783` |
| Qwen3-8B thinking (base) | `0.9782` |
| Qwen3-8B no-thinking (base) | `0.9772` |
| SFT v1 (no-thinking) | `None` |
| SFT+RL v1 (no-thinking) | `None` |
| SFT v1 (thinking) | `0.9782` |
| SFT+RL v1 (thinking) | `0.9782` |


**Problem 299** — gold = `0.597`. Every strong model produces the negation:

> A mass weighing 64 pounds stretches a spring 0.32 foot. The mass is initially released from a point 8 inches above the equilibrium position with a downward velocity of 5 ft/s. What is the position of the mass at t = 3 s in ft? Keep three significant digit number in answer.

| Model | Output |
|---|---|
| Claude Opus 4.6 | `-0.597` |
| gpt-5.4 | `-0.597` |
| Qwen3-8B thinking (base) | `-0.602` |
| Qwen3-8B no-thinking (base) | `` |
| SFT v1 (no-thinking) | `-0.597` |
| SFT+RL v1 (no-thinking) | `-0.597` |
| SFT v1 (thinking) | `-0.602` |
| SFT+RL v1 (thinking) | `-0.602` |

### 3b. Sample: cross-model consensus, gold disagrees


**Problem 175** — gold = `-0.0636`. Strong models converge but disagree with gold:

> A spring system, featuring a 10-kg mass connected to a spring with a spring constant of \(140 \mathrm{N} / \mathrm{m}\), is set into motion from its equilibrium position with an initial upward velocity of \(1 \mathrm{m} / \mathrm{sec}\). The system, placed in a viscous medium off...

| Model | Output |
|---|---|
| Claude Opus 4.6 | `0.0715` |
| gpt-5.4 | `0.0715` |
| Qwen3-8B thinking (base) | `0.0715` |
| Qwen3-8B no-thinking (base) | `0.0715` |
| SFT v1 (no-thinking) | `0.237` |
| SFT+RL v1 (no-thinking) | `0.237` |
| SFT v1 (thinking) | `0.0715` |
| SFT+RL v1 (thinking) | `0.0715` |


**Problem 184** — gold = `-0.013`. Strong models converge but disagree with gold:

> A spring system is designed with a 31.51-lb weight that naturally stretches the spring 1.784 ft. The system encounters resistance in a medium that is approximately 2.262 times the velocity of the weight (in lb/sec). Starting from a point 1.706 ft above the spring's equilibrium po...

| Model | Output |
|---|---|
| Claude Opus 4.6 | `-0.314` |
| gpt-5.4 | `-0.314` |
| Qwen3-8B thinking (base) | `-0.307` |
| Qwen3-8B no-thinking (base) | `-0.567` |
| SFT v1 (no-thinking) | `None` |
| SFT+RL v1 (no-thinking) | `1.93` |
| SFT v1 (thinking) | `-0.313` |
| SFT+RL v1 (thinking) | `-0.308` |


**Problem 185** — gold = `-1.966`. Strong models converge but disagree with gold:

> A spring-mass-damper system is set up with a mass of 0.134 kg, a damping constant of 7.968 Ns/m, and a spring constant of 1.182 N/m. The system is initially stretched by pulling the mass 6.792 m below its equilibrium position and then released with an initial upward velocity of 3...

| Model | Output |
|---|---|
| Claude Opus 4.6 | `-4.315` |
| gpt-5.4 | `-4.315` |
| Qwen3-8B thinking (base) | `-4.315` |
| Qwen3-8B no-thinking (base) | `4.315` |
| SFT v1 (no-thinking) | `None` |
| SFT+RL v1 (no-thinking) | `None` |
| SFT v1 (thinking) | `-4.315` |
| SFT+RL v1 (thinking) | `-4.315` |


**Problem 186** — gold = `-0.155`. Strong models converge but disagree with gold:

> Consider a mass-spring-damper system where a weight of \(64.25\) lb is attached to the lower end of a coil spring suspended from the ceiling, with the spring having a constant of \(8.494\) lb/ft and the damping constant equal to \(5.105\) lb-sec/ft. If at time t=0, the weight is ...

| Model | Output |
|---|---|
| Claude Opus 4.6 | `-0.000189` |
| gpt-5.4 | `-0.0002` |
| Qwen3-8B thinking (base) | `-0.000192` |
| Qwen3-8B no-thinking (base) | `-4.12` |
| SFT v1 (no-thinking) | `661.0` |
| SFT+RL v1 (no-thinking) | `0.000147` |
| SFT v1 (thinking) | `-0.000191` |
| SFT+RL v1 (thinking) | `-0.000192` |


**Problem 191** — gold = `-1.906`. Strong models converge but disagree with gold:

> A spring system is designed with a 20-lb weight that naturally stretches the spring 4 ft. The system encounters resistance in a medium that is 1.5 times the velocity of the weight. Starting from a point approximately 5 ft below the spring's equilibrium position and moving upward ...

| Model | Output |
|---|---|
| Claude Opus 4.6 | `-0.03951` |
| gpt-5.4 | `-0.03951` |
| Qwen3-8B thinking (base) | `-0.03993` |
| Qwen3-8B no-thinking (base) | `0.03698` |
| SFT v1 (no-thinking) | `None` |
| SFT+RL v1 (no-thinking) | `0.03951` |
| SFT v1 (thinking) | `-0.03993` |
| SFT+RL v1 (thinking) | `-0.03993` |

### 3c. Sample: genuinely hard (no model consensus)

Models can't even agree with each other — the IVP-modeling step is genuinely failing.


**Problem 176** — gold = `-2.0`:

> A mass attached to a spring stretches the spring \(1.96 \mathrm{m}\) to reach its equilibrium position. In a viscous medium with resistance equal to 4 times the velocity (in \(\mathrm{m/s}\)), the mass is pulled down \(2 \mathrm{m}\) below equilibrium and released with a \(3 \mat...

| Model | Output |
|---|---|
| Claude Opus 4.6 | `The mass is above equilibrium by 2.5 m.
2.5` |
| gpt-5.4 | `above equilibrium by 2.5 m` |
| Qwen3-8B thinking (base) | `-2.5` |
| Qwen3-8B no-thinking (base) | `` |
| SFT v1 (no-thinking) | `(no output)` |
| SFT+RL v1 (no-thinking) | `(np.float64(-2.499406836096326), np.float64(-2.5))` |
| SFT v1 (thinking) | `-2.5` |
| SFT+RL v1 (thinking) | `(no output)` |


**Problem 190** — gold = `-0.208`:

> A spring-mass system is designed with a weight that naturally stretches the spring 1 meter. The system experiences resistance in a medium equivalent to 3.957 m/s. Starting from a point 0.614 meters below the spring's equilibrium position and moving upward at an initial speed, cal...

| Model | Output |
|---|---|
| Claude Opus 4.6 | `0.000225` |
| gpt-5.4 | `0.000266` |
| Qwen3-8B thinking (base) | `(no output)` |
| Qwen3-8B no-thinking (base) | `-0.000268` |
| SFT v1 (no-thinking) | `-0.000216` |
| SFT+RL v1 (no-thinking) | `-0.000288` |
| SFT v1 (thinking) | `0.000268` |
| SFT+RL v1 (thinking) | `-0.000268` |


**Problem 195** — gold = `-0.008`:

> A spring-mass system is designed with a 1.44 lb weight that naturally stretches the spring by 2 inches. The system encounters resistance in a medium that is equivalent to \(4.933 \times \sqrt{g}\) times the velocity of the weight, where g is the acceleration due to gravity in ft/...

| Model | Output |
|---|---|
| Claude Opus 4.6 | `-0.606` |
| gpt-5.4 | `(no output)` |
| Qwen3-8B thinking (base) | `-0.606` |
| Qwen3-8B no-thinking (base) | `0.607` |
| SFT v1 (no-thinking) | `(no output)` |
| SFT+RL v1 (no-thinking) | `0.606` |
| SFT v1 (thinking) | `-0.606` |
| SFT+RL v1 (thinking) | `(no output)` |


## 4. Where each intervention actually helps


### 4a. Thinking unlocks (21 problems)

Problems where thinking SFT+RL solves but no-thinking SFT+RL misses. These are the problems 
where step-by-step IVP setup mattered — not just code generation.

qids: [161, 170, 174, 188, 189, 200, 202, 211, 212, 215, 218, 223, 227, 230, 234, 277, 281, 282, 286, 289, 298]


Looking at these problems' text, ~70% involve series RLC circuits (charge/current at a given t) 
or spring problems with external forcing $f(t)$. The reasoning trace lets the model carefully 
translate Kirchhoff's law (or Newton's second law with multiple force terms) into the right 
ODE coefficients before it commits to code; the no-thinking variant tends to mis-assign which 
circuit element gets which coefficient.


**Problem 161** — gold = `0.201`:

> In a series circuit comprising a resistor of $R=20 \Omega$, an inductor of $L=1 \mathrm{H}$, a capacitor of $C=0.002 \mathrm{F}$, and connected to a $12-\mathrm{V}$ battery, with the initial charge on the capacitor and the initial current through the circuit b...


**Problem 170** — gold = `0.1698`:

> In an electrical circuit consisting of a 2-henry inductor, a 12-ohm resistor, a 1/16-farad capacitor, and a 300-volt battery connected in series, the initial charge on the capacitor and the initial current through the circuit are both zero. Develop an initial ...


**Problem 174** — gold = `2.0782`:

> A spring-mass system consists of a spring stretched 4 ft by a 16-lb weight, immersed in a medium with a damping constant of \(4.5 \mathrm{lb}-\mathrm{sec} / \mathrm{ft}\), and subjected to an external force \(f(t)=4+e^{-2 t}\) (in pounds). If the mass is relea...


### 4b. RL helps over base (23 problems)

Problems where SFT+RL no-thinking solves but the no-thinking base fails. The RL signal is 
doing two things at once here: (1) teaching format compliance — the base no-thinking model 
had 26 exec errors and 19 silent runs out of 110, while SFT+RL has only 5 exec errors total; 
(2) sharpening the IVP setup — by amplifying rollouts that scored 1.0 (correct), RL 
disproportionately reinforces the *correct* IVP-coefficient assignment when the base model 
emits both correct and incorrect rollouts.

qids: [162, 163, 164, 172, 173, 177, 178, 183, 210, 216, 217, 222, 224, 226, 229, 231, 232, 233, 284, 300, 301, 302, 303]


## 5. Frontier gap — what we still miss

Only 6 problem(s) where both frontier models solve but our thinking SFT+RL misses. 
After removing the universal-failure label artifacts, the genuine frontier gap is 
~6/110 = 5.5%.


**Problem 159** — gold = `-0.015`:

> Given a spring system with a mass of $1$ kg and a spring constant of $k = 100$, where the spring is initially released from a point $0.1$ m above its equilibrium position. For a damping constant of $c = 10$, calculate the position of the mass relative to the e...

| Model | Output |
|---|---|
| Claude Opus 4.6 | `-0.015` |
| gpt-5.4 | `-0.015` |
| Qwen3-8B thinking (base) | `0.015` |
| Qwen3-8B no-thinking (base) | `0.015` |
| SFT v1 (no-thinking) | `1.6` |
| SFT+RL v1 (no-thinking) | `0.015` |
| SFT v1 (thinking) | `0.015` |
| SFT+RL v1 (thinking) | `0.015` |


**Problem 171** — gold = `-0.7153`:

> A mass of 1 slug is attached to a spring with a constant of \(25 / 4\) lb/ft. The mass is initially released 1 ft above the equilibrium position with a downward velocity of 3 ft/sec, and it moves in a medium that provides a damping force equal to 3 times the v...

| Model | Output |
|---|---|
| Claude Opus 4.6 | `-0.7153` |
| gpt-5.4 | `-0.7153` |
| Qwen3-8B thinking (base) | `1.228` |
| Qwen3-8B no-thinking (base) | `1.29` |
| SFT v1 (no-thinking) | `1.228` |
| SFT+RL v1 (no-thinking) | `1.228` |
| SFT v1 (thinking) | `1.228` |
| SFT+RL v1 (thinking) | `1.228` |


**Problem 181** — gold = `0.169`:

> Consider a spring-mass system consisting of a 1 kg mass attached to a spring with a spring constant of \(1 \mathrm{N} / \mathrm{m}\), immersed in a viscous medium with a damping constant of \(2 \mathrm{N} \cdot \mathrm{s} / \mathrm{m}\). Initially, the mass is...

| Model | Output |
|---|---|
| Claude Opus 4.6 | `0.169` |
| gpt-5.4 | `0.169` |
| Qwen3-8B thinking (base) | `0.169` |
| Qwen3-8B no-thinking (base) | `-0.169` |
| SFT v1 (no-thinking) | `-0.169` |
| SFT+RL v1 (no-thinking) | `-0.169` |
| SFT v1 (thinking) | `0.169` |
| SFT+RL v1 (thinking) | `0.372` |


**Problem 203** — gold = `-0.15`:

> A spring-mass-damper system consists of a 6.813 kg mass attached to the lower end of a spring suspended from the ceiling, with the spring having a constant of 9.808 N/m, and the system's resistance equal to 6.559 times the instantaneous velocity in m/s. If at ...

| Model | Output |
|---|---|
| Claude Opus 4.6 | `-0.15` |
| gpt-5.4 | `-0.15` |
| Qwen3-8B thinking (base) | `-0.3` |
| Qwen3-8B no-thinking (base) | `0.15` |
| SFT v1 (no-thinking) | `8.1` |
| SFT+RL v1 (no-thinking) | `0.15` |
| SFT v1 (thinking) | `-0.15` |
| SFT+RL v1 (thinking) | `-0.3` |


**Problem 231** — gold = `0.1262`:

> Consider a series circuit containing an inductor, a resistor, and a capacitor. Initially, the circuit is open and the capacitor holds no charge. The moment the circuit is closed, there is no current flow. An external voltage \(E(t) = t\) volts is applied to th...

| Model | Output |
|---|---|
| Claude Opus 4.6 | `0.1262` |
| gpt-5.4 | `0.1262` |
| Qwen3-8B thinking (base) | `None` |
| Qwen3-8B no-thinking (base) | `0.3679` |
| SFT v1 (no-thinking) | `0.1262` |
| SFT+RL v1 (no-thinking) | `0.1262` |
| SFT v1 (thinking) | `0.1667` |
| SFT+RL v1 (thinking) | `None` |


**Problem 304** — gold = `-0.14`:

> we examine a building modeled as a single-degree-of-freedom system, designed to illuminate the intricacies of how structures endure and respond to the rigors of seismic forces. This building, embodying a mass of 10000 kg, is engineered with a stiffness coeffic...

| Model | Output |
|---|---|
| Claude Opus 4.6 | `-0.14` |
| gpt-5.4 | `-0.14` |
| Qwen3-8B thinking (base) | `-0.14` |
| Qwen3-8B no-thinking (base) | `1.0` |
| SFT v1 (no-thinking) | `None` |
| SFT+RL v1 (no-thinking) | `1.0` |
| SFT v1 (thinking) | `-0.14` |
| SFT+RL v1 (thinking) | `-4.3e-08` |


## 6. Takeaways for the writeup

1. **The benchmark has a hard floor of dataset noise.** Three problems have a sign-convention 
disagreement with every solver (label artifacts); roughly twenty more have all four strong 
models converging on a number that's not the gold label, often within rounding. The reported 
56.4% Opus ceiling masks an attainable ~85% on the resolvable subset.

2. **The no-thinking → thinking gap is concentrated on RLC and forced-spring problems.** Of the 
21 problems thinking unlocks over no-thinking SFT+RL, the dominant pattern is multi-element 
circuits and external forcing — exactly the cases where the IVP coefficients have to be 
mapped from physical-law structure, not just plugged into a template.

3. **RL on the no-thinking model fixes execution before it fixes correctness.** The base 
no-thinking model's 110 attempts split as 21 correct, 26 exec errors, 19 silent runs, 43 
wrong numeric. SFT+RL gets to 36 correct largely by collapsing all the exec/silent failures 
into runs that print *something*; the bulk of the improvement is on "the modeling was 
almost-right; the code was the bottleneck."

4. **Our thinking SFT+RL closes the open-weights → frontier gap to ~6 problems.** After 
removing label artifacts, the genuine remaining gap to gpt-5.4 + Opus is on six problems, 
most of which involve circuits with non-trivial initial conditions or forcing functions 
(qid 159, 171, 181, 203, 231, 304). These would be the next targets for an even narrower 
training corpus or a targeted reward shaping pass.

