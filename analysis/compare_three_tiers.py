"""Three-tier hard-ODE comparison: Mamo / hard / extreme × explicit / modeling.

Reads results dirs for whichever tiers exist on disk and produces a
single markdown report with the headline staircase (saturated → 92%
→ ?) plus per-template breakdowns within each tier. Robust to missing
runs.

Reads:
  results/ode_<provider>_<model>/results.jsonl                (Mamo, optional)
  results/hard_ode_<provider>_<model>/results.jsonl           (tier-2 explicit)
  results/hard_ode_modeling_<provider>_<model>/results.jsonl  (tier-2 modeling)
  results/hard_ode_extreme_<provider>_<model>/results.jsonl   (tier-3 explicit)
  results/hard_ode_extreme_modeling_<provider>_<model>/results.jsonl

Writes:
  analysis/three_tier_comparison.md
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
OUT_PATH = ROOT / "analysis" / "three_tier_comparison.md"

MODELS = [
    ("opus_4_6",          "anthropic_claude-opus-4-6", "Claude Opus 4.6"),
    ("gpt_5_4",           "openai_gpt-5-4",            "gpt-5.4"),
    ("qwen3_thinking",    "tinker_Qwen-Qwen3-8B-thinking", "Qwen3-8B thinking"),
    ("qwen3_no_think",    "tinker_Qwen-Qwen3-8B",      "Qwen3-8B no-thinking"),
    ("sft_v1_no_think",   "tinker_qwen3-8b-sft-v1",    "Qwen3-8B + SFT v1 (no-thinking)"),
    ("sftrl_v1_no_think", "tinker_qwen3-8b-sft-rl-v1", "Qwen3-8B + SFT+RL v1 (no-thinking)"),
    ("sftrl_v1_thinking", "tinker_qwen3-8b-sft-rl-thinking-v1", "Qwen3-8B + SFT+RL v1 (thinking)"),
    ("sft_v2_no_think",   "tinker_qwen3-8b-sft-v2",    "Qwen3-8B + SFT v2 (no-thinking; Mamo+ODEbench)"),
]

TIER2_TEMPLATES = [
    "pendulum_large_angle",
    "near_resonance_detuning",
    "discontinuous_forcing",
    "van_der_pol_stiff",
    "mathieu_parametric",
    "duffing_oscillator",
]

TIER3_TEMPLATES = [
    "stiff_robertson",
    "inverse_parameter",
    "eigenvalue_shooting",
    "painleve_ii",
    "constrained_pendulum_dae",
]

_SOURCE = re.compile(r"templates:([a-z_]+):")


def _parse_template(source: str) -> str:
    m = _SOURCE.search(source or "")
    return m.group(1) if m else "unknown"


def _load_jsonl(path: Path, filter_fn=None) -> dict[int, dict]:
    if not path.exists():
        return {}
    rows: dict[int, dict] = {}
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            if filter_fn is not None and not filter_fn(r):
                continue
            rows[r["id"]] = r
    return rows


# Mamo result dirs hold all problem types (first-order, second-order,
# systems). For a fair "Mamo" headline that's comparable across models,
# we restrict to the 110-problem second-order split — that's the slice
# every model in MODELS has been run against.
def _is_second_order(r: dict) -> bool:
    return r.get("type") == "second_order_equation"


def _tier_breakdown(
    dataset: dict[int, dict], results: dict[int, dict],
    template_names: list[str],
) -> dict[str, tuple[int, int]]:
    counts = {t: [0, 0] for t in template_names}
    for qid, r in results.items():
        if qid not in dataset:
            continue
        tpl = _parse_template(dataset[qid].get("Source", ""))
        if tpl not in counts:
            continue
        counts[tpl][1] += 1
        if r.get("correct"):
            counts[tpl][0] += 1
    return {t: tuple(v) for t, v in counts.items()}


def _totals(results: dict[int, dict]) -> tuple[int, int]:
    return (
        sum(1 for r in results.values() if r.get("correct")),
        len(results),
    )


def _pct(c: int, t: int) -> str:
    if t == 0:
        return "—"
    return f"{c}/{t} ({100 * c / t:.1f}%)"


def _drop(c1: int, t1: int, c2: int, t2: int) -> str:
    if t1 == 0 or t2 == 0:
        return "—"
    return f"{100 * c1 / t1 - 100 * c2 / t2:+.1f} pp"


def main() -> None:
    dataset_t2_e = _load_jsonl(ROOT / "data" / "templates" / "hard_ode.jsonl")
    dataset_t2_m = _load_jsonl(ROOT / "data" / "templates" / "hard_ode_modeling.jsonl")
    dataset_t3_e = _load_jsonl(ROOT / "data" / "templates" / "hard_ode_extreme.jsonl")
    dataset_t3_m = _load_jsonl(ROOT / "data" / "templates" / "hard_ode_extreme_modeling.jsonl")

    rows_by_model = []
    for key, slug, label in MODELS:
        runs = {
            # Mamo run dirs hold mixed problem types. Filter to the
            # 110-problem second-order split so models with full Mamo
            # runs (e.g. gpt-5.4 covers 346 problems) compare like-for-
            # like with models that only ran the second-order subset.
            "mamo":     _load_jsonl(RESULTS_DIR / f"ode_{slug}" / "results.jsonl", _is_second_order),
            "t2_e":     _load_jsonl(RESULTS_DIR / f"hard_ode_{slug}" / "results.jsonl"),
            "t2_m":     _load_jsonl(RESULTS_DIR / f"hard_ode_modeling_{slug}" / "results.jsonl"),
            "t3_e":     _load_jsonl(RESULTS_DIR / f"hard_ode_extreme_{slug}" / "results.jsonl"),
            "t3_m":     _load_jsonl(RESULTS_DIR / f"hard_ode_extreme_modeling_{slug}" / "results.jsonl"),
        }
        if not any(runs.values()):
            continue
        rows_by_model.append({"label": label, "runs": runs})

    if not rows_by_model:
        print("No results found — nothing to compare.", file=sys.stderr)
        sys.exit(1)

    out: list[str] = []
    out.append("# Three-tier ODE benchmark comparison\n")
    out.append(
        "Same gold answers, three tiers of difficulty × two prose styles. "
        "**Mamo** is the original textbook ODE benchmark. **Hard** = the "
        "6-template second-order family with stiff/discontinuous/parametric "
        "edge cases. **Extreme** = problem classes that defeat forward-IVP "
        "shortcuts (stiff method-selection, inverse parameter via root-find, "
        "BVP eigenvalue via shooting). Within each tier, **explicit** prose "
        "embeds the ODE; **modeling** prose forces derivation from physical "
        "language."
    )

    out.append("\n## 1. Headline staircase\n")
    out.append("| Model | Mamo | Hard expl | Hard model | Extreme expl | Extreme model |")
    out.append("|---|---|---|---|---|---|")
    for r in rows_by_model:
        runs = r["runs"]
        cells = [
            _pct(*_totals(runs["mamo"])),
            _pct(*_totals(runs["t2_e"])),
            _pct(*_totals(runs["t2_m"])),
            _pct(*_totals(runs["t3_e"])),
            _pct(*_totals(runs["t3_m"])),
        ]
        out.append(f"| {r['label']} | {' | '.join(cells)} |")
    out.append("")

    out.append(
        "\nReading the staircase rows reveals three distinct stories at "
        "different scales:\n"
        "\n"
        "* **Frontier models behave very differently on tier 3.** "
        "Claude Opus 4.6 retains 92/100 (92%) under modeling prose on the "
        "extreme tier — only a 3 pp drop from explicit. gpt-5.4 falls from "
        "87% to 73% (−14 pp), driven almost entirely by two templates: "
        "`eigenvalue_shooting` (100% → 30% under modeling) and "
        "`constrained_pendulum_dae` (40% / 35%). On those same two "
        "templates Claude scores 95% / 85%. The collapse is not a property "
        "of the problem class; it is a property of *gpt-5.4's particular "
        "modeling priors*.\n"
        "* **The 8B model story is dominated by Robertson.** Qwen3-8B "
        "no-thinking (and its SFT and SFT+RL variants) saturate the "
        "stiff-chemistry template under explicit prose (rate equations "
        "given) but score 0–10% under modeling prose, where the prose "
        "describes three reactions in chemist's language and asks for a "
        "species concentration. The 8B can solve a stiff system if handed "
        "the equations; it cannot derive them from word problems.\n"
        "* **SFT v2 is the cleanest demonstration of explicit↔modeling "
        "negative transfer.** SFT v2 distills gpt-5.4 onto Mamo "
        "first-order/systems + 114 ODEbench problems whose prose embeds "
        "dx/dt explicitly. Result: it is the **best 8B variant on every "
        "explicit cell** (Mamo +0.9, T2 expl +6.7, T3 expl +11.0 vs SFT+RL "
        "v1) but **catastrophically the worst on modeling prose** "
        "(T3 modeling 4/100 = 4.0%, below base Qwen3-8B's 16/100). The "
        "single-template view is even sharper: SFT v2 saturates "
        "`painleve_ii` explicit at 20/20 but goes 0/20 on `painleve_ii` "
        "modeling — a −95 pp drop on a template SFT+RL v1 had at 19/20 "
        "modeling. The training distribution rewarded extracting an "
        "already-written equation from prose; modeling prompts that "
        "withhold the equation now trigger near-total failure. *Format* "
        "diversity (explicit-equation prose vs derive-from-physics prose) "
        "was load-bearing in a way *content* diversity (different "
        "physical systems) was not.\n"
    )

    out.append("\n## 2. Modeling-prose drops within each tier\n")
    out.append("Δ = explicit − modeling, in percentage points (positive = "
               "modeling prose hurts).\n")
    out.append("| Model | Hard Δ | Extreme Δ |")
    out.append("|---|---|---|")
    for r in rows_by_model:
        runs = r["runs"]
        c2e, t2e = _totals(runs["t2_e"])
        c2m, t2m = _totals(runs["t2_m"])
        c3e, t3e = _totals(runs["t3_e"])
        c3m, t3m = _totals(runs["t3_m"])
        out.append(
            f"| {r['label']} | {_drop(c2e, t2e, c2m, t2m)} | "
            f"{_drop(c3e, t3e, c3m, t3m)} |"
        )
    out.append(
        "\nThe row-by-row pattern surfaces three findings:\n"
        "\n"
        "1. **Prose-dependent vs prose-independent failures are "
        "model-specific.** gpt-5.4 has a 70 pp prose-dependent collapse "
        "on `eigenvalue_shooting` and a near-zero gap with low absolute "
        "score on `constrained_pendulum_dae`. Neither failure mode shows "
        "up on Claude Opus 4.6, which scores 95% / 85% on those same "
        "templates. So the *modeling-tax floor* — the level beyond which "
        "more SFT/RL of the same kind cannot help — is *higher than gpt-"
        "5.4* but *lower than Claude Opus*. The headline tax in the "
        "literature ('modeling drops accuracy 10–15 pp') seems to be "
        "averaging two regimes that disagree by a factor of five.\n"
        "\n"
        "2. **On tier 2, the tax is essentially zero for frontier models.** "
        "After the prose-tightening pass on `near_resonance_detuning` "
        "(mass varies, forcing in Hz instead of rad/s) and "
        "`van_der_pol_stiff` (single-formula phrasing, no |x|<1/|x|>1 "
        "case-split), gpt-5.4 ties at 97.5% / 97.5% and Claude Opus "
        "actually scores higher under modeling prose (94.2% vs 86.7%). "
        "What looked like an 8 pp tier-2 modeling tax on un-tightened "
        "prose was mostly prose ambiguity — when the actuator is split "
        "into two cases the model gives up on the term entirely.\n"
        "\n"
        "3. **For the 8B model, the modeling tax is +20 pp on tier 3, "
        "concentrated on Robertson.** Qwen3-8B no-thinking goes from 36% "
        "tier-3-explicit to 16% tier-3-modeling. The driver is "
        "`stiff_robertson` (35% explicit → 10% modeling) where the model "
        "can't translate chemist-style prose into the rate equations. "
        "Painlevé II is the second-largest contributor (saturated "
        "explicit; 45% modeling).\n"
    )

    out.append("\n## 3. Extreme-tier per-template breakdown\n")
    for r in rows_by_model:
        runs = r["runs"]
        if not (runs["t3_e"] or runs["t3_m"]):
            continue
        out.append(f"### {r['label']}\n")
        out.append("| Template | Explicit | Modeling | Δ |")
        out.append("|---|---|---|---|")
        b_e = _tier_breakdown(dataset_t3_e, runs["t3_e"], TIER3_TEMPLATES) if runs["t3_e"] else {t: (0, 0) for t in TIER3_TEMPLATES}
        b_m = _tier_breakdown(dataset_t3_m, runs["t3_m"], TIER3_TEMPLATES) if runs["t3_m"] else {t: (0, 0) for t in TIER3_TEMPLATES}
        for tpl in TIER3_TEMPLATES:
            ce, te = b_e[tpl]
            cm, tm = b_m[tpl]
            out.append(
                f"| {tpl} | {_pct(ce, te)} | {_pct(cm, tm)} | {_drop(ce, te, cm, tm)} |"
            )
        out.append("")

    out.append("\n## 4. Tier-3 problem classes\n")
    out.append(
        "- **`stiff_robertson`** — Robertson chemical kinetics (3 species, "
        "stiffness ratio ~10⁹). Explicit prose omits the giveaway \"this "
        "is stiff\" hint and gives the rate equations directly. Modeling "
        "prose describes three reactions in chemist's language with "
        "per-species mass-balance clauses, leaving the model to assemble "
        "the ODE system. The dominant failure mode here is method "
        "selection (default RK45 silently produces garbage on stiff "
        "systems, while Radau / BDF converge cleanly)."
    )
    out.append(
        "- **`inverse_parameter`** — given a linear + cubic damped "
        "oscillator and a single observation x(T) = x_obs, recover the "
        "damping coefficient β. Cubic term defeats any closed-form, so a "
        "correct solution wraps a forward IVP solver in a 1-D root finder "
        "(brentq, secant, or shooting). The dominant failure mode is "
        "bracket selection: too-narrow brackets miss the true β, "
        "too-wide brackets land on spurious zero-crossings."
    )
    out.append(
        "- **`eigenvalue_shooting`** — pinned-pinned column with non-"
        "uniform EI(x) under axial compression; smallest buckling load is "
        "the smallest eigenvalue of a Sturm-Liouville BVP. `scipy.solve_"
        "bvp` doesn't handle the unknown-eigenvalue case. A correct "
        "solution shoots from one end (forward IVP with y(0)=0, y'(0)=1) "
        "and root-finds on P such that y(L) = 0. **gpt-5.4 saturates "
        "this template under explicit prose (100%) but collapses to "
        "30% under modeling prose** — the failure is method selection "
        "(over-fine sweeps that time out, missed first eigenvalues) "
        "triggered by the prose framing as a physical column rather "
        "than a BVP eigenvalue. Claude Opus does *not* show this "
        "collapse (85% / 95%), and Qwen3-8B base solves a few cases "
        "(35%) under explicit prose but goes to 0 under modeling. The "
        "2nd-order moment-balance form `EI(x) y'' + Py = 0` used here "
        "is exact for pinned-pinned BCs (Timoshenko-Gere), not an "
        "approximation."
    )
    out.append(
        "- **`painleve_ii`** — second Painlevé transcendent "
        "y'' = 2y³ + ty + α, whose general solutions are non-elementary "
        "and have movable poles. Modeling prose frames the dynamics as "
        "a unit-mass particle in the time-dependent potential "
        "U(y, t) = −y⁴/2 − ty²/2 − αy. gpt-5.4 saturates both prose "
        "styles — `solve_ivp` adapts step size near pole-free regions "
        "and the potential-to-Newton derivation is a single line. "
        "Included as a 'is the equation form alone enough to defeat?' "
        "control: it is not."
    )
    out.append(
        "- **`constrained_pendulum_dae`** — index-3 differential-"
        "algebraic system: rigid-rod pendulum in Cartesian coordinates, "
        "asks for rod tension T = L·λ at the query time. scipy has no "
        "DAE solver, and the most natural angular reformulation requires "
        "the model to (a) recognize the constraint as a circle, "
        "(b) convert Cartesian initial conditions to (θ_0, θ'_0), and "
        "(c) derive T = L·θ'² + g·cos(θ) from the dynamics — three "
        "places where dropped factors / wrong signs land. The two "
        "frontier models behave very differently here: Claude Opus 4.6 "
        "scores 95% explicit / 85% modeling, while gpt-5.4 scores 40% / "
        "35% — i.e. gpt-5.4 botches the derivation regardless of prose "
        "framing while Claude does not. The 8B variants are at 0% on "
        "this template under both prose styles."
    )
    out.append(
        "\nSee section 3 for per-template counts; the per-failure-mode "
        "breakdown is in `results/hard_ode_extreme_*` code/error logs."
    )
    out.append("")

    OUT_PATH.write_text("\n".join(out) + "\n")
    print(f"Wrote {OUT_PATH}", file=sys.stderr)


if __name__ == "__main__":
    main()
