"""Side-by-side comparison: explicit-equation prose vs modeling-required prose.

For each (template, band, model) cell, computes the solve rate under
both prose styles and the gap (explicit - modeling). The headline output
is a markdown table answering: "How much does requiring the model to
derive the ODE from prose drop accuracy?"

Reads:
  results/hard_ode_<provider>_<model>/results.jsonl       (explicit prose)
  results/hard_ode_modeling_<provider>_<model>/results.jsonl  (modeling prose)

Writes:
  analysis/explicit_vs_modeling.md

The script is robust to running with only one model present (e.g. just
gpt-5.4) and to missing results dirs (those models simply don't appear
in the table).
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
OUT_PATH = ROOT / "analysis" / "explicit_vs_modeling.md"

MODELS = [
    ("opus_4_6",        "anthropic_claude-opus-4-6",          "Claude Opus 4.6"),
    ("gpt_5_4",         "openai_gpt-5-4",                     "gpt-5.4"),
    ("qwen3_thinking",  "tinker_Qwen-Qwen3-8B-thinking",      "Qwen3-8B thinking"),
    ("qwen3_no_think",  "tinker_Qwen-Qwen3-8B",               "Qwen3-8B no-thinking"),
    ("sft_no_think",    "tinker_qwen3-8b-sft-v1",             "SFT v1 (no-think)"),
    ("sft_rl_no_think", "tinker_qwen3-8b-sft-rl-v1",          "SFT+RL v1 (no-think)"),
    ("sft_thinking",    "tinker_qwen3-8b-sft-thinking-v1",    "SFT v1 (thinking)"),
    ("sft_rl_thinking", "tinker_qwen3-8b-sft-rl-thinking-v1", "SFT+RL v1 (thinking)"),
]

TEMPLATE_NAMES = [
    "pendulum_large_angle",
    "near_resonance_detuning",
    "discontinuous_forcing",
    "van_der_pol_stiff",
    "mathieu_parametric",
    "duffing_oscillator",
]

_SOURCE = re.compile(r"templates:([a-z_]+):band=([a-z_]+)(?::difficulty=([\d.]+))?")


def parse_template(source: str) -> tuple[str, str]:
    m = _SOURCE.search(source or "")
    if not m:
        return "unknown", "unknown"
    return m.group(1), m.group(2)


def load_dataset(name: str) -> dict[int, dict]:
    path = ROOT / "data" / "templates" / name
    rows = {}
    if not path.exists():
        return rows
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            rows[r["id"]] = r
    return rows


def load_results(slug: str) -> dict[int, dict] | None:
    path = RESULTS_DIR / slug / "results.jsonl"
    if not path.exists():
        return None
    out = {}
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            out[r["id"]] = r
    return out


def per_template(dataset: dict[int, dict], results: dict[int, dict]) -> dict[str, tuple[int, int]]:
    counts = {t: [0, 0] for t in TEMPLATE_NAMES}
    for qid, r in results.items():
        if qid not in dataset:
            continue
        tpl, _band = parse_template(dataset[qid].get("Source", ""))
        if tpl not in counts:
            continue
        counts[tpl][1] += 1
        if r.get("correct"):
            counts[tpl][0] += 1
    return {t: tuple(v) for t, v in counts.items()}


def main() -> None:
    dataset_explicit = load_dataset("hard_ode.jsonl")
    dataset_modeling = load_dataset("hard_ode_modeling.jsonl")

    if not dataset_modeling:
        print("Modeling dataset not found. Run:", file=sys.stderr)
        print("  python data/templates/generate.py --style modeling", file=sys.stderr)
        print("  python eval/build_hard_ode_dataset.py --style modeling", file=sys.stderr)
        sys.exit(1)

    rows_by_model = []
    for key, slug, label in MODELS:
        explicit_slug = f"hard_ode_{slug}"
        modeling_slug = f"hard_ode_modeling_{slug}"
        explicit = load_results(explicit_slug)
        modeling = load_results(modeling_slug)
        if explicit is None and modeling is None:
            continue
        rows_by_model.append({
            "label": label,
            "explicit": per_template(dataset_explicit, explicit) if explicit else None,
            "modeling": per_template(dataset_modeling, modeling) if modeling else None,
            "explicit_total": (
                sum(1 for r in explicit.values() if r.get("correct")) if explicit else None,
                len(explicit) if explicit else None,
            ),
            "modeling_total": (
                sum(1 for r in modeling.values() if r.get("correct")) if modeling else None,
                len(modeling) if modeling else None,
            ),
        })

    if not rows_by_model:
        print("No hard_ode_* or hard_ode_modeling_* results found.", file=sys.stderr)
        sys.exit(1)

    out: list[str] = []
    out.append("# Hard-ODE: Explicit Equation vs. Modeling-Required Prose\n")
    out.append("Same gold answers, two prose conditions. **Explicit** prose writes "
               "the ODE in the question text; **modeling** prose is Mamo-style "
               "natural language describing the physical situation, so the model "
               "must derive the ODE before solving. Same parameters, same gold; "
               "the only thing that changes is the prose. The headline gap "
               "(explicit − modeling) measures how much frontier accuracy is "
               "due to recognising the equation rather than solving it.\n")

    out.append("\n## 1. Headline accuracy (all 120 problems)\n")
    out.append("| Model | Explicit | Modeling | Δ (drop) |")
    out.append("|---|---|---|---|")
    for r in rows_by_model:
        e_c, e_t = r["explicit_total"]
        m_c, m_t = r["modeling_total"]
        e_str = f"{e_c}/{e_t} ({100*e_c/e_t:.1f}%)" if e_t else "—"
        m_str = f"{m_c}/{m_t} ({100*m_c/m_t:.1f}%)" if m_t else "—"
        if e_t and m_t:
            drop_pp = 100*e_c/e_t - 100*m_c/m_t
            drop_str = f"{drop_pp:+.1f} pp"
        else:
            drop_str = "—"
        out.append(f"| {r['label']} | {e_str} | {m_str} | {drop_str} |")
    out.append("")

    out.append("\n## 2. Per-template breakdown\n")
    for r in rows_by_model:
        if not (r["explicit"] and r["modeling"]):
            continue
        out.append(f"### {r['label']}\n")
        out.append("| Template | Explicit | Modeling | Δ |")
        out.append("|---|---|---|---|")
        for tpl in TEMPLATE_NAMES:
            e_c, e_t = r["explicit"].get(tpl, (0, 0))
            m_c, m_t = r["modeling"].get(tpl, (0, 0))
            e_str = f"{e_c}/{e_t} ({100*e_c/e_t:.0f}%)" if e_t else "—"
            m_str = f"{m_c}/{m_t} ({100*m_c/m_t:.0f}%)" if m_t else "—"
            if e_t and m_t:
                drop_pp = 100*e_c/e_t - 100*m_c/m_t
                drop_str = f"{drop_pp:+.0f} pp"
            else:
                drop_str = "—"
            out.append(f"| {tpl} | {e_str} | {m_str} | {drop_str} |")
        out.append("")

    out.append("\n## 3. Methodology\n")
    out.append("- Same 120 problems generated with seed=42; only `--style modeling` "
               "differs at prose-render time. Internal sampling, parameter values, "
               "and gold answers are bit-identical between the two runs.")
    out.append("- The explicit prose embeds the ODE in the question (e.g. "
               "`x'' + α·x + β·x³ = γ·cos(ω·t)`) and may also hint at numerical "
               "method choice (e.g. \"this system is stiff\").")
    out.append("- The modeling prose follows the Mamo voice: an engineer describing "
               "a physical situation in natural language, with no equations, "
               "leaving the modeling step (Newton's law, Kirchhoff's law, etc.) "
               "to the model.")
    out.append("- After an adversarial Codex review on 2026-04-30, the modeling "
               "prose for two templates was tightened to remove unintended "
               "shortcut hints: `near_resonance_detuning` now varies the mass "
               "(was fixed at 1 kg) and reports the forcing as a frequency in Hz "
               "rather than an angular frequency in rad/s; `van_der_pol_stiff` "
               "now describes the actuator force as a single signed-magnitude "
               "expression rather than a `|x|<1` / `|x|>1` case split (which "
               "the model sometimes parsed as too complex and then dropped the "
               "actuator term entirely, treating the system as a harmonic "
               "oscillator).")
    out.append("- A drop from 100% (explicit) to <100% (modeling) on the same "
               "problem isolates the model's *modeling* capability from its "
               "*solving* capability — both contribute to the deployed task, "
               "but they're separately measurable here.")
    out.append("")

    OUT_PATH.write_text("\n".join(out) + "\n")
    print(f"Wrote {OUT_PATH}", file=sys.stderr)


if __name__ == "__main__":
    main()
