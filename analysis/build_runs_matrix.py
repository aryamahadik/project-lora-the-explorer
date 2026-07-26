"""Build the comprehensive matrix of all model variants × all eval cells.

Walks results/ and emits analysis/all_runs_matrix.md with one row per
model variant and one column per benchmark cell:

  - Mamo (110 second-order subset, filtered at load time from the 346-row
    full Mamo benchmark — every model has been run against this slice)
  - Synthetic 2nd-order (the 7-template set, count varies by run because
    later runs include the pendulum reruns)
  - Tier-2 explicit / modeling (the 6 hard-ODE templates × 20)
  - Tier-3 explicit / modeling (the 5 extreme templates × 20)

Adds a "non-staircase" appendix for SciBench/ODEbench/LP/.PRE_*/.PARTIAL_*
runs that don't slot into the headline matrix.
"""
from __future__ import annotations

import json
import os
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def count_jsonl(path: Path, type_filter: str | None = None):
    if not path.exists():
        return None
    correct = total = 0
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if type_filter and r.get("type") != type_filter:
            continue
        total += 1
        if r.get("correct"):
            correct += 1
    return (correct, total) if total else None


def fmt(ct):
    if ct is None:
        return "—"
    c, t = ct
    return f"{c}/{t} ({100*c/t:.1f}%)"


def gather(slug, mamo_slug=None, synth_slug=None):
    mamo_slug = mamo_slug or slug
    synth_slug = synth_slug or slug
    return OrderedDict([
        ("Mamo (2nd-order)",   count_jsonl(RES / f"ode_{mamo_slug}" / "results.jsonl",  "second_order_equation")),
        ("Synthetic 2nd-order", count_jsonl(RES / f"synthetic_2nd_{synth_slug}" / "results.jsonl")),
        ("Tier-2 explicit",     count_jsonl(RES / f"hard_ode_{slug}" / "results.jsonl")),
        ("Tier-2 modeling",     count_jsonl(RES / f"hard_ode_modeling_{slug}" / "results.jsonl")),
        ("Tier-3 explicit",     count_jsonl(RES / f"hard_ode_extreme_{slug}" / "results.jsonl")),
        ("Tier-3 modeling",     count_jsonl(RES / f"hard_ode_extreme_modeling_{slug}" / "results.jsonl")),
    ])


GROUPS = [
    ("Frontier", [
        ("Claude Opus 4.6", "anthropic_claude-opus-4-6", None, "claude-opus-4-6"),
        ("Claude Sonnet 4.6", "anthropic_claude-sonnet-4-6", None, None),
        ("gpt-5.4", "openai_gpt-5-4", None, "gpt-5-4"),
    ]),
    ("Open-weights base (no fine-tune)", [
        ("Qwen3-8B no-thinking", "tinker_Qwen-Qwen3-8B", None, "qwen3-8b"),
        ("Qwen3-8B thinking",    "tinker_Qwen-Qwen3-8B-thinking", None, "qwen3-8b-thinking"),
        ("Llama-3.1-8B-Instruct", "tinker_meta-llama-Llama-3-1-8B-Instruct", None, None),
    ]),
    ("Fine-tuned v1 (Mamo first-order/systems only)", [
        ("Qwen3-8B + SFT v1 (no-think)",       "tinker_qwen3-8b-sft-v1",             None, "sft-v1"),
        ("Qwen3-8B + SFT v1 (thinking)",       "tinker_qwen3-8b-sft-thinking-v1",    None, "sft-thinking-v1"),
        ("Qwen3-8B + RL v1 (no SFT prior)",    "tinker_qwen3-8b-rl-v1",              None, None),
        ("Qwen3-8B + SFT+RL v1 (no-think)",    "tinker_qwen3-8b-sft-rl-v1",          None, "sft-rl-v1"),
        ("Qwen3-8B + SFT+RL v1 (thinking)",    "tinker_qwen3-8b-sft-rl-thinking-v1", None, "sft-rl-thinking-v1"),
    ]),
    ("Fine-tuned v2 (Mamo first-order/systems + ODEbench)", [
        ("Qwen3-8B + SFT v2 (no-think)",       "tinker_qwen3-8b-sft-v2",             None, "sft-v2"),
        ("Qwen3-8B + RL v2 (no SFT prior)",    "tinker_qwen3-8b-rl-v2",              None, None),
        ("Qwen3-8B + SFT+RL v2 (no-think)",    "tinker_qwen3-8b-sft-rl-v2",          None, None),
    ]),
    ("RL hyperparameter ablations (Mamo + synth 2nd only)", [
        ("Qwen3-8B + RL dense reward",         "tinker_qwen3-8b-rl-dense",      None, None),
        ("Qwen3-8B + SFT+RL @ step 25",        "tinker_qwen3-8b-sft-rl-25",     None, None),
        ("Qwen3-8B + SFT+RL @ step 50",        "tinker_qwen3-8b-sft-rl-50",     None, None),
        ("Qwen3-8B + SFT+RL @ step 100",       "tinker_qwen3-8b-sft-rl-100",    None, None),
        ("Qwen3-8B + SFT+RL kl=0.30",          "tinker_qwen3-8b-sft-rl-30kl",   None, None),
        ("Qwen3-8B + SFT+RL kl=0.90 (v2)",     "tinker_qwen3-8b-sft-rl-90kl-v2", None, None),
        ("Qwen3-8B + SFT+RL seed=1",           "tinker_qwen3-8b-sft-rl-seed1",  None, None),
        ("Qwen3-8B + SFT+RL seed=2",           "tinker_qwen3-8b-sft-rl-seed2",  None, None),
    ]),
    ("Curriculum / DPO ablations", [
        ("Qwen3-8B + DPO v1 (from base, β=0.1)",     "tinker_qwen3-8b-dpo-v1", None, None),
        ("Qwen3-8B + DPO from SFT v1 prior (β=0.01)", "tinker_qwen3-8b-dpo-sftprior-v1", None, None),
        ("Qwen3-8B + SFT+RL 1st-order only → 2nd",   "tinker_qwen3-8b-sft-rl-first-order-only-second-order", None, None),
        ("Qwen3-8B + SFT+RL 1st-order only → sys",   "tinker_qwen3-8b-sft-rl-first-order-only-system", None, None),
    ]),
]


def main() -> None:
    out = ["# All eval runs — comprehensive matrix\n"]
    out.append("Each row is one model variant. Each column is one benchmark cell. `c/t (pct)` reads as \"correct / attempted (accuracy)\".\n")
    out.append("- **Mamo** = 110 second-order problems out of the full 346-row Mamo benchmark (filtered at load time).")
    out.append("- **Synthetic 2nd-order** = the synthetic 2nd-order eval (count is /150 for original runs and /220 for runs that include pendulum_small_angle reruns; mismatch reflects whether the run was done before or after the pendulum linearization fix).")
    out.append("- **Tier-2** = 6 hard templates × 20 instances = 120 (pendulum_large_angle, near_resonance_detuning, discontinuous_forcing, van_der_pol_stiff, mathieu_parametric, duffing_oscillator).")
    out.append("- **Tier-3** = 5 extreme templates × 20 = 100 (stiff_robertson, inverse_parameter, eigenvalue_shooting, painleve_ii, constrained_pendulum_dae).")
    out.append("- **explicit** = ODE handed to the model in prose. **modeling** = prose describes the physics, model derives the ODE.\n")

    cols = ["Model", "Mamo (2nd)", "Synth 2nd", "T2 expl", "T2 model", "T3 expl", "T3 model"]
    for group_name, models in GROUPS:
        out.append(f"## {group_name}\n")
        out.append("| " + " | ".join(cols) + " |")
        out.append("|" + "|".join("---" for _ in cols) + "|")
        for display, slug, mamo_override, synth_override in models:
            row = gather(slug, mamo_override, synth_override)
            out.append("| " + display + " | " + " | ".join(fmt(v) for v in row.values()) + " |")
        out.append("")

    # Non-staircase appendix
    covered = set()
    for _, models in GROUPS:
        for _, slug, mamo_o, synth_o in models:
            covered.update([slug, mamo_o, synth_o])
    extras = []
    for d in sorted(os.listdir(RES)):
        if not (RES / d / "results.jsonl").exists():
            continue
        is_staircase = any(
            d == f"ode_{s}" or d == f"synthetic_2nd_{s}"
            or d == f"hard_ode_{s}" or d == f"hard_ode_modeling_{s}"
            or d == f"hard_ode_extreme_{s}" or d == f"hard_ode_extreme_modeling_{s}"
            for s in covered if s
        )
        if not is_staircase:
            extras.append(d)

    if extras:
        out.append("## Other / non-staircase runs\n")
        out.append("| Run dir | correct/total |")
        out.append("|---|---|")
        for d in extras:
            ct = count_jsonl(RES / d / "results.jsonl")
            out.append(f"| `{d}` | {fmt(ct)} |")
        out.append("")

    out_path = ROOT / "analysis" / "all_runs_matrix.md"
    out_path.write_text("\n".join(out))
    print(f"Wrote {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
