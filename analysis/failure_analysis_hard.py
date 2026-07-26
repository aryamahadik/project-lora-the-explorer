"""Hard-ODE failure analysis (custom 6-template benchmark, 120 problems).

Reads `data/templates/hard_ode.jsonl` and the `results/hard_ode_*` directories,
builds a per-problem correctness matrix, and writes a markdown report. Unlike
the Mamo analysis, "universal failures" here are GENUINE model failures — gold
is machine-verified by construction (DOP853 + cross-method check), so the
"label artifact" sub-bucket does not exist.

Adds two slices the Mamo script doesn't have:
  - per-template solve-rate (the 6 hard categories)
  - per-difficulty solve-rate (parses `difficulty=` from Source field)

Skips models with no results directory; the script is robust to running before
all 8 models have finished. With only gpt-5.4 results present it produces a
single-model report.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARD_ODE_PATH = ROOT / "data" / "templates" / "hard_ode.jsonl"
RESULTS_DIR = ROOT / "results"
OUT_PATH = ROOT / "analysis" / "failure_analysis_hard.md"

MODELS = [
    ("opus_4_6",        "hard_ode_anthropic_claude-opus-4-6",          "Claude Opus 4.6"),
    ("gpt_5_4",         "hard_ode_openai_gpt-5-4",                     "gpt-5.4"),
    ("qwen3_thinking",  "hard_ode_tinker_Qwen-Qwen3-8B-thinking",      "Qwen3-8B thinking (base)"),
    ("qwen3_no_think",  "hard_ode_tinker_Qwen-Qwen3-8B",               "Qwen3-8B no-thinking (base)"),
    ("sft_no_think",    "hard_ode_tinker_qwen3-8b-sft-v1",             "SFT v1 (no-thinking)"),
    ("sft_rl_no_think", "hard_ode_tinker_qwen3-8b-sft-rl-v1",          "SFT+RL v1 (no-thinking)"),
    ("sft_thinking",    "hard_ode_tinker_qwen3-8b-sft-thinking-v1",    "SFT v1 (thinking)"),
    ("sft_rl_thinking", "hard_ode_tinker_qwen3-8b-sft-rl-thinking-v1", "SFT+RL v1 (thinking)"),
]

TEMPLATE_NAMES = [
    "pendulum_large_angle",
    "near_resonance_detuning",
    "discontinuous_forcing",
    "van_der_pol_stiff",
    "mathieu_parametric",
    "duffing_oscillator",
]

_SOURCE_TPL = re.compile(r"templates:([a-z_]+):band=([a-z_]+)(?::difficulty=([\d.]+))?")


def parse_source(source: str) -> tuple[str, str, float | None]:
    m = _SOURCE_TPL.search(source or "")
    if not m:
        return "unknown", "unknown", None
    name, band, diff = m.group(1), m.group(2), m.group(3)
    return name, band, float(diff) if diff is not None else None


def load_dataset() -> dict[int, dict]:
    rows = {}
    with HARD_ODE_PATH.open() as f:
        for line in f:
            row = json.loads(line)
            rows[row["id"]] = row
    return rows


def load_results(slug: str) -> dict[int, dict] | None:
    path = RESULTS_DIR / slug / "results.jsonl"
    if not path.exists():
        return None
    out = {}
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            out[row["id"]] = row
    return out


def parse_num(s):
    if s is None:
        return None
    try:
        return float(str(s).replace(",", "").strip())
    except (ValueError, TypeError):
        return None


def classify_error(row: dict) -> str:
    if row.get("correct"):
        return "correct"
    err, out, expected = row.get("error"), row.get("output"), row.get("expected")
    if err:
        e = err.lower()
        if "timeout" in e:
            return "timeout"
        if "no code" in e or "no python" in e:
            return "no_code"
        return "exec_error"
    if out is None or out == "":
        return "no_print"
    x, y = parse_num(out), parse_num(expected)
    if x is None or y is None:
        return "wrong_numeric"
    if y != 0 and abs(x + y) / max(abs(y), 1e-9) < 0.01:
        return "sign_flip"
    return "wrong_numeric"


def main() -> None:
    dataset = load_dataset()
    qids = sorted(dataset.keys())

    # Index every problem by template + band + difficulty.
    problem_meta = {}
    for qid, row in dataset.items():
        name, band, diff = parse_source(row.get("Source", ""))
        problem_meta[qid] = {"template": name, "band": band, "difficulty": diff}

    # Load results, skipping models that haven't been run yet.
    results = {}
    available = []
    for key, slug, label in MODELS:
        loaded = load_results(slug)
        if loaded is None:
            continue
        results[key] = loaded
        available.append((key, slug, label))
    if not available:
        print(f"No hard_ode_* results found under {RESULTS_DIR}/. Run the eval first.",
              file=sys.stderr)
        sys.exit(1)

    # Per-model overall accuracy.
    overall = {}
    for key, _slug, _label in available:
        correct = sum(1 for q in qids if (results[key].get(q) or {}).get("correct"))
        total = sum(1 for q in qids if q in results[key])
        overall[key] = (correct, total)

    # Per-model failure-mode breakdown.
    mode_counts = {key: {} for key, _, _ in available}
    for qid in qids:
        for key, _, _ in available:
            row = results[key].get(qid)
            if row is None:
                continue
            mode = classify_error(row)
            mode_counts[key][mode] = mode_counts[key].get(mode, 0) + 1

    # Per-template solve rate per model.
    per_template = {key: {t: [0, 0] for t in TEMPLATE_NAMES} for key, _, _ in available}
    for qid in qids:
        meta = problem_meta[qid]
        if meta["template"] not in TEMPLATE_NAMES:
            continue
        for key, _, _ in available:
            row = results[key].get(qid)
            if row is None:
                continue
            cell = per_template[key][meta["template"]]
            cell[1] += 1
            if row.get("correct"):
                cell[0] += 1

    # Per-difficulty bucket (rounded to 2 decimals).
    diff_buckets: dict[float, list[int]] = {}
    for qid in qids:
        d = problem_meta[qid]["difficulty"]
        if d is None:
            continue
        diff_buckets.setdefault(round(d, 2), []).append(qid)
    sorted_diffs = sorted(diff_buckets.keys())

    per_diff = {key: {d: [0, 0] for d in sorted_diffs} for key, _, _ in available}
    for d, ids in diff_buckets.items():
        for qid in ids:
            for key, _, _ in available:
                row = results[key].get(qid)
                if row is None:
                    continue
                cell = per_diff[key][round(d, 2)]
                cell[1] += 1
                if row.get("correct"):
                    cell[0] += 1

    # Universal failures (only meaningful with ≥3 models).
    universal_fail = []
    if len(available) >= 3:
        for qid in qids:
            anyone_right = any(
                (results[k].get(qid) or {}).get("correct") for k, _, _ in available
            )
            if not anyone_right and any(qid in results[k] for k, _, _ in available):
                universal_fail.append(qid)

    out: list[str] = []
    out.append("# Hard-ODE Failure Analysis (custom 6-template benchmark, 120 problems)\n")
    out.append("Six second-order ODE templates targeting capability frontiers where Mamo-style ")
    out.append("textbook problems saturate. **Gold answers are machine-verified by construction** ")
    out.append("(scipy `solve_ivp`/`DOP853` at rtol=1e-12, cross-checked with a second solver method ")
    out.append("at sample-time), so failures cannot be attributed to label errors.\n")

    out.append("\n## 1. Headline accuracy\n")
    out.append("| Model | Correct | Total | Accuracy |")
    out.append("|---|---|---|---|")
    for key, _slug, label in available:
        c, t = overall[key]
        acc = c / t if t else 0.0
        out.append(f"| {label} | {c} | {t} | {acc:.1%} |")
    out.append("")

    if len(available) >= 2:
        c_g, t_g = overall.get("gpt_5_4", (0, 0))
        c_o, t_o = overall.get("opus_4_6", (0, 0))
        if t_g or t_o:
            out.append(f"\nFrontier ceiling on this benchmark: gpt-5.4 = {c_g}/{t_g}, ")
            out.append(f"Opus 4.6 = {c_o}/{t_o}. Compare to ~85% on the corrected Mamo subset.\n")

    out.append("\n## 2. Per-template solve rate\n")
    cols = " | ".join(label for _, _, label in available)
    out.append(f"| Template | {cols} |")
    sep = " | ".join("---" for _ in available)
    out.append(f"|---|{sep}|")
    for tname in TEMPLATE_NAMES:
        cells = []
        for key, _, _ in available:
            c, t = per_template[key][tname]
            cells.append(f"{c}/{t} ({(c / t * 100 if t else 0):.0f}%)")
        out.append(f"| {tname} | {' | '.join(cells)} |")
    out.append("")

    out.append("\n## 3. Per-difficulty solve rate\n")
    out.append("Difficulty token comes from the `Source` field (`difficulty=<float>`) ")
    out.append("set by each template's band. Higher = expected-harder.\n")
    out.append(f"| Difficulty | {cols} |")
    out.append(f"|---|{sep}|")
    for d in sorted_diffs:
        cells = []
        for key, _, _ in available:
            c, t = per_diff[key][d]
            cells.append(f"{c}/{t} ({(c / t * 100 if t else 0):.0f}%)")
        out.append(f"| {d:.2f} | {' | '.join(cells)} |")
    out.append("")

    out.append("\n## 4. Per-model failure-mode breakdown\n")
    out.append("| Model | Correct | Wrong: numeric | Sign-flip | Exec error | Timeout | No print |")
    out.append("|---|---|---|---|---|---|---|")
    for key, _, label in available:
        m = mode_counts[key]
        out.append(
            f"| {label} | {m.get('correct',0)} | {m.get('wrong_numeric',0)} | "
            f"{m.get('sign_flip',0)} | {m.get('exec_error',0)} | "
            f"{m.get('timeout',0)} | {m.get('no_print',0)} |"
        )
    out.append("")
    out.append("Note: a `sign_flip` here usually means the model got the magnitude right but ")
    out.append("flipped the sign — a real reasoning error, not a label-convention dispute, ")
    out.append("because the prose specifies the convention unambiguously.\n")

    if universal_fail:
        out.append(f"\n## 5. Universal failures ({len(universal_fail)} problems)\n")
        out.append("Every available model misses these. **Unlike Mamo, these are not label artifacts** — ")
        out.append("gold is solver-derived. They are genuine capability ceilings.\n")
        sample = universal_fail[:8]
        for qid in sample:
            prob = dataset[qid]
            meta = problem_meta[qid]
            out.append(
                f"\n**Problem {qid}** ({meta['template']} / band={meta['band']} / "
                f"difficulty={meta['difficulty']}) — gold = `{prob['Answer']}`:"
            )
            out.append(f"> {prob['Question'][:280]}{'...' if len(prob['Question']) > 280 else ''}\n")
            out.append("| Model | Output |")
            out.append("|---|---|")
            for key, _, label in available:
                row = results[key].get(qid) or {}
                o = row.get("output")
                o_str = (str(o)[:80]) if o is not None else f"({row.get('error') or 'no output'})"
                out.append(f"| {label} | `{o_str}` |")
            out.append("")
        if len(universal_fail) > len(sample):
            out.append(f"\n... and {len(universal_fail) - len(sample)} more.\n")

    out.append("\n## 6. Methodology notes\n")
    out.append("- **No label-error class.** Gold for every problem is computed by SciPy `solve_ivp` ")
    out.append("at rtol=1e-12 and cross-checked against an independent solver method (e.g., DOP853 vs ")
    out.append("Radau) at sample-generation time. Instances where the two methods disagree are ")
    out.append("rejected before the answer is recorded. Failures here therefore reflect model ")
    out.append("capability, not benchmark noise.")
    out.append("- **Difficulty is templated, not editorial.** Each band's difficulty score (e.g. ")
    out.append("`near_separatrix=0.95`) is set by template structure, not selected post-hoc to ")
    out.append("amplify the gap. Sweeping the difficulty knob produces a continuous solve-rate curve.")
    out.append("- **Reproducibility.** `python data/templates/generate.py --n 20 --seed 42` followed by ")
    out.append("`python eval/build_hard_ode_dataset.py` regenerates the exact 120 problems used here.")
    out.append("")

    OUT_PATH.write_text("\n".join(out) + "\n")
    print(f"Wrote {OUT_PATH}", file=sys.stderr)


if __name__ == "__main__":
    main()
