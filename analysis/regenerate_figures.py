"""Regenerate all README figures from the current results/.

Produces:
  figures/1_frontier_gpt54_mamo_splits.png
  figures/2_second_order_110_model_comparison.png
  figures/3_sft_rl_composition.png
  figures/4_sft_data_quantity_ablation.png
  figures/5_gap_to_frontier.png
  figures/6_negative_transfer_first_order_only.png
  figures/7_rl_vs_dpo_from_base.png
  figures/8_thinking_base_vs_sftrl_thinking.png  (new — post-eval reframe)

All numbers are post-Mamo-audit and post all evaluation runs as of 2026-05-02.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

# Consistent palette
C_FRONTIER = "#0B2545"     # navy for frontier
C_BASE = "#8E8E93"         # grey for open-weights base
C_OURS = "#1F77B4"         # blue for our runs (no-thinking)
C_OURS_THINK = "#2E86AB"   # darker blue for thinking
C_DPO = "#9333EA"          # purple for DPO
C_FAIL = "#D7263D"         # red for negative results
C_HIGHLIGHT = "#F18F01"    # orange for headline

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ---- helpers ----------------------------------------------------------------

def load_summary(slug: str, cell: str = "ode") -> dict | None:
    """Load summary.json for a given results dir; cell="ode" for Mamo, else hard_ode_*."""
    if cell == "ode":
        p = RESULTS / f"ode_{slug}" / "summary.json"
    else:
        p = RESULTS / f"{cell}_{slug}" / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def mamo_2nd_pct(slug: str) -> float | None:
    """Mamo 2nd-order accuracy, computed from results.jsonl with type filter."""
    p = RESULTS / f"ode_{slug}" / "results.jsonl"
    if not p.exists():
        return None
    c = t = 0
    for line in p.open():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("type") != "second_order_equation":
            continue
        t += 1
        if r.get("correct"):
            c += 1
    return 100 * c / t if t else None


def cell_pct(slug: str, cell: str) -> float | None:
    s = load_summary(slug, cell)
    if s is None or s.get("total", 0) == 0:
        return None
    return 100 * s["correct"] / s["total"]


def annotate_bars(ax, bars, fmt="{:.1f}%", offset=0.5):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + offset, fmt.format(h),
                ha="center", va="bottom", fontsize=9)


# ---- figure 1: gpt-5.4 on Mamo splits + LP ---------------------------------

def fig1_frontier_splits():
    p = RESULTS / "ode_openai_gpt-5-4" / "results.jsonl"
    by_type = {}  # type -> [n_correct, n_total, n_executable]
    for line in p.open():
        r = json.loads(line)
        t = r["type"]
        if t not in by_type:
            by_type[t] = [0, 0, 0]
        by_type[t][1] += 1
        if r.get("correct"):
            by_type[t][0] += 1
        if r.get("error") is None:
            by_type[t][2] += 1

    # LP results too
    lp_easy = RESULTS / "lp_easy_lp_openai_gpt-5-4" / "results.jsonl"
    lp_complex = RESULTS / "lp_complex_lp_openai_gpt-5-4" / "results.jsonl"
    splits = [
        ("ODE\nfirst-order", "first_order_equation"),
        ("ODE\nsystem", "system_equation"),
        ("ODE 2nd-order\n(post-audit)", "second_order_equation"),
        ("LP easy", "_lp_easy"),
        ("LP complex", "_lp_complex"),
    ]

    def lp_stats(path):
        c = t = e = 0
        if not path.exists():
            return c, t, e
        for line in path.open():
            r = json.loads(line)
            t += 1
            if r.get("correct"):
                c += 1
            if r.get("error") is None:
                e += 1
        return c, t, e

    correct = []
    executable = []
    labels = []
    for label, key in splits:
        if key.startswith("_lp_"):
            path = lp_easy if key == "_lp_easy" else lp_complex
            c, t, e = lp_stats(path)
        else:
            c, t, e = by_type.get(key, [0, 0, 0])
        if t == 0:
            continue
        labels.append(label)
        correct.append(100 * c / t)
        executable.append(100 * e / t)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(labels))
    w = 0.38
    b1 = ax.bar(x - w / 2, executable, w, label="Executable rate", color=C_BASE, alpha=0.7)
    b2 = ax.bar(x + w / 2, correct, w, label="Semantic accuracy", color=C_FRONTIER)
    annotate_bars(ax, b1, offset=1.5)
    annotate_bars(ax, b2, offset=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Percent")
    ax.set_ylim(0, 110)
    ax.set_title("gpt-5.4 zero-shot on Mamo: executable vs semantically correct")
    ax.legend(loc="lower left")
    fig.savefig(FIG_DIR / "1_frontier_gpt54_mamo_splits.png")
    plt.close(fig)
    print("  fig 1 ✓")


# ---- figure 2: three-way comparison on Mamo 2nd-order -----------------------

def fig2_three_way():
    rows = [
        ("Llama-3.1-8B\n(floor)", "tinker_meta-llama-Llama-3-1-8B-Instruct", C_FAIL),
        ("Qwen3-8B\nbase (no-think)", "tinker_Qwen-Qwen3-8B", C_BASE),
        ("+ SFT+RL v1\n(no-think)", "tinker_qwen3-8b-sft-rl-v1", C_OURS),
        ("Qwen3-8B\nbase (thinking)", "tinker_Qwen-Qwen3-8B-thinking", C_BASE),
        ("+ SFT+RL v1\n(thinking, ours)", "tinker_qwen3-8b-sft-rl-thinking-v1", C_OURS_THINK),
        ("gpt-5.4\n(frontier)", "openai_gpt-5-4", C_FRONTIER),
        ("Claude Opus 4.6\n(frontier)", "anthropic_claude-opus-4-6", C_FRONTIER),
    ]
    labels = [r[0] for r in rows]
    pcts = [mamo_2nd_pct(r[1]) for r in rows]
    colors = [r[2] for r in rows]

    fig, ax = plt.subplots(figsize=(11, 5.2))
    bars = ax.bar(labels, pcts, color=colors)
    annotate_bars(ax, bars)
    ax.set_ylabel("Mamo 2nd-order accuracy (n=110, post-audit)")
    ax.set_ylim(0, 80)
    ax.tick_params(axis="x", labelsize=10)
    ax.set_title("Three-way comparison: open-weights floor, our fine-tuned, frontier")
    fig.savefig(FIG_DIR / "2_second_order_110_model_comparison.png")
    plt.close(fig)
    print("  fig 2 ✓")


# ---- figure 3: SFT + RL composition (1+1 = 14.6) ---------------------------

def fig3_sft_rl_composition():
    base = mamo_2nd_pct("tinker_Qwen-Qwen3-8B")
    sft_only = mamo_2nd_pct("tinker_qwen3-8b-sft-v1")
    rl_only = mamo_2nd_pct("tinker_qwen3-8b-rl-v1")
    sftrl = mamo_2nd_pct("tinker_qwen3-8b-sft-rl-v1")

    labels = ["Base", "SFT only", "RL only\n(no SFT)", "SFT + RL"]
    deltas = [0, sft_only - base, rl_only - base, sftrl - base]
    pcts = [base, sft_only, rl_only, sftrl]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [C_BASE, C_OURS, C_OURS, C_HIGHLIGHT]
    bars = ax.bar(labels, pcts, color=colors)
    annotate_bars(ax, bars)
    for i, d in enumerate(deltas):
        if i == 0:
            continue
        ax.text(i, pcts[i] - 6, f"Δ {d:+.1f}", ha="center", fontsize=10, color="#333", fontweight="bold")

    ax.axhline(base, color=C_BASE, linestyle="--", alpha=0.4)
    ax.set_ylabel("Mamo 2nd-order accuracy (post-audit)")
    ax.set_ylim(0, 50)
    ax.set_title("SFT and RL compose super-additively (1 + 1 = 14.6 pp)")
    fig.savefig(FIG_DIR / "3_sft_rl_composition.png")
    plt.close(fig)
    print("  fig 3 ✓")


# ---- figure 4: SFT data quantity (non-monotone) ----------------------------

def fig4_data_quantity():
    sizes = [25, 50, 100, 189]
    slugs = [
        "tinker_qwen3-8b-sft-rl-25",
        "tinker_qwen3-8b-sft-rl-50",
        "tinker_qwen3-8b-sft-rl-100",
        "tinker_qwen3-8b-sft-rl-v1",
    ]
    pcts = [mamo_2nd_pct(s) for s in slugs]

    # Final SFT NLL from sft/checkpoints
    sft_dirs = [
        ROOT / "sft" / "checkpoints" / "qwen3-8b-sft-25",
        ROOT / "sft" / "checkpoints" / "qwen3-8b-sft-50",
        ROOT / "sft" / "checkpoints" / "qwen3-8b-sft-100",
        ROOT / "sft" / "checkpoints" / "qwen3-8b-sft-v1",
    ]
    nlls = []
    for d in sft_dirs:
        m = d / "metrics.jsonl"
        if not m.exists():
            nlls.append(None)
            continue
        last = None
        for line in m.open():
            try:
                last = json.loads(line)
            except Exception:
                pass
        nlls.append(last.get("train_mean_nll") if last else None)

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()
    bars = ax1.bar([str(s) for s in sizes], pcts, color=C_OURS, alpha=0.85, label="SFT+RL Mamo accuracy")
    annotate_bars(ax1, bars)
    if all(n is not None for n in nlls):
        line = ax2.plot([str(s) for s in sizes], nlls, color=C_FAIL, marker="o",
                        linewidth=2, label="Final SFT train NLL")
        for x, y in zip([str(s) for s in sizes], nlls):
            ax2.text(x, y + 0.01, f"{y:.3f}", ha="center", fontsize=8, color=C_FAIL)
    ax1.set_xlabel("SFT data quantity (number of (prompt, code) pairs)")
    ax1.set_ylabel("Mamo 2nd-order accuracy %  (after RL stage)", color=C_OURS)
    ax2.set_ylabel("Final SFT train NLL", color=C_FAIL)
    ax1.set_ylim(0, 50)
    ax2.set_ylim(0, 0.30)
    ax1.set_title("Non-monotone: 25 ex matches 189; 50-100 dips below")
    fig.savefig(FIG_DIR / "4_sft_data_quantity_ablation.png")
    plt.close(fig)
    print("  fig 4 ✓")


# ---- figure 5: gap to frontier ---------------------------------------------

def fig5_gap_to_frontier():
    base = mamo_2nd_pct("tinker_Qwen-Qwen3-8B")
    sftrl_nothink = mamo_2nd_pct("tinker_qwen3-8b-sft-rl-v1")
    sftrl_think = mamo_2nd_pct("tinker_qwen3-8b-sft-rl-thinking-v1")
    gpt = mamo_2nd_pct("openai_gpt-5-4")
    claude = mamo_2nd_pct("anthropic_claude-opus-4-6")

    labels = ["Qwen3-8B\nbase\n(no-think)", "Our SFT+RL v1\n(no-think)",
              "Our SFT+RL v1\n(thinking)", "gpt-5.4", "Claude Opus 4.6"]
    pcts = [base, sftrl_nothink, sftrl_think, gpt, claude]
    colors = [C_BASE, C_OURS, C_OURS_THINK, C_FRONTIER, C_FRONTIER]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, pcts, color=colors)
    annotate_bars(ax, bars)

    gap_total = gpt - base
    gap_closed = sftrl_nothink - base
    gap_closed_think = sftrl_think - base

    ax.set_ylabel("Mamo 2nd-order accuracy (post-audit)")
    ax.set_ylim(0, 80)
    ax.set_title(f"Gap to frontier: SFT+RL v1 thinking closes {100*gap_closed_think/gap_total:.0f}% of the base->gpt-5.4 gap")
    fig.savefig(FIG_DIR / "5_gap_to_frontier.png")
    plt.close(fig)
    print("  fig 5 ✓")


# ---- figure 6: first-order-only negative transfer --------------------------

def fig6_negative_transfer():
    # Compare: base Qwen3-8B vs sft-rl-first-order-only on second-order and system splits
    base_summary = load_summary("tinker_Qwen-Qwen3-8B")
    foo_summary_2nd = load_summary("tinker_qwen3-8b-sft-rl-first-order-only-second-order")
    foo_summary_sys = load_summary("tinker_qwen3-8b-sft-rl-first-order-only-system")

    def get_pct(s, type_key):
        if s is None:
            return None
        bt = s.get("by_type", {})
        if type_key not in bt:
            return None
        return 100 * bt[type_key]["correct"] / bt[type_key]["total"]

    base_2nd = get_pct(base_summary, "second_order_equation")
    base_sys = get_pct(base_summary, "system_equation")
    foo_2nd = get_pct(foo_summary_2nd, "second_order_equation")
    foo_sys = get_pct(foo_summary_sys, "system_equation")
    sftrl_2nd = mamo_2nd_pct("tinker_qwen3-8b-sft-rl-v1")

    labels = ["2nd-order eval", "system eval"]
    base_vals = [base_2nd or 0, base_sys or 0]
    foo_vals = [foo_2nd or 0, foo_sys or 0]
    sftrl_vals = [sftrl_2nd or 0, get_pct(load_summary("tinker_qwen3-8b-sft-rl-v1"), "system_equation") or 0]

    x = np.arange(len(labels))
    w = 0.27
    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x - w, base_vals, w, label="Base Qwen3-8B (no-think)", color=C_BASE)
    b2 = ax.bar(x, sftrl_vals, w, label="SFT+RL v1 (full pool)", color=C_OURS)
    b3 = ax.bar(x + w, foo_vals, w, label="SFT+RL on 1st-order only", color=C_FAIL)
    annotate_bars(ax, b1)
    annotate_bars(ax, b2)
    annotate_bars(ax, b3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mamo accuracy by held-out split")
    ax.set_ylim(0, 50)
    ax.set_title("Negative transfer: training on 1st-order only hurts 2nd-order AND system performance")
    ax.legend(loc="upper right", fontsize=9)
    fig.savefig(FIG_DIR / "6_negative_transfer_first_order_only.png")
    plt.close(fig)
    print("  fig 6 ✓")


# ---- figure 7: RL vs DPO from base -----------------------------------------

def fig7_rl_vs_dpo():
    rows = [
        ("Base", "tinker_Qwen-Qwen3-8B", C_BASE),
        ("DPO v1\n(from base,\nβ=0.1)", "tinker_qwen3-8b-dpo-v1", C_DPO),
        ("DPO from\nSFT v1\n(β=0.01)", "tinker_qwen3-8b-dpo-sftprior-v1", C_DPO),
        ("RL v1\nfrom base\n(binary)", "tinker_qwen3-8b-rl-v1", C_OURS),
        ("RL v1\nfrom base\n(dense)", "tinker_qwen3-8b-rl-dense", C_OURS),
        ("SFT + RL v1\n(stacked)", "tinker_qwen3-8b-sft-rl-v1", C_HIGHLIGHT),
    ]
    labels = [r[0] for r in rows]
    pcts = [mamo_2nd_pct(r[1]) for r in rows]
    colors = [r[2] for r in rows]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars = ax.bar(labels, pcts, color=colors)
    annotate_bars(ax, bars)
    ax.tick_params(axis="x", labelsize=10)
    ax.set_ylabel("Mamo 2nd-order accuracy (post-audit)")
    ax.set_ylim(0, 50)
    ax.set_title("On-policy RL beats off-policy DPO; stacking on top of SFT v1 is the clearest win")
    fig.savefig(FIG_DIR / "7_rl_vs_dpo_from_base.png")
    plt.close(fig)
    print("  fig 7 ✓")


# ---- figure 8 (new): thinking-base vs SFT+RL v1 thinking on staircase -------

def fig8_thinking_reframe():
    cells = ["hard_ode", "hard_ode_modeling", "hard_ode_extreme", "hard_ode_extreme_modeling"]
    cell_labels = ["T2 explicit", "T2 modeling", "T3 explicit", "T3 modeling"]
    base_pcts = [cell_pct("tinker_Qwen-Qwen3-8B-thinking", c) for c in cells]
    sftrl_pcts = [cell_pct("tinker_qwen3-8b-sft-rl-thinking-v1", c) for c in cells]

    # Add Mamo
    base_mamo = mamo_2nd_pct("tinker_Qwen-Qwen3-8B-thinking")
    sftrl_mamo = mamo_2nd_pct("tinker_qwen3-8b-sft-rl-thinking-v1")
    cell_labels = ["Mamo"] + cell_labels
    base_pcts = [base_mamo] + base_pcts
    sftrl_pcts = [sftrl_mamo] + sftrl_pcts

    x = np.arange(len(cell_labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - w / 2, base_pcts, w, label="Qwen3-8B thinking (no fine-tuning)", color=C_BASE)
    b2 = ax.bar(x + w / 2, sftrl_pcts, w, label="Qwen3-8B SFT+RL v1 thinking (our fine-tuning)", color=C_OURS_THINK)
    annotate_bars(ax, b1, fmt="{:.0f}%")
    annotate_bars(ax, b2, fmt="{:.0f}%")
    ax.set_xticks(x)
    ax.set_xticklabels(cell_labels)
    ax.set_ylabel("Accuracy %")
    ax.set_ylim(0, 95)
    ax.set_title("Post-evaluation reframe: our fine-tuning hurts thinking-base on tier-3")

    # Place deltas just above the taller bar in each group, with a small horizontal offset so
    # they don't sit on top of the value labels.
    for xi, b, s in zip(x, base_pcts, sftrl_pcts):
        delta = s - b
        if abs(delta) > 0.5:
            color = "#1A8A1A" if delta > 0 else C_FAIL
            ax.text(xi, max(b, s) + 9, f"{delta:+.0f}pp", ha="center", fontsize=10,
                    color=color, fontweight="bold")

    ax.legend(loc="upper right", fontsize=9, framealpha=0.95)
    fig.savefig(FIG_DIR / "8_thinking_base_vs_sftrl_thinking.png")
    plt.close(fig)
    print("  fig 8 ✓")


def main():
    print("Regenerating figures from current results/...")
    fig1_frontier_splits()
    fig2_three_way()
    fig3_sft_rl_composition()
    fig4_data_quantity()
    fig5_gap_to_frontier()
    fig6_negative_transfer()
    fig7_rl_vs_dpo()
    fig8_thinking_reframe()
    print(f"\nAll figures written to {FIG_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
