"""Build SFT v2 training data: Mamo first-order/systems + ODEbench.

v2 swaps the synthetic-templates story for a "real-physics" composition:

  - Mamo first_order_equation (196 problems)         — verbal word problems
  - Mamo system_equation     (40 problems)           — coupled ODEs in prose
  - ODEbench all 114 problems (46 fo + 68 sys)       — diverse named systems

Mamo second_order_equation is held out entirely (it is the eval set for the
staircase Mamo column). The hard/extreme template families are not in the
training set — those exist only in the eval staircase, so SFT v2 has zero
contact with the templates it will ultimately be tested on.

Targets are gpt-5.4's correct rollouts (results/ode_openai_gpt-5-4 and
results/ode_openai_gpt-5-4_odebench), filtered by `correct == true`.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(REPO_ROOT / "harness"))
from prompt import PROMPT_TEMPLATE  # noqa: E402


@dataclass
class Source:
    name: str
    data_path: Path
    results_path: Path
    code_dir: Path
    holdout_types: frozenset[str] = frozenset()


SOURCES = [
    Source(
        name="mamo",
        data_path=REPO_ROOT / "Mamo" / "data" / "ode" / "mamo_ode.jsonl",
        results_path=REPO_ROOT / "results" / "ode_openai_gpt-5-4" / "results.jsonl",
        code_dir=REPO_ROOT / "results" / "ode_openai_gpt-5-4" / "code",
        holdout_types=frozenset({"second_order_equation"}),
    ),
    Source(
        name="odebench",
        data_path=REPO_ROOT / "data" / "odebench" / "odebench.jsonl",
        results_path=REPO_ROOT / "results" / "ode_openai_gpt-5-4_odebench" / "results.jsonl",
        code_dir=REPO_ROOT / "results" / "ode_openai_gpt-5-4_odebench" / "code",
    ),
]


def load_problems(path: Path) -> dict[int, dict]:
    out: dict[int, dict] = {}
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            out[r["id"]] = r
    return out


def mine_source(src: Source) -> tuple[list[dict], dict]:
    problems = load_problems(src.data_path)
    rows: list[dict] = []
    stats = {"correct": 0, "wrong": 0, "held_out": 0, "missing": 0}

    with src.results_path.open() as f:
        for line in f:
            r = json.loads(line)
            if not r.get("correct"):
                stats["wrong"] += 1
                continue
            if r.get("type") in src.holdout_types:
                stats["held_out"] += 1
                continue
            problem = problems.get(r["id"])
            if problem is None:
                stats["missing"] += 1
                continue
            code_path = src.code_dir / f"ode_{r['id']}.py"
            if not code_path.exists():
                stats["missing"] += 1
                continue
            code = code_path.read_text(encoding="utf-8").strip()
            rows.append({
                "messages": [
                    {"role": "user", "content": PROMPT_TEMPLATE.format(question=problem["Question"])},
                    {"role": "assistant", "content": f"```python\n{code}\n```"},
                ],
                "metadata": {
                    "id": r["id"],
                    "type": r["type"],
                    "source": src.name,
                },
            })
            stats["correct"] += 1
    return rows, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "train_v2.jsonl",
    )
    args = parser.parse_args()

    all_rows: list[dict] = []
    print("Mining sources:")
    for src in SOURCES:
        rows, stats = mine_source(src)
        all_rows.extend(rows)
        held_out_str = f" (holding out {sorted(src.holdout_types)})" if src.holdout_types else ""
        print(
            f"  {src.name:10s}  +{stats['correct']:3d} correct{held_out_str}"
            f" | {stats['wrong']} wrong, {stats['held_out']} held-out, {stats['missing']} missing"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for row in all_rows:
            f.write(json.dumps(row) + "\n")

    by_source_type: dict[tuple[str, str], int] = {}
    for r in all_rows:
        k = (r["metadata"]["source"], r["metadata"]["type"])
        by_source_type[k] = by_source_type.get(k, 0) + 1

    print(f"\nwrote {len(all_rows)} examples to {args.out.relative_to(REPO_ROOT)}")
    for (source, t), n in sorted(by_source_type.items()):
        print(f"  {source}/{t}: {n}")


if __name__ == "__main__":
    main()
