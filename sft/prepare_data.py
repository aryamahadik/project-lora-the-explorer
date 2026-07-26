"""Build SFT training data for Qwen3-8B from gpt-5.4's correct Mamo ODE generations.

By default holds out second_order_equation. Pass `--holdout-types` (comma-
separated) to hold out additional Mamo Types — e.g. for a generalisation
probe that withholds both second_order and system_equation.

`--num-examples N` deterministically subsamples to N examples (seeded). Use
this to sweep training-data size for ablations.

Output format is the JSONL "messages" schema that tinker_cookbook's
FromConversationFileBuilder expects.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MAMO_ODE_PATH = REPO_ROOT / "Mamo" / "data" / "ode" / "mamo_ode.jsonl"
GPT54_RESULTS = REPO_ROOT / "results" / "ode_openai_gpt-5-4" / "results.jsonl"
GPT54_CODE = REPO_ROOT / "results" / "ode_openai_gpt-5-4" / "code"

sys.path.insert(0, str(REPO_ROOT / "harness"))
from prompt import PROMPT_TEMPLATE  # noqa: E402


def load_problems_by_id(path: Path) -> dict[int, dict]:
    problems: dict[int, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            problem = json.loads(line)
            problems[problem["id"]] = problem
    return problems


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "train.jsonl",
    )
    parser.add_argument(
        "--holdout-types",
        type=str,
        default="second_order_equation",
        help="Comma-separated ODE Types to exclude from training.",
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        default=None,
        help="If set, deterministically subsample to this many examples.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=MAMO_ODE_PATH,
        help="JSONL with the source problems (defaults to Mamo ODE).",
    )
    parser.add_argument(
        "--gpt-results",
        type=Path,
        default=GPT54_RESULTS,
        help="results.jsonl from a teacher model run over --data-path.",
    )
    parser.add_argument(
        "--gpt-code-dir",
        type=Path,
        default=GPT54_CODE,
        help="Directory of teacher-generated `ode_<id>.py` scripts.",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    held_out = {t.strip() for t in args.holdout_types.split(",") if t.strip()}
    problems = load_problems_by_id(args.data_path)

    rows = []
    skipped_held_out = 0
    skipped_incorrect = 0
    skipped_missing = 0

    with args.gpt_results.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not r.get("correct"):
                skipped_incorrect += 1
                continue
            if r.get("type") in held_out:
                skipped_held_out += 1
                continue

            problem = problems.get(r["id"])
            if problem is None:
                skipped_missing += 1
                continue

            code_path = args.gpt_code_dir / f"ode_{r['id']}.py"
            if not code_path.exists():
                skipped_missing += 1
                continue
            code = code_path.read_text(encoding="utf-8").strip()

            user_prompt = PROMPT_TEMPLATE.format(question=problem["Question"])
            assistant_response = f"```python\n{code}\n```"

            rows.append({
                "messages": [
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": assistant_response},
                ],
                "metadata": {"id": r["id"], "type": r["type"]},
            })

    if args.num_examples is not None and args.num_examples < len(rows):
        rng = random.Random(args.seed)
        rng.shuffle(rows)
        rows = rows[: args.num_examples]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    by_type: dict[str, int] = {}
    for r in rows:
        by_type[r["metadata"]["type"]] = by_type.get(r["metadata"]["type"], 0) + 1

    print(f"wrote {len(rows)} examples to {args.out}")
    for t, n in sorted(by_type.items()):
        print(f"  {t}: {n}")
    print(
        f"skipped: {skipped_incorrect} incorrect, "
        f"{skipped_held_out} held-out ({sorted(held_out)}), "
        f"{skipped_missing} missing artifacts"
    )


if __name__ == "__main__":
    main()
