"""Minimal Mamo LP (linear programming) benchmark harness.

Loads N problems from Mamo's optimization datasets, asks a frontier model to
produce an .lp file, solves it with python-mip (CBC under the hood), and
scores the optimal objective value against ground truth.

Usage:
    python harness/run_mamo_lp.py --provider openai --num 5
    python harness/run_mamo_lp.py --provider anthropic --num 5 --difficulty easy_lp
    python harness/run_mamo_lp.py --provider openai --model gpt-5.4 --num 5
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from common import (
    DEFAULT_MODELS,
    build_provider,
    extract_fenced_block,
    is_correct_numeric,
    load_env_or_exit,
    slugify,
)
from prompt_lp import PROMPT_TEMPLATE

REPO_ROOT = Path(__file__).resolve().parent.parent
MAMO_EASY_LP = REPO_ROOT / "Mamo" / "data" / "optimization" / "Easy_LP" / "mamo_easy_lp.jsonl"
MAMO_COMPLEX_LP = REPO_ROOT / "Mamo" / "data" / "optimization" / "Complex_LP" / "mamo_complex_lp.jsonl"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
SOLVE_TIMEOUT_SECONDS = 30

DIFFICULTY_PATHS = {
    "easy_lp": MAMO_EASY_LP,
    "complex_lp": MAMO_COMPLEX_LP,
}


def load_problems(path: Path, n: int) -> list[dict]:
    problems = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            problems.append(json.loads(line))
            if len(problems) >= n:
                break
    return problems


SOLVE_WORKER = Path(__file__).resolve().parent / "solve_lp_worker.py"


def solve_lp(lp_path: Path) -> tuple[float | None, str | None]:
    """Solve an .lp file in an isolated subprocess, return (objective, error).

    The subprocess isolation matters: CBC's C-level readLp can call assert()
    and abort the whole process on malformed .lp files (e.g. duplicate variable
    entries), which a Python try/except cannot catch. Running the solver in a
    child process turns that abort into a nonzero exit we can recover from.
    """
    try:
        result = subprocess.run(
            [sys.executable, str(SOLVE_WORKER), str(lp_path), str(SOLVE_TIMEOUT_SECONDS)],
            capture_output=True,
            text=True,
            timeout=SOLVE_TIMEOUT_SECONDS + 10,
        )
    except subprocess.TimeoutExpired:
        return None, f"solve timeout after {SOLVE_TIMEOUT_SECONDS}s"

    if result.returncode == 0 and result.stdout.strip():
        try:
            return float(result.stdout.strip().splitlines()[-1]), None
        except ValueError:
            return None, f"unparseable objective: {result.stdout.strip()!r}"

    # Nonzero exit — surface whatever the worker told us, or note the exit code.
    err = result.stderr.strip() or f"solver exit {result.returncode}"
    # Crashes via SIGABRT show up as negative returncode on posix (-6) or 134.
    if result.returncode in (-6, 134):
        err = f"solver aborted (likely malformed LP): {err}"
    return None, err


def main() -> None:
    parser = argparse.ArgumentParser(description="Mamo LP benchmark harness")
    parser.add_argument(
        "--provider",
        type=str,
        default="openai",
        choices=["openai", "anthropic"],
    )
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--num", type=int, default=5)
    parser.add_argument(
        "--difficulty",
        type=str,
        default="easy_lp",
        choices=["easy_lp", "complex_lp"],
    )
    parser.add_argument("--results-dir", type=Path, default=None)
    args = parser.parse_args()

    model = args.model or DEFAULT_MODELS[args.provider]
    results_dir = args.results_dir or (
        DEFAULT_RESULTS_DIR / f"lp_{args.difficulty}_{args.provider}_{slugify(model)}"
    )
    load_env_or_exit(REPO_ROOT, args.provider)
    provider = build_provider(args.provider, model)

    lp_dir = results_dir / "lp"
    lp_dir.mkdir(parents=True, exist_ok=True)
    results_path = results_dir / "results.jsonl"
    summary_path = results_dir / "summary.json"

    data_path = DIFFICULTY_PATHS[args.difficulty]
    problems = load_problems(data_path, args.num)
    print(f"Running {len(problems)} {args.difficulty} problems through {args.provider}:{model}")

    results = []
    with results_path.open("w", encoding="utf-8") as rf:
        for problem in problems:
            pid = problem["id"]
            print(f"\n[{pid}] {problem['Type']}")
            print(f"  expected: {problem['Answer']}")

            prompt = PROMPT_TEMPLATE.format(question=problem["Question"])
            try:
                raw = provider.call(prompt)
            except Exception as e:
                print(f"  API error: {e}")
                record = {
                    "id": pid, "type": problem["Type"], "expected": problem["Answer"],
                    "output": None, "correct": False, "error": f"api: {e}",
                }
                results.append(record)
                rf.write(json.dumps(record) + "\n")
                continue

            # Models sometimes wrap .lp output in fenced blocks; strip if present.
            lp_text = extract_fenced_block(raw)
            lp_path = lp_dir / f"lp_{pid}.lp"
            lp_path.write_text(lp_text, encoding="utf-8")

            obj, err = solve_lp(lp_path)
            output_str = f"{obj}" if obj is not None else None
            correct = (
                output_str is not None
                and is_correct_numeric(output_str, problem["Answer"])
            )
            print(f"  got: {output_str if output_str else '(error)'}{f' — {err}' if err else ''}")
            print(f"  correct: {correct}")

            record = {
                "id": pid, "type": problem["Type"], "expected": problem["Answer"],
                "output": output_str, "correct": correct, "error": err,
            }
            results.append(record)
            rf.write(json.dumps(record) + "\n")

    total = len(results)
    correct = sum(1 for r in results if r["correct"])
    executable = sum(1 for r in results if r["output"] is not None)
    summary = {
        "provider": args.provider, "model": model, "difficulty": args.difficulty,
        "total": total, "correct": correct, "executable": executable,
        "accuracy": correct / total if total else 0.0,
        "executable_rate": executable / total if total else 0.0,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"\n{correct}/{total} correct ({summary['accuracy']:.1%}), "
        f"{executable}/{total} executable ({summary['executable_rate']:.1%})"
    )
    print(f"Results: {results_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
