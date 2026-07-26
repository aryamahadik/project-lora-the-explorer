"""Minimal Mamo ODE benchmark harness.

Loads N problems from Mamo's ODE dataset, asks a frontier model (OpenAI or
Anthropic) to write a SciPy solver for each, executes the generated code in a
subprocess with a timeout, and scores the output against ground truth.

Usage:
    python harness/run_mamo_ode.py --provider openai --num 5
    python harness/run_mamo_ode.py --provider anthropic --num 5
    python harness/run_mamo_ode.py --provider openai --model gpt-5.4 --num 5
    python harness/run_mamo_ode.py --provider anthropic --model claude-opus-4-6 --num 5
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from common import (
    DEFAULT_MODELS,
    MAX_OUTPUT_TOKENS,
    build_provider,
    extract_fenced_block,
    is_correct_numeric,
    load_env_or_exit,
    slugify,
)
from prompt import PROMPT_TEMPLATE

REPO_ROOT = Path(__file__).resolve().parent.parent
MAMO_ODE_PATH = REPO_ROOT / "Mamo" / "data" / "ode" / "mamo_ode.jsonl"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
EXEC_TIMEOUT_SECONDS = 30


def load_problems(path: Path, n: int, type_filter: str | None = None) -> list[dict]:
    """Load up to `n` problems from the Mamo ODE jsonl.

    If `type_filter` is set, only problems whose `Type` matches are returned.
    Mamo ODE types: first_order_equation, second_order_equation, system_equation.
    """
    problems = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            problem = json.loads(line)
            if type_filter and problem.get("Type") != type_filter:
                continue
            problems.append(problem)
            if len(problems) >= n:
                break
    return problems


def execute_code(code_path: Path) -> tuple[str | None, str | None]:
    """Run the generated script and return (stdout, error_message)."""
    try:
        result = subprocess.run(
            [sys.executable, str(code_path)],
            capture_output=True,
            text=True,
            timeout=EXEC_TIMEOUT_SECONDS,
            check=True,
        )
        return result.stdout.strip(), None
    except subprocess.TimeoutExpired:
        return None, f"timeout after {EXEC_TIMEOUT_SECONDS}s"
    except subprocess.CalledProcessError as e:
        return None, f"exit {e.returncode}: {e.stderr.strip()}"
    except Exception as e:
        return None, f"unexpected: {e}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Mamo ODE benchmark harness")
    parser.add_argument(
        "--provider",
        type=str,
        default="openai",
        choices=["openai", "anthropic", "tinker"],
    )
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--num", type=int, default=5)
    parser.add_argument(
        "--type",
        type=str,
        default="second_order_equation",
        help=(
            "Type filter. For Mamo: first_order_equation, second_order_equation, "
            "system_equation. Use 'all' for no filter. Custom datasets may use "
            "their own Type strings."
        ),
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=MAMO_ODE_PATH,
        help="JSONL with records {id, Question, Answer, Type[, Category]}. Defaults to Mamo ODE.",
    )
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument(
        "--renderer",
        type=str,
        default=None,
        help="Tinker renderer name override (e.g. qwen3 to enable thinking)",
    )
    parser.add_argument("--max-tokens", type=int, default=MAX_OUTPUT_TOKENS)
    parser.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="(Tinker) HuggingFace base model id for tokenizer/renderer when --model is a tinker:// sampler path.",
    )
    args = parser.parse_args()

    model = args.model or DEFAULT_MODELS[args.provider]
    results_dir = args.results_dir or (
        DEFAULT_RESULTS_DIR / f"ode_{args.provider}_{slugify(model)}"
    )
    load_env_or_exit(REPO_ROOT, args.provider)
    provider = build_provider(
        args.provider,
        model,
        renderer_name=args.renderer,
        max_tokens=args.max_tokens,
        base_model=args.base_model,
    )

    code_dir = results_dir / "code"
    code_dir.mkdir(parents=True, exist_ok=True)
    results_path = results_dir / "results.jsonl"
    summary_path = results_dir / "summary.json"

    type_filter = None if args.type == "all" else args.type
    problems = load_problems(args.data_path, args.num, type_filter=type_filter)
    print(f"Running {len(problems)} ODE problems ({type_filter or 'all types'}) from {args.data_path.name} through {args.provider}:{model}")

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

            code = extract_fenced_block(raw, language_hint="python")
            code_path = code_dir / f"ode_{pid}.py"
            code_path.write_text(code, encoding="utf-8")

            output, err = execute_code(code_path)
            correct = output is not None and is_correct_numeric(output, problem["Answer"])
            print(f"  got: {output if output else '(error)'}")
            print(f"  correct: {correct}")

            record = {
                "id": pid, "type": problem["Type"], "expected": problem["Answer"],
                "output": output, "correct": correct, "error": err,
            }
            results.append(record)
            rf.write(json.dumps(record) + "\n")

    by_type: dict[str, dict[str, int]] = {}
    for r in results:
        bucket = by_type.setdefault(r["type"], {"correct": 0, "total": 0})
        bucket["total"] += 1
        if r["correct"]:
            bucket["correct"] += 1

    total = len(results)
    correct = sum(1 for r in results if r["correct"])
    summary = {
        "provider": args.provider, "model": model,
        "total": total, "correct": correct,
        "accuracy": correct / total if total else 0.0, "by_type": by_type,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{correct}/{total} correct ({summary['accuracy']:.1%})")
    print(f"Results: {results_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
