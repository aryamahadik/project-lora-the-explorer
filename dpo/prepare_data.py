"""Build a DPO preference dataset by sampling Qwen3-8B-base on Mamo ODE problems.

For each training problem (first_order + system_equation, second_order held out),
sample N rollouts at temperature=1. Score each via the harness execution scorer.
For problems with at least one correct AND at least one incorrect rollout, emit
all (correct, incorrect) pairs as JSONL in the cookbook's `ComparisonBuilderFromJsonl`
format:

    {
      "comparison": {
        "prompt_conversation": [{"role": "user", "content": "..."}],
        "completion_A": [{"role": "assistant", "content": "..."}],
        "completion_B": [{"role": "assistant", "content": "..."}]
      },
      "label": "A"
    }

Usage:
    .venv/bin/python dpo/prepare_data.py \\
        --num-samples 4 --out dpo/data/train.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")

sys.path.insert(0, str(REPO_ROOT / "harness"))
from common import extract_fenced_block, is_correct_numeric  # noqa: E402
from prompt import PROMPT_TEMPLATE  # noqa: E402

MAMO_ODE_PATH = REPO_ROOT / "Mamo" / "data" / "ode" / "mamo_ode.jsonl"
MODEL_NAME = "Qwen/Qwen3-8B"
RENDERER_NAME = "qwen3_disable_thinking"
EXEC_TIMEOUT_SECONDS = 30


def execute_code(code: str) -> tuple[str | None, str | None]:
    import subprocess
    import tempfile
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        path = Path(f.name)
    try:
        result = subprocess.run(
            [sys.executable, str(path)],
            capture_output=True, text=True,
            timeout=EXEC_TIMEOUT_SECONDS, check=True,
        )
        return result.stdout.strip(), None
    except subprocess.TimeoutExpired:
        return None, f"timeout after {EXEC_TIMEOUT_SECONDS}s"
    except subprocess.CalledProcessError as e:
        return None, f"exit {e.returncode}: {e.stderr.strip()[:200]}"
    except Exception as e:
        return None, f"unexpected: {e}"
    finally:
        try:
            path.unlink()
        except OSError:
            pass


def load_problems(path: Path, types: set[str]) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("Type") in types:
                rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "dpo" / "data" / "train.jsonl")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=MAMO_ODE_PATH,
        help="JSONL of source problems (defaults to Mamo ODE).",
    )
    parser.add_argument("--types", type=str, default="first_order_equation,system_equation")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--num", type=int, default=10_000, help="cap on problems sampled")
    args = parser.parse_args()

    import tinker
    from tinker import types
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(MODEL_NAME)
    renderer = get_renderer(name=RENDERER_NAME, tokenizer=tokenizer)
    service_client = tinker.ServiceClient()
    sampling_client = service_client.create_sampling_client(base_model=MODEL_NAME)

    type_set = {t.strip() for t in args.types.split(",") if t.strip()}
    problems = load_problems(args.data_path, type_set)[: args.num]
    print(f"sampling {len(problems)} problems × {args.num_samples} samples (temp={args.temperature})")

    args.out.parent.mkdir(parents=True, exist_ok=True)

    n_pairs = 0
    n_mixed_problems = 0
    started = time.time()
    with args.out.open("w", encoding="utf-8") as out_f:
        for problem in problems:
            pid = problem["id"]
            user_prompt = PROMPT_TEMPLATE.format(question=problem["Question"])
            messages = [{"role": "user", "content": user_prompt}]
            model_input = renderer.build_generation_prompt(messages)
            params = types.SamplingParams(
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                stop=renderer.get_stop_sequences(),
            )

            try:
                t0 = time.time()
                result = sampling_client.sample(
                    prompt=model_input, sampling_params=params, num_samples=args.num_samples
                ).result()
                dt = time.time() - t0
            except Exception as e:
                print(f"[{pid}] sample failed: {e}")
                continue

            correct_completions: list[str] = []
            wrong_completions: list[str] = []
            for seq in result.sequences:
                tokens = list(seq.tokens)
                raw_text = tokenizer.decode(tokens)
                if raw_text.endswith("<|im_end|>"):
                    raw_text = raw_text[: -len("<|im_end|>")]
                raw_text = raw_text.strip()

                code = extract_fenced_block(raw_text, language_hint="python")
                if not code:
                    wrong_completions.append(raw_text)
                    continue
                stdout, _err = execute_code(code)
                if stdout is None or not is_correct_numeric(stdout, problem["Answer"]):
                    wrong_completions.append(raw_text)
                else:
                    correct_completions.append(raw_text)

            if not correct_completions or not wrong_completions:
                elapsed = time.time() - started
                status = f"all_{'correct' if not wrong_completions else 'wrong'}"
                print(f"[{pid}] {status} ({len(correct_completions)}c/{len(wrong_completions)}w) ({dt:.1f}s) — {elapsed/60:.1f} min")
                continue

            n_mixed_problems += 1
            for chosen in correct_completions:
                for rejected in wrong_completions:
                    record = {
                        "comparison": {
                            "prompt_conversation": [
                                {"role": "user", "content": user_prompt}
                            ],
                            "completion_A": [
                                {"role": "assistant", "content": chosen}
                            ],
                            "completion_B": [
                                {"role": "assistant", "content": rejected}
                            ],
                        },
                        "label": "A",
                        "metadata": {"id": pid, "type": problem["Type"]},
                    }
                    out_f.write(json.dumps(record) + "\n")
                    n_pairs += 1
            out_f.flush()
            elapsed = time.time() - started
            print(f"[{pid}] {len(correct_completions)}c/{len(wrong_completions)}w → {len(correct_completions) * len(wrong_completions)} pairs (total {n_pairs}, {n_mixed_problems} mixed problems, {elapsed/60:.1f} min)")

    print(f"\ndone: {n_pairs} pairs from {n_mixed_problems} mixed problems → {args.out}")


if __name__ == "__main__":
    main()
