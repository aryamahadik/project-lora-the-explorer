"""Build a thinking-mode SFT dataset by sampling Qwen3-8B-thinking and filtering correct.

Iterates Mamo ODE training problems (first_order + system_equation by default),
samples one thinking-mode response per problem from Qwen3-8B, executes the
extracted code, and keeps the rollouts whose printed numeric answer matches
ground truth. The resulting jsonl preserves the raw `<think>...</think>` block
so SFT with the `qwen3` renderer learns to think before coding.

Usage:
    .venv/bin/python sft/prepare_data_thinking.py \\
        --out sft/data/train_thinking.jsonl \\
        --max-tokens 16384 \\
        --num 240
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
RENDERER_NAME = "qwen3"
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


def load_problems(types: set[str]) -> list[dict]:
    rows = []
    with MAMO_ODE_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("Type") in types:
                rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "sft" / "data" / "train_thinking.jsonl")
    parser.add_argument("--types", type=str, default="first_order_equation,system_equation")
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--num", type=int, default=10_000, help="cap on problems sampled")
    parser.add_argument("--resume", action="store_true",
                        help="skip problems whose id already appears in --out")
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
    problems = load_problems(type_set)[: args.num]
    print(f"sampling {len(problems)} problems ({sorted(type_set)}) in thinking mode")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    seen_ids: set[int] = set()
    if args.resume and args.out.exists():
        with args.out.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    seen_ids.add(json.loads(line)["metadata"]["id"])
                except (KeyError, json.JSONDecodeError):
                    pass
        print(f"resuming: {len(seen_ids)} already in {args.out}")

    n_correct = 0
    n_seen = 0
    started = time.time()
    with args.out.open("a", encoding="utf-8") as out_f:
        for problem in problems:
            pid = problem["id"]
            if pid in seen_ids:
                continue
            n_seen += 1
            user_prompt = PROMPT_TEMPLATE.format(question=problem["Question"])
            messages = [{"role": "user", "content": user_prompt}]
            model_input = renderer.build_generation_prompt(messages)
            params = types.SamplingParams(
                max_tokens=args.max_tokens,
                temperature=0.0,
                stop=renderer.get_stop_sequences(),
            )
            try:
                t0 = time.time()
                result = sampling_client.sample(
                    prompt=model_input, sampling_params=params, num_samples=1
                ).result()
                dt = time.time() - t0
            except Exception as e:
                print(f"[{pid}] sample failed: {e}")
                continue

            output_tokens = list(result.sequences[0].tokens)
            # Decode raw tokens (preserves <think>...</think> as text).
            raw_text = tokenizer.decode(output_tokens)
            # Strip the <|im_end|> stop token if it's there.
            if raw_text.endswith("<|im_end|>"):
                raw_text = raw_text[: -len("<|im_end|>")]
            raw_text = raw_text.strip()

            code = extract_fenced_block(raw_text, language_hint="python")
            if not code:
                print(f"[{pid}] no code fence ({dt:.1f}s)")
                continue
            stdout, err = execute_code(code)
            if stdout is None or not is_correct_numeric(stdout, problem["Answer"]):
                print(f"[{pid}] wrong: got {stdout!r} expected {problem['Answer']} ({dt:.1f}s)")
                continue

            n_correct += 1
            row = {
                "messages": [
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": raw_text},
                ],
                "metadata": {"id": pid, "type": problem["Type"]},
            }
            out_f.write(json.dumps(row) + "\n")
            out_f.flush()
            elapsed = time.time() - started
            print(f"[{pid}] correct ({dt:.1f}s) — kept {n_correct}/{n_seen} so far, {elapsed/60:.1f} min")

    print(f"\ndone: {n_correct} correct / {n_seen} sampled — {args.out}")


if __name__ == "__main__":
    main()
