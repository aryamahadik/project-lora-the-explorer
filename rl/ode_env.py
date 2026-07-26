"""RL environment for Mamo ODE problems.

Single-turn: prompt -> code -> execute -> score. Reward is binary on numeric
correctness (matches the harness scoring function), with a small format
penalty when the model fails to wrap output in a python code fence.

Set `dense_reward=True` to give partial credit (0.3) for executable-but-wrong
solutions; this denser signal can help RL get traction without an SFT prior.

`holdout_types` is a list — pass multiple types to hold out e.g. both
second_order and system_equation when probing generalisation.
"""

from __future__ import annotations

import asyncio
import json
import math as _math
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import cast

import chz

from tinker_cookbook import renderers
from tinker_cookbook.rl.problem_env import ProblemEnv, ProblemGroupBuilder
from tinker_cookbook.rl.types import EnvGroupBuilder, RLDataset, RLDatasetBuilder

REPO_ROOT = Path(__file__).resolve().parent.parent
MAMO_ODE_PATH = REPO_ROOT / "Mamo" / "data" / "ode" / "mamo_ode.jsonl"

sys.path.insert(0, str(REPO_ROOT / "harness"))
from common import extract_fenced_block, is_correct_numeric  # noqa: E402
from prompt import PROMPT_TEMPLATE  # noqa: E402

EXEC_TIMEOUT_SECONDS = 30
PARTIAL_CREDIT_EXECUTABLE = 0.3


def _execute_code(code: str) -> tuple[str | None, str | None]:
    """Write code to a temp file and run it with a hard timeout. Sync."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, encoding="utf-8"
    ) as f:
        f.write(code)
        path = Path(f.name)
    try:
        result = subprocess.run(
            [sys.executable, str(path)],
            capture_output=True,
            text=True,
            timeout=EXEC_TIMEOUT_SECONDS,
            check=True,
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


class OdeEnv(ProblemEnv):
    """Mamo ODE problem as an RL environment.

    With `dense_reward=False` (default), `check_answer` returns 1 if the code
    runs and matches ground truth, 0 otherwise. With `dense_reward=True` it
    returns 0.3 for executable-but-wrong, giving RL a denser signal that's
    useful when starting from a base model (no SFT prior).
    """

    def __init__(
        self,
        problem: str,
        answer: str,
        renderer: renderers.Renderer,
        convo_prefix: list[renderers.Message] | None = None,
        format_coef: float = 0.1,
        dense_reward: bool = False,
    ) -> None:
        super().__init__(renderer, convo_prefix=convo_prefix, format_coef=format_coef)
        self.problem = problem
        self.answer = answer
        self.dense_reward = dense_reward

    def get_question(self) -> str:
        return PROMPT_TEMPLATE.format(question=self.problem)

    def check_format(self, sample_str: str) -> bool:
        return "```python" in sample_str or "```\n" in sample_str

    def check_answer(self, sample_str: str):
        # Returns float in [0, 1]; ProblemEnv casts to float either way.
        code = extract_fenced_block(sample_str, language_hint="python")
        if not code.strip():
            return 0.0 if self.dense_reward else False
        output, _err = _execute_code(code)
        if output is None:
            return 0.0 if self.dense_reward else False
        if is_correct_numeric(output, self.answer):
            return 1.0 if self.dense_reward else True
        # Executable but wrong.
        return PARTIAL_CREDIT_EXECUTABLE if self.dense_reward else False

    def get_reference_answer(self) -> str:
        return self.answer


def load_problems(holdout_types: Sequence[str], data_path: Path = MAMO_ODE_PATH) -> list[dict]:
    held_out = set(holdout_types)
    rows = []
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("Type") in held_out:
                continue
            rows.append(row)
    return rows


class OdeDataset(RLDataset):
    def __init__(
        self,
        problems: list[dict],
        batch_size: int,
        group_size: int,
        renderer: renderers.Renderer,
        format_coef: float = 0.1,
        dense_reward: bool = False,
        num_epochs: int = 1,
    ) -> None:
        self.problems = problems
        self.batch_size = batch_size
        self.group_size = group_size
        self.renderer = renderer
        self.format_coef = format_coef
        self.dense_reward = dense_reward
        self.num_epochs = num_epochs

    def _real_num_batches(self) -> int:
        return _math.ceil(len(self.problems) / self.batch_size)

    def __len__(self) -> int:
        return self.num_epochs * self._real_num_batches()

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        # Wrap so multi-epoch runs cycle through the dataset.
        wrapped = index % self._real_num_batches()
        start = wrapped * self.batch_size
        end = min(start + self.batch_size, len(self.problems))
        return [
            ProblemGroupBuilder(
                env_thunk=partial(
                    OdeEnv,
                    p["Question"],
                    p["Answer"],
                    self.renderer,
                    None,
                    self.format_coef,
                    self.dense_reward,
                ),
                num_envs=self.group_size,
                dataset_name=cast(str, p.get("Type", "ode")),
            )
            for p in self.problems[start:end]
        ]


@chz.chz
class OdeDatasetBuilder(RLDatasetBuilder):
    """Builds the RL dataset over Mamo ODE problems.

    `holdout_types` is a comma-joined list of Mamo `Type` values to hold out.
    Test split is empty here — eval happens through the harness against the
    held-out problems after each checkpoint.
    """

    batch_size: int
    model_name_for_tokenizer: str
    renderer_name: str
    group_size: int
    holdout_types: str = "second_order_equation"
    format_coef: float = 0.1
    dense_reward: bool = False
    seed: int = 0
    num_epochs: int = 1
    data_path: str = str(MAMO_ODE_PATH)

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        from tinker_cookbook.renderers import get_renderer
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        tokenizer = get_tokenizer(self.model_name_for_tokenizer)
        renderer = get_renderer(self.renderer_name, tokenizer)

        types = [t.strip() for t in self.holdout_types.split(",") if t.strip()]
        problems = load_problems(holdout_types=types, data_path=Path(self.data_path))
        # Shuffle deterministically so each iteration sees a different mix;
        # cookbook training cycles through batches in order.
        import random
        random.Random(self.seed).shuffle(problems)

        train_dataset = OdeDataset(
            problems=problems,
            batch_size=self.batch_size,
            group_size=self.group_size,
            renderer=renderer,
            format_coef=self.format_coef,
            dense_reward=self.dense_reward,
            num_epochs=self.num_epochs,
        )
        return train_dataset, None
