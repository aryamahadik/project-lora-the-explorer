"""LoRA DPO for Qwen3-8B on Mamo ODE preference pairs.

Pairs come from `dpo/data/train.jsonl` (built by `dpo/prepare_data.py`):
each row is a (chosen=correct, rejected=wrong) pair sampled from base
Qwen3-8B itself, scored by the harness execution scorer. Training starts
from base Qwen3-8B by default — direct comparison to RL-from-base v1
which uses the same start, same data source, different update rule.

Top-level Config fields can be overridden via chz CLI args:
    .venv/bin/python dpo/train.py max_steps=50 dpo_beta=0.1 learning_rate=1e-5

Env vars:
    TRAIN_DATA      path to the preference jsonl (default dpo/data/train.jsonl)
    LOG_DIR         checkpoint dir
                    (default dpo/checkpoints/qwen3-8b-dpo-v1)
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import chz
from dotenv import load_dotenv
from tinker_cookbook import cli_utils
from tinker_cookbook.preference import train_dpo
from tinker_cookbook.preference.dpo_datasets import DPODatasetBuilderFromComparisons
from tinker_cookbook.preference.preference_datasets import ComparisonBuilderFromJsonl
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")

DEFAULT_TRAIN_DATA = REPO_ROOT / "dpo" / "data" / "train.jsonl"
DEFAULT_LOG_DIR = REPO_ROOT / "dpo" / "checkpoints" / "qwen3-8b-dpo-v1"

MODEL_NAME = "Qwen/Qwen3-8B"
RENDERER_NAME = "qwen3_disable_thinking"


def build_config_blueprint() -> chz.Blueprint[train_dpo.Config]:
    train_data = Path(os.environ.get("TRAIN_DATA", str(DEFAULT_TRAIN_DATA)))
    log_dir = Path(os.environ.get("LOG_DIR", str(DEFAULT_LOG_DIR)))

    common_config = ChatDatasetBuilderCommonConfig(
        model_name_for_tokenizer=MODEL_NAME,
        renderer_name=RENDERER_NAME,
        max_length=4096,
        batch_size=16,
    )
    dataset_builder = DPODatasetBuilderFromComparisons(
        common_config=common_config,
        comparison_builder=ComparisonBuilderFromJsonl(train_path=str(train_data)),
    )
    return chz.Blueprint(train_dpo.Config).apply({
        "log_path": str(log_dir),
        "model_name": MODEL_NAME,
        "renderer_name": RENDERER_NAME,
        "dataset_builder": dataset_builder,
        "learning_rate": 1e-5,
        "lr_schedule": "linear",
        "num_epochs": 1,
        "dpo_beta": 0.1,
        "lora_rank": 32,
        "save_every": 50,
        "eval_every": 0,
    })


def main(config: train_dpo.Config) -> None:
    cli_utils.check_log_dir(config.log_path, behavior_if_exists="raise")
    train_dpo.main(config)


if __name__ == "__main__":
    blueprint = build_config_blueprint()
    blueprint.make_from_argv(sys.argv[1:])
    main(blueprint.make())
