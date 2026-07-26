"""LoRA SFT for Qwen3-8B on Mamo ODE code-generation.

Distills correct Mamo ODE generations into Qwen3-8B. Renderer, training data
path, and log dir are read from environment variables so each ablation run
can point at its own data without forking train.py:

    TRAIN_DATA      path to the SFT jsonl
                    (default: sft/data/train.jsonl)
    LOG_DIR         where to write checkpoints + metrics
                    (default: sft/checkpoints/qwen3-8b-sft-v1)
    RENDERER_NAME   qwen3_disable_thinking (default) or qwen3 for thinking-mode
    SFT_NUM_EPOCHS  override number of epochs (default 9)
    SFT_MAX_LENGTH  per-example token cap (default 4096; bump to 8192 for thinking)

Run:
    .venv/bin/python sft/train.py
    TRAIN_DATA=sft/data/train_25.jsonl LOG_DIR=sft/checkpoints/sft-25 \\
        .venv/bin/python sft/train.py num_epochs=9
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import chz
from dotenv import load_dotenv
from tinker_cookbook import cli_utils
from tinker_cookbook.renderers import TrainOnWhat
from tinker_cookbook.supervised import train
from tinker_cookbook.supervised.data import FromConversationFileBuilder
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")

DEFAULT_TRAIN_DATA = REPO_ROOT / "sft" / "data" / "train.jsonl"
DEFAULT_LOG_DIR = REPO_ROOT / "sft" / "checkpoints" / "qwen3-8b-sft-v1"

MODEL_NAME = "Qwen/Qwen3-8B"
DEFAULT_RENDERER = "qwen3_disable_thinking"


def build_config_blueprint() -> chz.Blueprint[train.Config]:
    train_data = Path(os.environ.get("TRAIN_DATA", str(DEFAULT_TRAIN_DATA)))
    log_dir = Path(os.environ.get("LOG_DIR", str(DEFAULT_LOG_DIR)))
    renderer_name = os.environ.get("RENDERER_NAME", DEFAULT_RENDERER)
    num_epochs = int(os.environ.get("SFT_NUM_EPOCHS", "9"))
    max_length = int(os.environ.get("SFT_MAX_LENGTH", "4096"))

    common_config = ChatDatasetBuilderCommonConfig(
        model_name_for_tokenizer=MODEL_NAME,
        renderer_name=renderer_name,
        max_length=max_length,
        batch_size=16,
        train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES,
    )
    dataset = FromConversationFileBuilder(
        common_config=common_config,
        file_path=str(train_data),
    )
    return chz.Blueprint(train.Config).apply({
        "log_path": str(log_dir),
        "model_name": MODEL_NAME,
        "dataset_builder": dataset,
        "learning_rate": 2e-4,
        "lr_schedule": "cosine",
        "num_epochs": num_epochs,
        "lora_rank": 32,
        "save_every": 25,
    })


def main(config: train.Config) -> None:
    cli_utils.check_log_dir(config.log_path, behavior_if_exists="raise")
    asyncio.run(train.main(config))


if __name__ == "__main__":
    blueprint = build_config_blueprint()
    blueprint.make_from_argv(sys.argv[1:])
    main(blueprint.make())
