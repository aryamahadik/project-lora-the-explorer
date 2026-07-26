"""LoRA RL for Qwen3-8B on Mamo ODE with executable reward.

Reward is binary (executable + numerically correct), computed by writing the
model's generated code to a temp file and running it as a subprocess. Holds
out second_order_equation by default so the harness baselines remain a clean
comparison.

Builder fields and KL reference config are read from environment variables so
each experiment can override them without forking train.py:

    HOLDOUT_TYPES   comma-joined Mamo Types to hold out
                    (default: second_order_equation)
    DENSE_REWARD    "1" for partial credit on executable-but-wrong
    FORMAT_COEF     float, default 0.1
    RL_SEED         int seed for problem shuffle
    RENDERER_NAME   override default renderer (qwen3 enables thinking)

    KL_REF_BASE_MODEL  HF model id for the KL reference (e.g. Qwen/Qwen3-8B)
    KL_REF_CHECKPOINT  optional tinker:// weights path for the reference
                       (use the SFT-v1 weights to anchor RL to SFT)

Top-level Config fields are overridden via chz CLI args, e.g.
`max_steps=90 kl_penalty_coef=0.01 load_checkpoint_path=tinker://...`.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import chz
from dotenv import load_dotenv
from tinker_cookbook import cli_utils
from tinker_cookbook.rl import train

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")

sys.path.insert(0, str(REPO_ROOT / "rl"))
from ode_env import OdeDatasetBuilder  # noqa: E402

MODEL_NAME = "Qwen/Qwen3-8B"
DEFAULT_RENDERER = "qwen3_disable_thinking"
DEFAULT_LOG_DIR = REPO_ROOT / "rl" / "checkpoints" / "qwen3-8b-rl-v1"


def build_config_blueprint() -> chz.Blueprint[train.Config]:
    renderer_name = os.environ.get("RENDERER_NAME", DEFAULT_RENDERER)
    holdout_types = os.environ.get("HOLDOUT_TYPES", "second_order_equation")
    dense_reward = os.environ.get("DENSE_REWARD", "0") == "1"
    format_coef = float(os.environ.get("FORMAT_COEF", "0.1"))
    seed = int(os.environ.get("RL_SEED", "0"))
    num_epochs = int(os.environ.get("NUM_EPOCHS", "1"))

    builder_kwargs = dict(
        batch_size=8,
        group_size=8,
        renderer_name=renderer_name,
        model_name_for_tokenizer=MODEL_NAME,
        holdout_types=holdout_types,
        format_coef=format_coef,
        dense_reward=dense_reward,
        seed=seed,
        num_epochs=num_epochs,
    )
    rl_data_path = os.environ.get("RL_DATA_PATH")
    if rl_data_path:
        builder_kwargs["data_path"] = rl_data_path
    builder = OdeDatasetBuilder(**builder_kwargs)

    overrides: dict[str, object] = {
        "log_path": str(DEFAULT_LOG_DIR),
        "model_name": MODEL_NAME,
        "renderer_name": renderer_name,
        "dataset_builder": builder,
        "learning_rate": 4e-5,
        "max_tokens": 2048,
        "lora_rank": 32,
        "loss_fn": "importance_sampling",
        "num_substeps": 1,
        "save_every": 10,
        "eval_every": 0,
    }

    kl_ref_base = os.environ.get("KL_REF_BASE_MODEL")
    if kl_ref_base:
        from tinker_cookbook.rl.train import KLReferenceConfig
        overrides["kl_reference_config"] = KLReferenceConfig(
            base_model=kl_ref_base,
            load_checkpoint_path=os.environ.get("KL_REF_CHECKPOINT") or None,
        )

    return chz.Blueprint(train.Config).apply(overrides)


def main(config: train.Config) -> None:
    cli_utils.check_log_dir(config.log_path, behavior_if_exists="raise")
    asyncio.run(train.main(config))


if __name__ == "__main__":
    blueprint = build_config_blueprint()
    blueprint.make_from_argv(sys.argv[1:])
    main(blueprint.make())
