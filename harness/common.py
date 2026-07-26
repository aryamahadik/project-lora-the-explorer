"""Shared utilities for Mamo benchmark harnesses (ODE and LP)."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv

MAX_OUTPUT_TOKENS = 4096

DEFAULT_MODELS = {
    "openai": "gpt-5.2",
    "anthropic": "claude-opus-4-6",
    "tinker": "meta-llama/Llama-3.1-8B-Instruct",
}
REQUIRED_ENV_VAR = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "tinker": "TINKER_API_KEY",
}


class ModelProvider:
    """Minimal interface each provider must implement."""

    model: str

    def call(self, prompt: str) -> str:
        raise NotImplementedError


class OpenAIProvider(ModelProvider):
    def __init__(self, model: str) -> None:
        from openai import OpenAI

        self.model = model
        self.client = OpenAI()

    def call(self, prompt: str) -> str:
        response = self.client.responses.create(model=self.model, input=prompt)
        return response.output_text


class AnthropicProvider(ModelProvider):
    def __init__(self, model: str) -> None:
        from anthropic import Anthropic

        self.model = model
        self.client = Anthropic()

    def call(self, prompt: str) -> str:
        message = self.client.messages.create(
            model=self.model,
            max_tokens=MAX_OUTPUT_TOKENS,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in message.content if block.type == "text")


class TinkerProvider(ModelProvider):
    """Inference against either a base model or a trained LoRA sampler on Tinker.

    `model` may be:
      - a HuggingFace model id like "Qwen/Qwen3-8B" → routed to base_model
      - a `tinker://...` sampler path from SFT/RL → routed to model_path

    For sampler paths, the tokenizer and renderer can't be inferred from the path,
    so callers must supply `base_model` explicitly to drive renderer selection.

    Qwen3-8B is hybrid (thinking + non-thinking). Default is no-thinking so the
    baseline is directly comparable to Llama-3.1-8B-Instruct; pass
    renderer_name="qwen3" to enable thinking mode.
    """

    def __init__(
        self,
        model: str,
        renderer_name: str | None = None,
        max_tokens: int = MAX_OUTPUT_TOKENS,
        base_model: str | None = None,
    ) -> None:
        import tinker
        from tinker import types
        from tinker_cookbook.model_info import get_recommended_renderer_name
        from tinker_cookbook.renderers import get_renderer
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        self.model = model
        self.max_tokens = max_tokens
        self._types = types
        service_client = tinker.ServiceClient()

        is_sampler_path = model.startswith("tinker://")
        if is_sampler_path:
            if not base_model:
                raise ValueError(
                    "When --model is a tinker:// sampler path, --base-model must be "
                    "set to the originating base model so the renderer/tokenizer "
                    "can be loaded."
                )
            self.sampling_client = service_client.create_sampling_client(model_path=model)
            tokenizer_source = base_model
        else:
            self.sampling_client = service_client.create_sampling_client(base_model=model)
            tokenizer_source = model

        self.tokenizer = get_tokenizer(tokenizer_source)
        if renderer_name is None:
            renderer_name = get_recommended_renderer_name(tokenizer_source)
            if renderer_name == "qwen3":
                renderer_name = "qwen3_disable_thinking"
        self.renderer = get_renderer(name=renderer_name, tokenizer=self.tokenizer)

    def call(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        model_input = self.renderer.build_generation_prompt(messages)
        params = self._types.SamplingParams(
            max_tokens=self.max_tokens,
            temperature=0.0,
            stop=self.renderer.get_stop_sequences(),
        )
        result = self.sampling_client.sample(
            prompt=model_input,
            sampling_params=params,
            num_samples=1,
        ).result()
        output_tokens = list(result.sequences[0].tokens)
        message, _ = self.renderer.parse_response(output_tokens)
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            # Thinking-mode renderers return structured blocks; keep only text.
            parts = []
            for block in content:
                if isinstance(block, dict):
                    text = block.get("text") or block.get("content")
                    if text and block.get("type") != "thinking":
                        parts.append(text)
                elif isinstance(block, str):
                    parts.append(block)
            content = "\n".join(parts)
        if not content:
            content = self.tokenizer.decode(output_tokens)
        return content


def build_provider(
    provider_name: str,
    model: str,
    renderer_name: str | None = None,
    max_tokens: int = MAX_OUTPUT_TOKENS,
    base_model: str | None = None,
) -> ModelProvider:
    if provider_name == "openai":
        return OpenAIProvider(model)
    if provider_name == "anthropic":
        return AnthropicProvider(model)
    if provider_name == "tinker":
        return TinkerProvider(
            model,
            renderer_name=renderer_name,
            max_tokens=max_tokens,
            base_model=base_model,
        )
    raise ValueError(f"unknown provider: {provider_name}")


def load_env_or_exit(repo_root: Path, provider_name: str) -> None:
    load_dotenv(repo_root / ".env")
    env_var = REQUIRED_ENV_VAR[provider_name]
    if not os.environ.get(env_var):
        sys.exit(f"{env_var} not set. Add it to .env")


def slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", name).strip("-")


def is_correct_numeric(output: str, expected: str, tolerance: float = 0.01) -> bool:
    """Compare a numeric string output to a ground-truth string.

    Uses 1% relative tolerance by default; zero answers use absolute 1e-4.
    Takes the last line of `output` in case the script prints extra lines.
    """
    try:
        got = float(output.strip().splitlines()[-1])
        truth = float(expected)
    except (ValueError, IndexError):
        return False
    if truth == 0:
        return abs(got) < 1e-4
    return abs(got - truth) / abs(truth) <= tolerance


def extract_fenced_block(raw: str, language_hint: str | None = None) -> str:
    """Strip ```{hint} ... ``` code fences if the model wrapped its output in them.

    If `language_hint` is set, prefer fences tagged with that language; otherwise
    fall back to any fenced block. If no fence is found, returns the raw text
    stripped.
    """
    if language_hint:
        pattern = re.compile(rf"```{re.escape(language_hint)}\n?(.*?)```", re.DOTALL)
        match = pattern.search(raw)
        if match:
            return match.group(1).strip()
    generic = re.compile(r"```(?:\w+)?\n?(.*?)```", re.DOTALL)
    match = generic.search(raw)
    return match.group(1).strip() if match else raw.strip()
