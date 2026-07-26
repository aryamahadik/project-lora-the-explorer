"""Shared helpers for ODE problem templates.

Each template module exposes `NAME`, `ODE_TYPE`, and `generate(n, seed)`.
The retry helper here centralizes the rejection-sampling pattern so
templates only have to write the per-instance "sample → solve → render"
logic and raise SolverError when their reference solver misbehaves.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Any


class SolverError(RuntimeError):
    """Raised when a reference solver fails or produces suspect output.

    The retry loop in `emit_with_retry` catches this and resamples.
    """


def answer_is_valid(value: Any, magnitude_max: float = 1e8) -> bool:
    """Reject NaN, ±inf, non-numeric, or pathologically large answers."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    if math.isnan(v) or math.isinf(v):
        return False
    return abs(v) <= magnitude_max


def emit_with_retry(
    sample_and_render: Callable[[Any], dict | None],
    n: int,
    seed: int,
    max_attempts_multiplier: int = 5,
) -> list[dict]:
    """Rejection-sampling loop. Returns up to n records.

    `sample_and_render(rng)` returns a Mamo-schema record dict, or None
    to skip (logical reject). Raising SolverError is also a skip.

    Emits a stderr warning if it fails to fill the quota.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    records: list[dict] = []
    attempts = 0
    max_attempts = max(n * max_attempts_multiplier, n + 10)
    while len(records) < n and attempts < max_attempts:
        attempts += 1
        try:
            rec = sample_and_render(rng)
        except SolverError:
            continue
        if rec is None:
            continue
        records.append(rec)
    if len(records) < n:
        warnings.warn(
            f"only {len(records)}/{n} valid instances after {attempts} attempts",
            stacklevel=2,
        )
    return records


def format_answer(value: float, sig_figs: int = 4) -> str:
    """Format a float as a string with N significant figures.

    Mirrors Mamo's typical 4-sig-fig answer style. The harness's
    last-line-as-float parser handles scientific notation fine, so `g`
    formatting is appropriate across the full magnitude range.
    """
    return f"{value:.{sig_figs}g}"
