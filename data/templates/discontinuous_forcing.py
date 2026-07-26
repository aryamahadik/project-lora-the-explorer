"""Custom-eval template: damped oscillator with discontinuous forcing.

Physics:

    m·x''(t) + c·x'(t) + k·x(t) = F(t),   x(0) = x_0,   x'(0) = v_0

where F(t) is piecewise-constant with one or two switch points:

  step_on:     F(t) = 0 for t < t_1, F_0 for t ≥ t_1
  pulse:       F(t) = F_0 for t_1 ≤ t < t_2, 0 otherwise
  double_step: F(t) = F_0 on [0, t_1), F_1 on [t_1, t_2), F_2 on [t_2, ∞)

Two prose styles supported (`prose_style` parameter on `generate`):

  * `explicit`: closes with "Find x at t = ..." (matches the existing
    explicit-equation hard-ODE prose in this benchmark; F is described in
    natural language already because the original Mamo voice didn't use
    Heaviside notation).
  * `modeling`: tighter Mamo-style prose, no operator-style force
    description, pure engineer voice.

Gold is computed by piecewise-segmented integration: solve_ivp on each
constant-F segment with the previous-segment endpoint as the new IC.
RK45, rtol=1e-10, cross-checked with DOP853.

Always SI.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import SolverError, answer_is_valid, emit_with_retry, format_answer  # noqa: E402

NAME = "discontinuous_forcing"
ODE_TYPE = "second_order_equation"

PATTERNS = ("step_on", "pulse", "double_step")
DIFFICULTY: dict[str, float] = {
    "step_on": 0.40,
    "pulse": 0.65,
    "double_step": 0.80,
}


def _segments(pattern: str, t1: float, t2: float | None,
              F0: float, F1: float | None, F2: float | None) -> list[tuple[float, float]]:
    """Return list of (t_start, F_value) breakpoints starting from t=0."""
    if pattern == "step_on":
        return [(0.0, 0.0), (t1, F0)]
    if pattern == "pulse":
        return [(0.0, 0.0), (t1, F0), (t2, 0.0)]
    if pattern == "double_step":
        return [(0.0, F0), (t1, F1), (t2, F2)]
    raise ValueError(pattern)


def _solve(m: float, c: float, k: float, x0: float, v0: float,
           segments: list[tuple[float, float]], t_query: float,
           method: str = "RK45") -> float:
    breakpoints = [s[0] for s in segments] + [t_query]
    forces = [s[1] for s in segments]
    y = np.array([x0, v0], dtype=float)
    for i in range(len(forces)):
        ta = breakpoints[i]
        tb = breakpoints[i + 1] if i + 1 < len(breakpoints) else t_query
        if tb <= ta:
            continue
        F_const = forces[i]

        def rhs(_t, yv, _F=F_const):
            u, w = yv
            return (w, (_F - c * w - k * u) / m)

        sol = solve_ivp(
            rhs, (ta, tb), y,
            method=method, rtol=1e-10, atol=1e-12, max_step=(tb - ta) / 200.0,
        )
        if not sol.success:
            raise SolverError(f"solve_ivp({method}): {sol.message}")
        y = sol.y[:, -1]
    return float(y[0])


def _render_question(m: float, c: float, k: float, x0: float, v0: float,
                     pattern: str, t1: float, t2: float | None,
                     F0: float, F1: float | None, F2: float | None,
                     t_query: float) -> str:
    base = (
        f"A mass of {m:.4g} kg slides on a frictionless surface, attached "
        f"to a fixed wall by a linear spring of stiffness {k:.4g} N/m and "
        f"a dashpot with damping coefficient {c:.4g} N·s/m. At t = 0 the "
        f"mass is at displacement x(0) = {x0:+.4g} m from equilibrium "
        f"with velocity x'(0) = {v0:+.4g} m/s. "
    )
    if pattern == "step_on":
        force_clause = (
            f"No external force acts for the first {t1:.4g} s. At t = "
            f"{t1:.4g} s a constant horizontal force of {F0:.4g} N is "
            f"applied along the spring axis and held constant for all "
            f"subsequent time."
        )
    elif pattern == "pulse":
        force_clause = (
            f"Between t = {t1:.4g} s and t = {t2:.4g} s a constant "
            f"horizontal force of {F0:.4g} N is applied along the spring "
            f"axis. Outside this interval the external force is zero."
        )
    else:  # double_step
        force_clause = (
            f"For 0 ≤ t < {t1:.4g} s a constant horizontal force of "
            f"{F0:.4g} N acts on the mass along the spring axis. At "
            f"t = {t1:.4g} s the force changes instantaneously to "
            f"{F1:.4g} N and remains at that value until t = {t2:.4g} s, "
            f"after which it changes again to {F2:.4g} N and remains "
            f"constant thereafter."
        )
    return (
        base + force_clause +
        f" Find the displacement x (in m) at t = {t_query:.4g} s. "
        f"Provide your final answer as a single number."
    )


def _render_modeling(m: float, c: float, k: float, x0: float, v0: float,
                     pattern: str, t1: float, t2: float | None,
                     F0: float, F1: float | None, F2: float | None,
                     t_query: float) -> str:
    base = (
        f"A {m:.4g}-kg block slides on a frictionless horizontal surface, "
        f"attached to a fixed wall by a spring of stiffness {k:.4g} N/m. "
        f"A dashpot connects the block to the wall and provides a damping "
        f"force opposite to the block's velocity, with magnitude "
        f"{c:.4g} N·s/m times the block's speed. Take the positive "
        f"direction to be along the direction of spring extension. At "
        f"t = 0 the block is at displacement {x0:+.4g} m from the "
        f"equilibrium position with velocity {v0:+.4g} m/s. "
    )
    if pattern == "step_on":
        force_clause = (
            f"No external horizontal force acts on the block during the "
            f"interval 0 ≤ t < {t1:.4g} s. At t = {t1:.4g} s a constant "
            f"horizontal force of {F0:.4g} N is suddenly applied along "
            f"the spring axis (in the positive direction) and is held "
            f"constant for all subsequent time."
        )
    elif pattern == "pulse":
        force_clause = (
            f"During the interval {t1:.4g} ≤ t < {t2:.4g} s a constant "
            f"horizontal force of {F0:.4g} N acts on the block along the "
            f"spring axis (in the positive direction). At all other times "
            f"the external force on the block is zero."
        )
    else:  # double_step
        force_clause = (
            f"During the interval 0 ≤ t < {t1:.4g} s a constant "
            f"horizontal force of {F0:.4g} N acts on the block (positive "
            f"direction). At t = {t1:.4g} s this force changes "
            f"instantaneously to {F1:.4g} N and remains at that value "
            f"until t = {t2:.4g} s, after which it changes once more to "
            f"{F2:.4g} N and is held constant for all subsequent time."
        )
    return (
        base + force_clause +
        f" Calculate the displacement of the block from the equilibrium "
        f"position at t = {t_query:.4g} seconds. Provide the answer in "
        f"meters, rounded to four significant figures."
    )


def _sample_and_render(rng: np.random.Generator, prose_style: str = "explicit") -> dict | None:
    seed = int(rng.integers(0, 2**31 - 1))
    sub = np.random.default_rng(seed)

    pattern = str(sub.choice(PATTERNS))

    m = float(sub.uniform(0.5, 3.0))
    k = float(sub.uniform(5.0, 50.0))
    omega_n = np.sqrt(k / m)
    period_n = 2.0 * np.pi / omega_n
    zeta = float(sub.uniform(0.1, 0.5))
    c = 2.0 * zeta * np.sqrt(m * k)
    x0 = float(sub.uniform(-0.5, 0.5))
    v0 = float(sub.uniform(-1.0, 1.0))

    t1 = float(sub.uniform(0.3, 1.5)) * period_n
    F0 = float(sub.uniform(1.0, 10.0))

    t2: float | None = None
    F1: float | None = None
    F2: float | None = None

    if pattern == "step_on":
        t_query = t1 + float(sub.uniform(0.5, 2.0)) * period_n
    elif pattern == "pulse":
        t2 = t1 + float(sub.uniform(0.5, 2.0)) * period_n
        t_query = t2 + float(sub.uniform(0.5, 2.0)) * period_n
    else:  # double_step — three genuinely distinct force levels.
        t2 = t1 + float(sub.uniform(0.5, 2.0)) * period_n
        F1 = F0 + float(sub.choice([-1.0, 1.0])) * float(sub.uniform(2.0, 6.0))
        F2 = F1 + float(sub.choice([-1.0, 1.0])) * float(sub.uniform(2.0, 6.0))
        t_query = t2 + float(sub.uniform(0.5, 2.0)) * period_n

    segments = _segments(pattern, t1, t2, F0, F1, F2)
    x_at_t = _solve(m, c, k, x0, v0, segments, t_query, method="RK45")

    x_dop = _solve(m, c, k, x0, v0, segments, t_query, method="DOP853")
    if abs(x_at_t - x_dop) > 1e-6 * max(abs(x_at_t), 1e-3):
        return None

    static_scale = abs(F0) / k
    if abs(x_at_t) < 0.05 * max(static_scale, abs(x0), 0.01):
        return None
    if not answer_is_valid(x_at_t):
        return None

    render = _render_modeling if prose_style == "modeling" else _render_question
    return {
        "id": 0,
        "Question": render(m, c, k, x0, v0, pattern, t1, t2, F0, F1, F2, t_query),
        "Answer": format_answer(x_at_t, sig_figs=4),
        "Category": "ordinary_differential_equation",
        "Type": ODE_TYPE,
        "Source": (
            f"templates:{NAME}:band={pattern}"
            f":difficulty={DIFFICULTY[pattern]:.2f}"
            f":prose={prose_style}:seed={seed}"
        ),
    }


def generate(n: int = 30, seed: int = 42, prose_style: str = "explicit") -> list[dict]:
    return emit_with_retry(
        lambda r: _sample_and_render(r, prose_style=prose_style),
        n=n, seed=seed,
    )


# Self-test: undamped (c=0), zero force at all times => SHO with x(0)=1, v(0)=0.
# m=1, k=4 => omega_n=2. x(t) = cos(2t). At t = pi/2: cos(pi) = -1.
_x = _solve(m=1.0, c=0.0, k=4.0, x0=1.0, v0=0.0,
            segments=[(0.0, 0.0)], t_query=np.pi / 2.0)
assert abs(_x - (-1.0)) < 1e-7, f"{NAME} self-test: got {_x:.7f}, expected -1.0"
del _x
