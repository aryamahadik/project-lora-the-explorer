"""Painlevé II transcendent template.

The Painlevé II equation

    y''(t) = 2·y(t)³ + t·y(t) + α

is one of six nonlinear second-order ODEs whose general solutions
define new transcendental functions (the Painlevé transcendents).
Solutions are not expressible in elementary functions, hypergeometric
functions, or any classical special functions. The Painlevé property
guarantees solutions are meromorphic (only movable poles, no movable
branch points), but those poles can land arbitrarily close to the
query time depending on the initial data.

This template stresses two things:
  * **Numerical robustness** — the gold trajectory has significant
    nonlinear excursion (rejection-sampled to ensure trajectory norm
    grows past 1.0 over the integration interval), which means a
    naive `solve_ivp(default_RK45)` call has to actually adapt step
    size; failing to do so silently produces wrong answers.
  * **Modeling prose translation** — the modeling-style prose poses
    the same dynamics as a unit-mass particle in a time-dependent
    potential V(y, t) = −y⁴/2 − t·y²/2 − α·y. The model must compute
    F = −∂V/∂y to recover the equation of motion before integrating.

Gold is computed by DOP853 with rtol=1e-12 and pole-detection events
(terminal once |state| > 50). Cross-checked against Radau; if the two
methods disagree to more than 1e-5 relative, the sample is rejected.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import SolverError, answer_is_valid, emit_with_retry, format_answer  # noqa: E402

NAME = "painleve_ii"
ODE_TYPE = "painleve_transcendent"

DIFFICULTY: dict[str, float] = {
    "small_alpha":   0.85,  # |α| ≤ 0.5, mostly tame trajectories
    "medium_alpha":  0.90,  # |α| ≤ 2,   moderate nonlinear excursion
    "near_special":  0.92,  # α near 0 (Hastings-McLeod regime)
}

_POLE_THRESHOLD = 50.0


def _solve(
    alpha: float, y0: float, v0: float, t_query: float,
    method: str = "DOP853",
) -> float:
    """Forward IVP for Painlevé II. Raises SolverError on poles."""

    def rhs(t, state):
        y, v = state
        return (v, 2.0 * y * y * y + t * y + alpha)

    def pole_event(_t, state):
        # Trigger (go negative) when |state| exceeds threshold.
        return _POLE_THRESHOLD - max(abs(state[0]), abs(state[1]))

    pole_event.terminal = True
    pole_event.direction = -1

    sol = solve_ivp(
        rhs, (0.0, t_query), [y0, v0],
        method=method, rtol=1e-12, atol=1e-14,
        max_step=t_query / 200.0,
        events=pole_event,
    )
    if not sol.success:
        raise SolverError(f"solve_ivp({method}): {sol.message}")
    if sol.t_events[0].size > 0:
        raise SolverError(f"pole at t={sol.t_events[0][0]:.4g}")
    if sol.t[-1] < t_query - 1e-6:
        raise SolverError(f"early termination at t={sol.t[-1]:.4g}")
    return float(sol.y[0, -1])


def _trajectory_excursion(
    alpha: float, y0: float, v0: float, t_query: float,
) -> float:
    """Return max |y(t)| over a fine grid on [0, t_query], or NaN on
    pole. Used to reject samples where the trajectory stays trivially
    close to its initial value (no nonlinear stress)."""

    def rhs(t, state):
        y, v = state
        return (v, 2.0 * y * y * y + t * y + alpha)

    grid = np.linspace(0.0, t_query, 50)
    sol = solve_ivp(
        rhs, (0.0, t_query), [y0, v0],
        method="DOP853", rtol=1e-12, atol=1e-14,
        max_step=t_query / 200.0, t_eval=grid,
    )
    if not sol.success or sol.y.size == 0:
        return float("nan")
    return float(np.max(np.abs(sol.y[0])))


def _render_question(alpha: float, y0: float, v0: float, t_query: float) -> str:
    return (
        f"The function y(t) satisfies the second-order ordinary "
        f"differential equation\n"
        f"    y''(t) = 2·y(t)³ + t·y(t) + ({alpha:+.6g}),\n"
        f"with initial conditions y(0) = {y0:+.6g} and y'(0) = "
        f"{v0:+.6g}. Find y at t = {t_query:.6g}. Provide your final "
        f"answer as a single number."
    )


def _render_modeling(alpha: float, y0: float, v0: float, t_query: float) -> str:
    return (
        f"A particle of mass 1 kg moves along a frictionless one-"
        f"dimensional track. At each instant t (in seconds) and for "
        f"each position y (in metres) the particle experiences a "
        f"conservative force derived from the time-dependent potential "
        f"energy function\n"
        f"    U(y, t) = −y⁴/2 − (t·y²)/2 − ({alpha:+.6g})·y\n"
        f"(in joules), where the explicit time dependence reflects an "
        f"external time-varying field acting on the system. The force "
        f"on the particle is given by the negative gradient of U with "
        f"respect to y at fixed t. At t = 0 the particle is at "
        f"y(0) = {y0:+.6g} m with velocity y'(0) = {v0:+.6g} m/s. "
        f"Apply Newton's second law to obtain the equation of motion "
        f"and determine the particle's position at t = {t_query:.6g} "
        f"seconds. Provide the answer in metres, rounded to four "
        f"significant figures."
    )


def _sample_in_band(sub: np.random.Generator, band_name: str
                    ) -> tuple[float, float, float, float]:
    """Return (alpha, y0, v0, t_query)."""
    if band_name == "small_alpha":
        alpha = float(sub.uniform(-0.5, 0.5))
        y0 = float(sub.uniform(-1.2, 1.2))
        v0 = float(sub.uniform(-0.8, 0.8))
        t_query = float(sub.uniform(0.6, 2.2))
    elif band_name == "medium_alpha":
        alpha = float(sub.uniform(-2.0, 2.0))
        y0 = float(sub.uniform(-1.5, 1.5))
        v0 = float(sub.uniform(-1.0, 1.0))
        t_query = float(sub.uniform(0.6, 2.5))
    else:  # near_special — Hastings-McLeod neighborhood
        alpha = float(sub.uniform(-0.15, 0.15))
        y0 = float(sub.uniform(-0.6, 0.6))
        v0 = float(sub.uniform(-0.4, 0.4))
        t_query = float(sub.uniform(1.0, 3.0))
    return alpha, y0, v0, t_query


def _sample_and_render(
    rng: np.random.Generator, prose_style: str = "explicit",
) -> dict | None:
    seed = int(rng.integers(0, 2**31 - 1))
    sub = np.random.default_rng(seed)

    band_name = str(sub.choice(list(DIFFICULTY.keys())))
    alpha, y0, v0, t_query = _sample_in_band(sub, band_name)

    try:
        y_at_t = _solve(alpha, y0, v0, t_query, method="DOP853")
    except SolverError:
        return None

    # Cross-check with Radau.
    try:
        y_radau = _solve(alpha, y0, v0, t_query, method="Radau")
    except SolverError:
        return None
    if abs(y_at_t - y_radau) > 1e-5 * max(abs(y_at_t), 1.0):
        return None

    # Reject trivially small trajectories — we want non-trivial
    # nonlinear excursion to actually exercise the integrator.
    excursion = _trajectory_excursion(alpha, y0, v0, t_query)
    if not np.isfinite(excursion) or excursion < 1.0:
        return None

    if abs(y_at_t) < 0.05:
        return None
    if not answer_is_valid(y_at_t, magnitude_max=1e3):
        return None

    render = _render_modeling if prose_style == "modeling" else _render_question
    return {
        "id": 0,
        "Question": render(alpha, y0, v0, t_query),
        "Answer": format_answer(y_at_t, sig_figs=4),
        "Category": "ordinary_differential_equation",
        "Type": ODE_TYPE,
        "Source": (
            f"templates:{NAME}:band={band_name}"
            f":difficulty={DIFFICULTY[band_name]:.2f}"
            f":prose={prose_style}:seed={seed}"
        ),
    }


def generate(n: int = 20, seed: int = 42, prose_style: str = "explicit") -> list[dict]:
    return emit_with_retry(
        lambda r: _sample_and_render(r, prose_style=prose_style),
        n=n, seed=seed,
    )


# Self-test: α = 0, y(0) = 0, y'(0) = 0 → trivially y(t) ≡ 0 for all t
# (zero is a fixed point of y'' = 2y³ + ty under zero IC).
_y = _solve(alpha=0.0, y0=0.0, v0=0.0, t_query=1.0)
assert abs(_y) < 1e-9, f"{NAME} self-test (zero IC): got {_y:.10f}"
del _y
