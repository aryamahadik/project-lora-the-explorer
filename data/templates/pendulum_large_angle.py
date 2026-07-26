"""Custom-eval template: large-angle (fully nonlinear) damped pendulum.

Physics: a point mass on a massless rod of length L, swinging in a
vertical plane under gravity, **without** the small-angle linearization:

    θ''(t) + (g/L)·sin(θ(t)) = 0,   θ(0) = θ_0,   θ'(0) = 0

Two prose styles are supported:

  * `prose_style="explicit"` (default): writes the equation of motion
    in the question text and warns the model that the small-angle
    approximation is not valid.
  * `prose_style="modeling"`: Mamo-style word problem with no equation
    or linearization hint — the model must derive the equation of
    motion and decide whether sin(θ) ≈ θ is appropriate.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import SolverError, answer_is_valid, emit_with_retry, format_answer  # noqa: E402

NAME = "pendulum_large_angle"
ODE_TYPE = "second_order_equation"

THETA_BANDS: dict[str, tuple[float, float]] = {
    "large":           (1.0, 1.5),  # 57°–86°  — period 1.2-1.6× small-angle
    "very_large":      (1.5, 2.5),  # 86°–143° — period 2-5× small-angle
    "near_separatrix": (2.5, 2.85), # 143°–163° — period > 5× small-angle
}

DIFFICULTY: dict[str, float] = {
    "large": 0.45,
    "very_large": 0.70,
    "near_separatrix": 0.95,
}

_G = 9.81  # m/s²


def _exact_period(L: float, theta_0: float) -> float:
    """Exact period of a pendulum released from rest at angle theta_0."""
    from scipy.special import ellipk
    k = np.sin(abs(theta_0) / 2.0)
    return 4.0 * np.sqrt(L / _G) * ellipk(k * k)


def _solve(L: float, theta_0: float, t_query: float, method: str = "DOP853") -> float:
    omega_sq = _G / L

    def rhs(_t, y):
        th, om = y
        return (om, -omega_sq * np.sin(th))

    sol = solve_ivp(
        rhs, (0.0, t_query), [theta_0, 0.0],
        method=method, rtol=1e-12, atol=1e-14, max_step=t_query / 400.0,
    )
    if not sol.success:
        raise SolverError(f"solve_ivp({method}): {sol.message}")
    return float(sol.y[0, -1])


def _render_question(L: float, theta_0: float, t_query: float, bob_mass: float) -> str:
    return (
        f"A pendulum consists of a {bob_mass:.4g}-kg bob attached to a "
        f"massless rigid rod of length L = {L:.4g} m, pivoting without "
        f"friction about a horizontal axis. Take g = {_G} m/s². The rod "
        f"is released from rest at an initial angle θ_0 = {theta_0:+.4g} "
        f"rad measured from the downward vertical (positive sense fixed "
        f"by the right-hand rule about the pivot). The initial angle is "
        f"large enough that the small-angle approximation sin(θ) ≈ θ is "
        f"NOT valid; you must use the exact equation of motion "
        f"θ''(t) + (g/L)·sin(θ(t)) = 0. Find the angular displacement θ "
        f"(in radians, with the same sign convention as the initial "
        f"displacement) at t = {t_query:g} s. Provide your final answer "
        f"as a single number."
    )


def _render_modeling(L: float, theta_0: float, t_query: float, bob_mass: float) -> str:
    return (
        f"A pendulum consists of a {bob_mass:.4g}-kg bob attached to a "
        f"massless rigid rod of length {L:.4g} m, pivoting without "
        f"friction about a horizontal axis. Take g = 9.81 m/s². The rod "
        f"is released from rest at an initial angle of {theta_0:+.4g} "
        f"radians measured from the downward vertical, with positive "
        f"angle fixed by the right-hand rule about the pivot axis. The "
        f"surrounding air is still and offers no resistance to the "
        f"motion. Calculate the angular displacement of the rod from "
        f"the downward vertical at t = {t_query:g} seconds. Provide the "
        f"answer in radians, with the same sign convention as the "
        f"initial displacement, rounded to four significant figures."
    )


def _sample_and_render(rng: np.random.Generator, prose_style: str = "explicit") -> dict | None:
    seed = int(rng.integers(0, 2**31 - 1))
    sub = np.random.default_rng(seed)

    band_name = str(sub.choice(list(THETA_BANDS.keys())))
    th_lo, th_hi = THETA_BANDS[band_name]
    theta_0 = float(sub.uniform(th_lo, th_hi))
    if sub.random() < 0.5:
        theta_0 = -theta_0

    L = float(sub.uniform(0.3, 2.5))     # m
    bob_mass = float(sub.uniform(0.2, 2.0))  # kg (cosmetic)

    period = _exact_period(L, theta_0)
    if period > 60.0:
        return None
    t_query = float(sub.uniform(0.3, 0.8)) * period

    theta_at_t = _solve(L, theta_0, t_query, method="DOP853")

    theta_radau = _solve(L, theta_0, t_query, method="Radau")
    if abs(theta_at_t - theta_radau) > 1e-6 * max(abs(theta_at_t), 1e-3):
        return None

    if abs(theta_at_t) < 0.02:
        return None
    if not answer_is_valid(theta_at_t):
        return None

    render = _render_modeling if prose_style == "modeling" else _render_question
    return {
        "id": 0,
        "Question": render(L, theta_0, t_query, bob_mass),
        "Answer": format_answer(theta_at_t, sig_figs=4),
        "Category": "ordinary_differential_equation",
        "Type": ODE_TYPE,
        "Source": (
            f"templates:{NAME}:band={band_name}"
            f":difficulty={DIFFICULTY[band_name]:.2f}"
            f":prose={prose_style}:seed={seed}"
        ),
    }


def generate(n: int = 30, seed: int = 42, prose_style: str = "explicit") -> list[dict]:
    return emit_with_retry(
        lambda r: _sample_and_render(r, prose_style=prose_style),
        n=n, seed=seed,
    )


# Self-test: tiny-angle limit where exact and linearized agree to ~5e-8.
_th = _solve(L=1.0, theta_0=0.001, t_query=1.0)
_EXPECTED = 0.001 * np.cos(np.sqrt(_G))
assert abs(_th - _EXPECTED) < 1e-7, f"{NAME} self-test: got {_th:.8f}, expected {_EXPECTED:.8f}"
del _th
