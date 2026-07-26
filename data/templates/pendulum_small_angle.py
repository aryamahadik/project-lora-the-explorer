"""Custom-eval template: small-angle damped pendulum.

Physics: a point mass on a massless rod of length L, swinging in a
vertical plane under gravity, with a viscous damping torque
proportional to angular velocity. Under the small-angle
approximation sin(θ) ≈ θ:

    θ''(t) + γ·θ'(t) + (g/L)·θ(t) = 0,
    θ(0) = θ_0,   θ'(0) = ω_0

Question asks for θ(t) at a specified t. Initial angles are capped at
0.10 rad (~6°) where the linearization error is < 0.2% — well within
the harness's 1% tolerance — so the prose's claim that "you may use
the small-angle approximation" is physically honest and the
linearized gold answer is correct.

Stratification: damping_band ∈ {undamped, damped} so we can compare
how the model handles the second-order linear ODE with vs without
the damping term.

Always SI.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import SolverError, answer_is_valid, emit_with_retry, format_answer  # noqa: E402

NAME = "pendulum_small_angle"
ODE_TYPE = "second_order_equation"

# Linearization error grows quadratically with θ; 0.10 rad gives ≤0.2% error
# on the restoring force, comfortably within the 1% scorer tolerance.
THETA_RANGE: tuple[float, float] = (0.02, 0.10)
DAMPING_BANDS: dict[str, tuple[float, float] | None] = {
    "undamped": None,                     # gamma = 0
    "damped": (0.05, 0.40),               # damping ratio range
}

_G = 9.81  # m/s²


def _solve(L: float, gamma: float, theta_0: float, omega_0: float, t_query: float) -> float:
    omega_sq = _G / L

    def rhs(_t, y):
        th, om = y
        return (om, -gamma * om - omega_sq * th)

    sol = solve_ivp(
        rhs, (0.0, t_query), [theta_0, omega_0],
        method="RK45", rtol=1e-10, atol=1e-12, max_step=t_query / 200.0,
    )
    if not sol.success:
        raise SolverError(f"solve_ivp: {sol.message}")
    return float(sol.y[0, -1])


def _render_question(L: float, gamma: float, theta_0: float, omega_0: float, t_query: float) -> str:
    if gamma > 0.01:
        damping_clause = (
            f"Air resistance applies a torque about the pivot opposite "
            f"to the angular velocity, with magnitude {gamma:.4g} times "
            f"the angular velocity (so the angular damping rate per "
            f"unit angular velocity is {gamma:.4g} per second)."
        )
    else:
        damping_clause = "Air resistance is negligible (no damping)."
    return (
        f"A small bob is suspended from a frictionless pivot at the "
        f"top of a rigid massless rod of length L = {L:.4g} m. The "
        f"bob swings in a vertical plane under gravity (take "
        f"g = {_G} m/s²). {damping_clause} Let θ(t) be the angular "
        f"displacement of the rod from the downward vertical, in "
        f"radians, with positive sense fixed by the right-hand rule "
        f"about the pivot. The motion stays at small angles "
        f"throughout, so you may use the small-angle approximation "
        f"sin(θ) ≈ θ. At t = 0 the rod is at θ(0) = {theta_0:+.4g} "
        f"rad and the angular velocity is θ'(0) = {omega_0:+.4g} "
        f"rad/s. Find θ (in radians) at t = {t_query:g} s. Provide "
        f"your final answer as a single number."
    )


def _sample_and_render(rng: np.random.Generator) -> dict | None:
    seed = int(rng.integers(0, 2**31 - 1))
    sub = np.random.default_rng(seed)

    th_lo, th_hi = THETA_RANGE
    theta_0 = float(sub.uniform(th_lo, th_hi))
    if sub.random() < 0.5:
        theta_0 = -theta_0

    L = float(sub.uniform(0.3, 2.5))   # m
    omega_n = np.sqrt(_G / L)
    # Initial angular velocity bounded so total energy stays in small-angle regime.
    omega_0 = float(sub.uniform(-0.5, 0.5)) * omega_n * abs(theta_0)

    band_name = str(sub.choice(list(DAMPING_BANDS.keys())))
    zeta_range = DAMPING_BANDS[band_name]
    if zeta_range is None:
        gamma = 0.0
    else:
        zeta = float(sub.uniform(*zeta_range))
        gamma = 2.0 * zeta * omega_n

    period_n = 2.0 * np.pi / omega_n
    t_query = float(sub.uniform(0.4, 2.5)) * period_n

    theta_at_t = _solve(L, gamma, theta_0, omega_0, t_query)

    if abs(theta_at_t) < 0.05 * abs(theta_0):
        return None
    if not answer_is_valid(theta_at_t):
        return None

    return {
        "id": 0,
        "Question": _render_question(L, gamma, theta_0, omega_0, t_query),
        "Answer": format_answer(theta_at_t, sig_figs=4),
        "Category": "ordinary_differential_equation",
        "Type": ODE_TYPE,
        "Source": f"templates:{NAME}:band={band_name}:seed={seed}",
    }


def generate(n: int = 30, seed: int = 42) -> list[dict]:
    return emit_with_retry(_sample_and_render, n=n, seed=seed)


# Self-test: undamped pendulum at L=1 m, theta_0=0.1, omega_0=0, t=1 s.
# omega_n = sqrt(9.81) = 3.1321 rad/s. theta(t) = 0.1·cos(omega_n·t).
_th = _solve(L=1.0, gamma=0.0, theta_0=0.1, omega_0=0.0, t_query=1.0)
_EXPECTED = 0.1 * np.cos(np.sqrt(_G))  # ≈ -0.0999... wait check
# np.cos(3.132) ≈ -1, so 0.1*-1 ≈ -0.0999
assert abs(_th - _EXPECTED) < 1e-5, f"{NAME} self-test: got {_th:.6f}, expected {_EXPECTED:.6f}"
del _th
