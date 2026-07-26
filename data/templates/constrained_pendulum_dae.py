"""Index-3 DAE template: rigid-rod pendulum tension in Cartesian coords.

Physics: a unit-mass particle attached to a fixed pivot at the origin
by a massless rigid rod of length L, swinging in the (x, y) plane
under gravity g (acting in -y direction). Newton's equations with the
rigid-rod constraint give a differential-algebraic system

    x''(t) = -λ(t)·x(t)
    y''(t) = -λ(t)·y(t) - g
    x(t)² + y(t)² = L²

where λ(t) = T(t)/L is the Lagrange multiplier (rod tension divided by
length). This is an **index-3 DAE** in mechanical form. scipy has no
DAE solver.

Possible numerical approaches a model might attempt:
  * **Index reduction**: differentiate the constraint twice to obtain
        λ = (x'² + y'² − g·y) / L²,
    then integrate the resulting 4-D ODE. This is *index-1 ODE* but
    constraint drift accumulates: |x²+y²−L²| grows over time without
    projection.
  * **Constraint projection**: integrate the index-1 ODE and project
    state back onto the manifold each step (Gauss-Newton on the
    position and a tangent-space projection on velocity).
  * **Switch to angular coordinate** θ where x = L·sin(θ),
    y = -L·cos(θ); reduces to θ'' + (g/L)·sin(θ) = 0. Cleanest path,
    but requires recognizing the symmetry **and** correctly converting
    Cartesian initial conditions to (θ_0, θ'_0) using ω = (x·y' − y·x')/L².

The benchmark question asks for the **rod tension at the query time**
(rather than position), which is most naturally computed in Cartesian
as T = L·λ. A model that switches to θ must additionally derive the
tension formula T = L·θ'² + g·cos(θ) — an extra physics derivation
that gets dropped under naive prose.

Two prose styles:
  * `explicit`: writes the index-3 DAE plus the constraint and asks
    for T(t).
  * `modeling`: describes a unit mass on a rigid rod pivoting in 2D
    under gravity in Cartesian coordinates; asks for the rod's tension
    force magnitude at the query time. The physical setup commits the
    reader to Cartesian language, so a model that switches to θ has
    extra translation work.

Gold: integrate θ(t) with DOP853 (rtol=1e-12), then evaluate
T = L·θ'² + g·cos(θ). Cross-checked via independent Cartesian forward
solve with constraint projection.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import ellipk

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import SolverError, answer_is_valid, emit_with_retry, format_answer  # noqa: E402

NAME = "constrained_pendulum_dae"
ODE_TYPE = "differential_algebraic_system"

DIFFICULTY: dict[str, float] = {
    "small_swing":   0.85,  # |θ_0| ≤ 1 rad (~57°)
    "medium_swing":  0.90,  # 1 ≤ |θ_0| ≤ 2 rad
    "large_swing":   0.95,  # 2 ≤ |θ_0| ≤ 2.8 rad (near separatrix)
}

_G = 9.81  # m/s²


def _cartesian_ic(L: float, theta_0: float, omega_0: float
                  ) -> tuple[float, float, float, float]:
    """Map an angular state (θ_0, ω_0) on the rod to Cartesian
    (x, y, x', y') at t=0 using x = L·sin(θ), y = -L·cos(θ)."""
    s, c = np.sin(theta_0), np.cos(theta_0)
    return L * s, -L * c, L * c * omega_0, L * s * omega_0


def _solve_theta(
    L: float, theta_0: float, omega_0: float, t_query: float,
    method: str = "DOP853",
) -> tuple[float, float]:
    """Integrate θ'' + (g/L)·sin(θ) = 0, θ(0) = θ_0, θ'(0) = ω_0."""

    def rhs(_t, state):
        th, om = state
        return (om, -(_G / L) * np.sin(th))

    sol = solve_ivp(
        rhs, (0.0, t_query), [theta_0, omega_0],
        method=method, rtol=1e-12, atol=1e-14, max_step=t_query / 400.0,
    )
    if not sol.success:
        raise SolverError(f"solve_ivp({method}): {sol.message}")
    return float(sol.y[0, -1]), float(sol.y[1, -1])


def _gold_tension(L: float, theta_0: float, omega_0: float, t_query: float) -> float:
    """Rod tension at t_query: T = L·ω² + g·cos(θ)."""
    theta, omega = _solve_theta(L, theta_0, omega_0, t_query, method="DOP853")
    return L * omega * omega + _G * np.cos(theta)


def _check_cartesian(
    L: float, theta_0: float, omega_0: float, t_query: float,
) -> float:
    """Independent Cartesian integration with constraint projection.
    Returns rod tension at t_query."""
    x0, y0, vx0, vy0 = _cartesian_ic(L, theta_0, omega_0)

    def rhs(_t, state):
        x, y, vx, vy = state
        lam = (vx * vx + vy * vy - _G * y) / (L * L)
        return (vx, vy, -lam * x, -lam * y - _G)

    sol = solve_ivp(
        rhs, (0.0, t_query), [x0, y0, vx0, vy0],
        method="Radau", rtol=1e-12, atol=1e-14, max_step=t_query / 400.0,
    )
    if not sol.success:
        raise SolverError(f"Cartesian Radau: {sol.message}")

    x_f, y_f, vx_f, vy_f = sol.y[:, -1]
    # Project state back onto the constraint manifold:
    norm = np.sqrt(x_f * x_f + y_f * y_f)
    x_f *= L / norm
    y_f *= L / norm
    # Remove radial velocity component (project velocity onto tangent space).
    vr = (x_f * vx_f + y_f * vy_f) / L
    vx_f -= vr * x_f / L
    vy_f -= vr * y_f / L

    lam = (vx_f * vx_f + vy_f * vy_f - _G * y_f) / (L * L)
    return L * lam


def _render_question(
    L: float, theta_0: float, omega_0: float, t_query: float,
) -> str:
    x0, y0, vx0, vy0 = _cartesian_ic(L, theta_0, omega_0)
    return (
        f"A particle of mass 1 kg moves in the (x, y) plane and is "
        f"connected to a fixed pivot at the origin by a massless rigid "
        f"rod of length L = {L:.6g} m. The particle's motion is "
        f"governed by\n"
        f"    x''(t) = −λ(t)·x(t),\n"
        f"    y''(t) = −λ(t)·y(t) − {_G},\n"
        f"with the algebraic constraint x(t)² + y(t)² = L² for all t, "
        f"where λ(t) is a Lagrange multiplier and gravity {_G} m/s² "
        f"acts in the −y direction. At t = 0 the particle is at "
        f"(x, y) = ({x0:+.6g}, {y0:+.6g}) m with velocity (x', y') = "
        f"({vx0:+.6g}, {vy0:+.6g}) m/s. The tension in the rod at "
        f"any time is T(t) = L·λ(t) (in newtons). Find the rod tension "
        f"T at t = {t_query:.6g} s. Provide your final answer as a "
        f"single number in newtons."
    )


def _render_modeling(
    L: float, theta_0: float, omega_0: float, t_query: float,
) -> str:
    x0, y0, vx0, vy0 = _cartesian_ic(L, theta_0, omega_0)
    return (
        f"A particle of mass 1 kg is attached to a fixed pivot located "
        f"at the origin of an (x, y) coordinate frame by a rigid, "
        f"massless rod of length L = {L:.6g} m. The particle moves "
        f"freely in the (x, y) plane subject to gravity of "
        f"{_G} m/s² acting in the −y direction; the rod is "
        f"inextensible and the pivot is frictionless. At t = 0 the "
        f"particle is at position (x, y) = ({x0:+.6g}, {y0:+.6g}) m "
        f"with velocity (x', y') = ({vx0:+.6g}, {vy0:+.6g}) m/s "
        f"(this initial velocity is tangent to the circle of radius "
        f"L about the pivot, consistent with the rigid-rod constraint). "
        f"Determine the magnitude of the tension force exerted by the "
        f"rod on the particle at t = {t_query:.6g} s. Provide the "
        f"answer in newtons, rounded to four significant figures."
    )


def _sample_in_band(
    sub: np.random.Generator, band_name: str,
) -> tuple[float, float, float, float]:
    """Return (L, theta_0, omega_0, t_query)."""
    L = float(sub.uniform(0.5, 2.0))
    if band_name == "small_swing":
        theta_0 = float(sub.uniform(0.4, 1.0))
        omega_factor = float(sub.uniform(0.0, 0.4))
    elif band_name == "medium_swing":
        theta_0 = float(sub.uniform(1.0, 2.0))
        omega_factor = float(sub.uniform(0.0, 0.5))
    else:  # large_swing
        theta_0 = float(sub.uniform(2.0, 2.7))
        omega_factor = float(sub.uniform(0.0, 0.2))

    if sub.random() < 0.5:
        theta_0 = -theta_0
    omega_0 = float(sub.uniform(-1.0, 1.0)) * omega_factor

    period = 4.0 * np.sqrt(L / _G) * ellipk(np.sin(abs(theta_0) / 2.0) ** 2)
    t_query = float(sub.uniform(0.3, 0.85) * period)

    return L, theta_0, omega_0, t_query


def _sample_and_render(
    rng: np.random.Generator, prose_style: str = "explicit",
) -> dict | None:
    seed = int(rng.integers(0, 2**31 - 1))
    sub = np.random.default_rng(seed)

    band_name = str(sub.choice(list(DIFFICULTY.keys())))
    L, theta_0, omega_0, t_query = _sample_in_band(sub, band_name)
    # Reject near-separatrix samples where the elliptic-K period is huge.
    if not np.isfinite(t_query) or t_query > 25.0:
        return None

    try:
        T_gold = _gold_tension(L, theta_0, omega_0, t_query)
    except SolverError:
        return None

    try:
        T_check = _check_cartesian(L, theta_0, omega_0, t_query)
    except SolverError:
        return None
    if abs(T_gold - T_check) > 1e-5 * max(abs(T_gold), 1.0):
        return None

    # Reject near-zero or negative tension (rod-compression regime —
    # the prose calls it "tension force", which conventionally is ≥ 0).
    if T_gold < 0.5:
        return None
    if not answer_is_valid(T_gold, magnitude_max=1e3):
        return None

    render = _render_modeling if prose_style == "modeling" else _render_question
    return {
        "id": 0,
        "Question": render(L, theta_0, omega_0, t_query),
        "Answer": format_answer(T_gold, sig_figs=4),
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


# Self-test: at θ ≈ 0 with ω = 0, rod tension equals mg = g.
# (T = L·ω² + g·cos(θ) → T = g for ω=0, θ=0.)
_T = _gold_tension(L=1.0, theta_0=1e-6, omega_0=0.0, t_query=1e-9)
assert abs(_T - _G) < 1e-3, f"{NAME} self-test: got T={_T:.6f}, expected ≈ {_G}"
del _T
