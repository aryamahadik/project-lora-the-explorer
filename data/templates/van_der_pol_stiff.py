"""Custom-eval template: stiff van der Pol oscillator.

Physics:

    x''(t) - μ·(1 - x(t)²)·x'(t) + x(t) = 0,   x(0) = x_0,   x'(0) = v_0

For μ ≫ 1 the system is stiff: the limit cycle has fast slow-fast
relaxation phases with timescales separated by ~μ². RK45 with default
tolerances either fails (rejected steps) or takes minutes; the model
must select an implicit solver (BDF or Radau) to compute x(T) in
reasonable time.

Two prose styles supported:

  * `explicit`: gives the equation of motion in the question and warns
    that the system is stiff.
  * `modeling`: Mamo-style word problem describing a block coupled to
    a feedback force-control device whose force depends on |x| and v
    in a particular way; the model must derive the equation of motion
    AND diagnose stiffness on its own.

Gold is computed with Radau and cross-checked with BDF at rtol=1e-10.

Stratification: μ_band ∈ {moderate, stiff, very_stiff}.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import SolverError, answer_is_valid, emit_with_retry, format_answer  # noqa: E402

NAME = "van_der_pol_stiff"
ODE_TYPE = "second_order_equation"

MU_BANDS: dict[str, tuple[float, float]] = {
    "moderate":   (5.0,   20.0),
    "stiff":      (50.0,  200.0),
    "very_stiff": (300.0, 1000.0),
}

DIFFICULTY: dict[str, float] = {
    "moderate": 0.40,
    "stiff": 0.70,
    "very_stiff": 0.95,
}


def _solve(mu: float, x0: float, v0: float, t_query: float, method: str = "Radau") -> float:
    def rhs(_t, y):
        x, v = y
        return (v, mu * (1.0 - x * x) * v - x)

    def jac(_t, y):
        x, v = y
        return np.array([[0.0, 1.0],
                         [-2.0 * mu * x * v - 1.0, mu * (1.0 - x * x)]])

    sol = solve_ivp(
        rhs, (0.0, t_query), [x0, v0],
        method=method, jac=jac, rtol=1e-10, atol=1e-12,
    )
    if not sol.success:
        raise SolverError(f"solve_ivp({method}): {sol.message}")
    return float(sol.y[0, -1])


def _render_question(mu: float, x0: float, v0: float, t_query: float) -> str:
    return (
        f"A nonlinear electronic oscillator (a van der Pol circuit) "
        f"obeys the dimensionless second-order ODE\n"
        f"    x''(t) - {mu:.4g}·(1 - x(t)²)·x'(t) + x(t) = 0,\n"
        f"where x(t) is the dimensionless voltage deviation from the "
        f"quiescent point and t is dimensionless time. The circuit is "
        f"initially at x(0) = {x0:+.4g} with rate of change "
        f"x'(0) = {v0:+.4g}. Find x at t = {t_query:.4g}. Note: this "
        f"system is stiff for the given μ; choosing an appropriate "
        f"numerical method matters. Provide your final answer as a "
        f"single number."
    )


def _render_modeling(mu: float, x0: float, v0: float, t_query: float) -> str:
    return (
        f"A 1-kg block slides on a frictionless horizontal surface and "
        f"is attached to a fixed wall by a linear spring of stiffness "
        f"1 N/m. The block is also coupled to a feedback actuator that "
        f"continuously monitors the block's displacement x (in metres "
        f"from the equilibrium position) and velocity v (in m/s, "
        f"positive in the direction of spring extension) and applies a "
        f"horizontal force along the line of motion. The signed "
        f"magnitude of this actuator force — measured along the "
        f"velocity direction, so that a positive value indicates a "
        f"force aligned with the velocity vector and a negative value "
        f"indicates a force opposing the velocity vector — equals "
        f"{mu:.6g}·(1 − x²)·v at every instant, where x is in metres "
        f"and v is in m/s. (Note that this signed magnitude flips sign "
        f"as the block crosses |x| = 1.) Take the positive direction "
        f"to be along the direction of spring extension. The block "
        f"starts at displacement {x0:+.6g} m from the equilibrium "
        f"position with velocity {v0:+.6g} m/s. Calculate the "
        f"displacement of the block from equilibrium at "
        f"t = {t_query:.6g} seconds. Provide the answer in meters, "
        f"rounded to four significant figures."
    )


def _sample_and_render(rng: np.random.Generator, prose_style: str = "explicit") -> dict | None:
    seed = int(rng.integers(0, 2**31 - 1))
    sub = np.random.default_rng(seed)

    band_name = str(sub.choice(list(MU_BANDS.keys())))
    mu_lo, mu_hi = MU_BANDS[band_name]
    mu = float(sub.uniform(mu_lo, mu_hi))

    x0 = float(sub.uniform(1.0, 2.5))
    if sub.random() < 0.5:
        x0 = -x0
    v0 = float(sub.uniform(-0.5, 0.5))

    period_approx = min(1.614 * mu, 150.0)
    t_query = float(sub.uniform(0.3, 0.8)) * period_approx

    x_at_t = _solve(mu, x0, v0, t_query, method="Radau")

    x_bdf = _solve(mu, x0, v0, t_query, method="BDF")
    if abs(x_at_t - x_bdf) > 1e-5 * max(abs(x_at_t), 1e-3):
        return None

    if abs(x_at_t) < 0.05:
        return None
    if not answer_is_valid(x_at_t):
        return None

    render = _render_modeling if prose_style == "modeling" else _render_question
    return {
        "id": 0,
        "Question": render(mu, x0, v0, t_query),
        "Answer": format_answer(x_at_t, sig_figs=4),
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


# Self-test: μ=0 reduces to harmonic oscillator x'' + x = 0.
# x(0)=1, v(0)=0 => x(t) = cos(t). At t=π: cos(π) = -1.
_x = _solve(mu=0.0, x0=1.0, v0=0.0, t_query=np.pi)
assert abs(_x - (-1.0)) < 1e-7, f"{NAME} self-test: got {_x:.7f}, expected -1.0"
del _x
