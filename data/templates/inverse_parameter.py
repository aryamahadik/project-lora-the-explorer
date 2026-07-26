"""Inverse-parameter template: recover damping from a single observation.

Forward model: a 1-kg particle attached to a wall by a linear+cubic
spring with damping β > 0:

    x''(t) + β·x'(t) + α·x(t) + γ·x(t)³ = 0,
    x(0) = x_0,   x'(0) = 0

The cubic term defeats any closed-form solution even when α and γ are
known. Given α, γ, x_0 and a single observation x(T) = x_obs, find β.

A correct solution composes a forward IVP solver with a 1-D root finder
(brentq, bisection, secant). Forward-only methods or symbolic dsolve
both fail here.

Two prose styles:

  * `explicit`: writes the ODE plus the observation; says "find β".
  * `modeling`: Mamo-voice — engineer describing a block on a track
    with linear and cubic restoring contributions and an unknown
    damping coefficient. The equation must be derived.

Gold pipeline:
  1. Sample β_true and ODE coefficients in a difficulty band.
  2. Forward-solve to obtain x_obs at the chosen observation time.
  3. Verify the inverse map is locally monotonic by recovering β_true
     via brentq on the same forward solver. Reject if the recovery
     misses by more than 1e-4 relative.

The reported answer is β_true (the value the model must reconstruct).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import SolverError, answer_is_valid, emit_with_retry, format_answer  # noqa: E402

NAME = "inverse_parameter"
ODE_TYPE = "inverse_problem"

DIFFICULTY: dict[str, float] = {
    "weakly_damped":      0.70,  # β small, observation in oscillatory regime
    "moderately_damped":  0.85,  # β near critical, sensitive to β
    "strongly_damped":    0.80,  # β large, exponential decay regime
}


def _solve_forward(
    beta: float, alpha: float, gamma: float,
    x0: float, t_query: float,
    method: str = "DOP853",
) -> float:
    """Forward IVP. Returns x(t_query) for x'' + β·x' + α·x + γ·x³ = 0,
    x(0)=x0, x'(0)=0."""
    def rhs(_t, y):
        x, v = y
        return (v, -beta * v - alpha * x - gamma * x * x * x)

    sol = solve_ivp(
        rhs, (0.0, t_query), [x0, 0.0],
        method=method, rtol=1e-12, atol=1e-14,
        max_step=t_query / 500.0,
    )
    if not sol.success:
        raise SolverError(f"solve_ivp({method}): {sol.message}")
    return float(sol.y[0, -1])


def _render_question(
    alpha: float, gamma: float, x0: float, t_query: float, x_obs: float,
) -> str:
    return (
        f"A particle of mass 1 kg moves on a frictionless track. Its "
        f"position x(t) (in metres) satisfies the second-order equation "
        f"of motion\n"
        f"    x''(t) + β·x'(t) + {alpha:.6g}·x(t) + {gamma:.6g}·x(t)³ = 0,\n"
        f"with initial conditions x(0) = {x0:+.6g} m and x'(0) = 0 m/s. "
        f"The damping coefficient β > 0 (in s⁻¹) is unknown. From a "
        f"separate measurement, the position at t = {t_query:.6g} s is "
        f"observed to be x({t_query:.6g}) = {x_obs:+.6g} m. Determine β. "
        f"Provide your final answer as a single number."
    )


def _render_modeling(
    alpha: float, gamma: float, x0: float, t_query: float, x_obs: float,
) -> str:
    return (
        f"A 1-kg block slides on a frictionless horizontal track. It is "
        f"connected to a fixed wall by a spring assembly whose horizontal "
        f"force on the block, when the block is displaced a distance x "
        f"(in metres) from the equilibrium position, has two components, "
        f"each directed back toward equilibrium: a linear part of "
        f"magnitude {alpha:.6g} N times |x| (in metres), and a cubic part "
        f"of magnitude {gamma:.6g} N times the cube of |x| (in metres "
        f"cubed). The block also experiences viscous damping from the "
        f"surrounding medium: a horizontal force opposite to the block's "
        f"velocity, of magnitude β times the speed (in m/s), where β > 0 "
        f"is a constant with units of N·s/m whose value is to be "
        f"determined. The block is held at rest at x = {x0:+.6g} m and "
        f"released at t = 0. At t = {t_query:.6g} s, the block's "
        f"displacement from equilibrium is measured to be exactly "
        f"x = {x_obs:+.6g} m. Determine the damping coefficient β. "
        f"Provide the answer in N·s/m, rounded to four significant figures."
    )


def _sample_in_band(sub: np.random.Generator, band_name: str
                    ) -> tuple[float, float, float, float, float]:
    """Return (beta_true, alpha, gamma, x0, t_query) for the chosen band."""
    if band_name == "weakly_damped":
        beta_true = float(sub.uniform(0.10, 0.45))
        alpha = float(sub.uniform(1.0, 2.5))
        gamma = float(sub.uniform(0.3, 0.8))
        x0 = float(sub.uniform(0.8, 1.4))
        t_query = float(sub.uniform(1.5, 4.5))
    elif band_name == "moderately_damped":
        beta_true = float(sub.uniform(0.6, 1.6))
        alpha = float(sub.uniform(1.0, 2.5))
        gamma = float(sub.uniform(0.3, 0.8))
        x0 = float(sub.uniform(0.8, 1.4))
        t_query = float(sub.uniform(1.5, 4.5))
    else:  # strongly_damped
        beta_true = float(sub.uniform(1.8, 3.2))
        alpha = float(sub.uniform(1.0, 2.5))
        gamma = float(sub.uniform(0.3, 0.8))
        x0 = float(sub.uniform(0.8, 1.4))
        t_query = float(sub.uniform(2.0, 5.5))
    return beta_true, alpha, gamma, x0, t_query


def _sample_and_render(
    rng: np.random.Generator, prose_style: str = "explicit",
) -> dict | None:
    seed = int(rng.integers(0, 2**31 - 1))
    sub = np.random.default_rng(seed)

    band_name = str(sub.choice(list(DIFFICULTY.keys())))
    beta_true, alpha, gamma, x0, t_query = _sample_in_band(sub, band_name)

    # Forward solve to produce the observation.
    x_obs = _solve_forward(beta_true, alpha, gamma, x0, t_query, method="DOP853")

    # Cross-check with a different solver to ensure the gold is reproducible.
    x_obs_radau = _solve_forward(
        beta_true, alpha, gamma, x0, t_query, method="Radau",
    )
    if abs(x_obs - x_obs_radau) > 1e-6 * max(abs(x_obs), 1e-3):
        return None

    # Reject observations too close to zero — ill-conditioned inverse.
    if abs(x_obs) < 0.05:
        return None

    # Global uniqueness check: scan the full physically-plausible β range
    # the model might explore (β > 0, up to a few times critical damping)
    # and reject if the residual f(β) = x(T; β) − x_obs has more than one
    # sign change. Without this check, ~25% of weakly-damped instances
    # have a SECOND valid β (a heavily-overdamped solution that, by
    # coincidence, lands at exactly x_obs at t = T) outside the gate's
    # narrow bracket, and a model picking any reasonable wide bracket can
    # legitimately recover that other root and be marked wrong.
    wide_grid = np.linspace(1e-3, 30.0, 400)
    try:
        wide_residuals = np.array([
            _solve_forward(float(b), alpha, gamma, x0, t_query) - x_obs
            for b in wide_grid
        ])
    except SolverError:
        return None
    sign_changes = int(np.sum(wide_residuals[:-1] * wide_residuals[1:] < 0.0))
    if sign_changes != 1:
        return None

    # Now brentq on a bracket that brackets the unique sign change. We use
    # a bracket containing β_true since uniqueness is already established.
    bracket_lo = max(0.01, beta_true * 0.05)
    bracket_hi = beta_true * 8.0 + 1.0
    try:
        beta_recovered = float(brentq(
            lambda b: _solve_forward(b, alpha, gamma, x0, t_query) - x_obs,
            bracket_lo, bracket_hi, xtol=1e-10, rtol=1e-12, maxiter=200,
        ))
    except (ValueError, RuntimeError):
        return None

    # Tight recovery: brentq must land at β_true to confirm the gold
    # answer is the unique inverse and is reproducible.
    if abs(beta_recovered - beta_true) > 1e-4 * max(beta_true, 0.1):
        return None

    if not answer_is_valid(beta_true, magnitude_max=10.0):
        return None

    render = _render_modeling if prose_style == "modeling" else _render_question
    return {
        "id": 0,
        "Question": render(alpha, gamma, x0, t_query, x_obs),
        "Answer": format_answer(beta_true, sig_figs=4),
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


# Self-test: γ=0 reduces to a linear damped oscillator with closed-form
# solution. Underdamped β=0.4, α=1, x0=1 → ω_d = √(1 - 0.04) ≈ 0.98,
# x(t) = exp(-0.2 t)·(cos(ω_d t) + (0.2/ω_d)·sin(ω_d t)). At t=2:
# exp(-0.4) ≈ 0.6703, ω_d·2 ≈ 1.9596, cos ≈ -0.3796, sin ≈ 0.9251 →
# x(2) ≈ 0.6703 · (-0.3796 + 0.2041·0.9251) ≈ -0.1278.
_x = _solve_forward(beta=0.4, alpha=1.0, gamma=0.0, x0=1.0, t_query=2.0)
_EXPECTED = 0.6703 * (-0.3796 + (0.2 / np.sqrt(0.96)) * 0.9251)
assert abs(_x - _EXPECTED) < 5e-3, (
    f"{NAME} self-test: got {_x:.6f}, expected ≈ {_EXPECTED:.6f}"
)
del _x
