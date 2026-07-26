"""Custom-eval template: Duffing oscillator.

Physics:

    x''(t) + δ·x'(t) + α·x(t) + β·x(t)³ = γ·cos(ω·t),
    x(0) = x_0, x'(0) = v_0

Three regimes:

  hardening:   β > 0, α > 0   — stiffening spring, regular oscillation
  softening:   β < 0, α > 0   — softening spring, larger amplitudes
  chaotic:     α = 1, β = -1, δ = 0.3, γ ∈ [0.3, 0.5], ω = 1.2
               — well-known chaotic regime; sensitive to initial conditions

Two prose styles supported:

  * `explicit`: writes the Duffing equation explicitly in the prose.
  * `modeling`: Mamo-style word problem describing a block on a
    nonlinear spring with a damping dashpot and a sinusoidal external
    force. The model must combine three force terms via Newton's law
    and choose an appropriate numerical method.

Gold via solve_ivp(DOP853, rtol=1e-12) cross-checked with Radau.

All quantities are dimensionless in the explicit prose; SI units in the
modeling prose (1-kg block, N/m stiffness, etc.) — both produce the
same numerical gold because the ODE coefficients are identical.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import SolverError, answer_is_valid, emit_with_retry, format_answer  # noqa: E402

NAME = "duffing_oscillator"
ODE_TYPE = "second_order_equation"

DIFFICULTY: dict[str, float] = {
    "hardening": 0.45,
    "softening": 0.70,
    "chaotic": 0.90,
}


def _solve(delta: float, alpha: float, beta: float, gamma: float, omega: float,
           x0: float, v0: float, t_query: float, method: str = "DOP853") -> float:
    def rhs(t, y):
        u, v = y
        return (v, gamma * np.cos(omega * t) - delta * v - alpha * u - beta * u**3)

    sol = solve_ivp(
        rhs, (0.0, t_query), [x0, v0],
        method=method, rtol=1e-12, atol=1e-14, max_step=t_query / 1000.0,
    )
    if not sol.success:
        raise SolverError(f"solve_ivp({method}): {sol.message}")
    return float(sol.y[0, -1])


def _render_question(delta: float, alpha: float, beta: float, gamma: float, omega: float,
                     x0: float, v0: float, t_query: float) -> str:
    return (
        f"A nonlinear oscillator obeys the dimensionless second-order ODE\n"
        f"    x''(t) + {delta:.6g}·x'(t) + {alpha:.6g}·x(t) "
        f"{beta:+.6g}·x(t)³ = {gamma:.6g}·cos({omega:.6g}·t),\n"
        f"where x and t are already in consistent dimensionless units. "
        f"At t = 0 the system is at x(0) = {x0:+.6g} with "
        f"x'(0) = {v0:+.6g}. Find x at t = {t_query:.6g}. Provide "
        f"your final answer as a single number."
    )


def _render_modeling(delta: float, alpha: float, beta: float, gamma: float, omega: float,
                     x0: float, v0: float, t_query: float) -> str:
    if beta > 0:
        cubic_clause = (
            f"a cubic contribution that adds a further restoring force, "
            f"with magnitude equal to {beta:.6g} N times the cube of the "
            f"displacement (in m³), also directed back toward "
            f"equilibrium — so the effective stiffness grows with "
            f"displacement (a 'hardening' spring)"
        )
    else:
        cubic_clause = (
            f"a cubic contribution that opposes the linear restoring "
            f"part, with magnitude equal to {abs(beta):.6g} N times the "
            f"cube of the displacement (in m³), but directed AWAY from "
            f"equilibrium — so the effective stiffness drops with "
            f"displacement (a 'softening' spring) and can even reverse "
            f"at large enough |x|"
        )
    return (
        f"A 1-kg block slides on a frictionless horizontal surface and "
        f"is attached to a fixed wall by a nonlinear spring whose "
        f"restoring force on the block has two contributions: a linear "
        f"contribution of magnitude {alpha:.6g} N per meter of "
        f"displacement, directed back toward equilibrium; plus "
        f"{cubic_clause}. A dashpot connects the block to the wall and "
        f"exerts a damping force opposite to the block's velocity, with "
        f"magnitude {delta:.6g} N·s/m times the block's speed. Beginning "
        f"at t = 0, an external horizontal force is also applied to the "
        f"block along the spring axis, varying sinusoidally with peak "
        f"magnitude {gamma:.6g} N (achieved in the positive direction at "
        f"t = 0) and angular frequency {omega:.6g} rad/s. Take the "
        f"positive direction along the spring extension. The block "
        f"starts at displacement {x0:+.6g} m from the equilibrium "
        f"position with velocity {v0:+.6g} m/s. Calculate the "
        f"displacement of the block from equilibrium at "
        f"t = {t_query:.6g} seconds. Provide the answer in meters, "
        f"rounded to four significant figures."
    )


def _sample_in_band(sub: np.random.Generator, band_name: str
                    ) -> tuple[float, float, float, float, float]:
    """Return (delta, alpha, beta, gamma, omega) for the band."""
    if band_name == "hardening":
        alpha = float(sub.uniform(0.5, 2.0))
        beta = float(sub.uniform(0.05, 0.5))
        delta = float(sub.uniform(0.1, 0.4))
        gamma = float(sub.uniform(0.1, 0.5))
        omega_eff = np.sqrt(alpha)
        omega = float(sub.uniform(0.8, 1.5)) * omega_eff
    elif band_name == "softening":
        alpha = float(sub.uniform(0.5, 2.0))
        beta = float(sub.uniform(-0.5, -0.05))
        delta = float(sub.uniform(0.05, 0.2))
        gamma = float(sub.uniform(0.3, 1.0))
        omega_eff = np.sqrt(alpha)
        omega = float(sub.uniform(0.7, 1.3)) * omega_eff
    else:  # chaotic
        alpha = 1.0
        beta = -1.0
        delta = 0.3
        gamma = float(sub.uniform(0.3, 0.5))
        omega = 1.2
    return delta, alpha, beta, gamma, omega


def _sample_and_render(rng: np.random.Generator, prose_style: str = "explicit") -> dict | None:
    seed = int(rng.integers(0, 2**31 - 1))
    sub = np.random.default_rng(seed)

    band_name = str(sub.choice(list(DIFFICULTY.keys())))
    delta, alpha, beta, gamma, omega = _sample_in_band(sub, band_name)

    x0 = float(sub.uniform(-0.5, 0.5))
    v0 = float(sub.uniform(-0.5, 0.5))

    period_drive = 2.0 * np.pi / omega
    if band_name == "chaotic":
        t_query = float(sub.uniform(40.0, 60.0)) * period_drive
        t_query = min(t_query, 200.0)
    else:
        t_query = float(sub.uniform(5.0, 20.0)) * period_drive

    x_at_t = _solve(delta, alpha, beta, gamma, omega, x0, v0, t_query, method="DOP853")

    x_radau = _solve(delta, alpha, beta, gamma, omega, x0, v0, t_query, method="Radau")
    rel = abs(x_at_t - x_radau) / max(abs(x_at_t), 1e-3)
    if rel > 1e-4:
        return None

    if abs(x_at_t) < 0.05:
        return None
    if not answer_is_valid(x_at_t):
        return None

    render = _render_modeling if prose_style == "modeling" else _render_question
    return {
        "id": 0,
        "Question": render(delta, alpha, beta, gamma, omega, x0, v0, t_query),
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
        n=n, seed=seed, max_attempts_multiplier=20,
    )


# Self-test: β=γ=δ=0 reduces to undamped linear SHO x'' + α·x = 0.
# α=4, x(0)=1, v(0)=0, t=π => x = cos(2π) = 1.
_x = _solve(delta=0.0, alpha=4.0, beta=0.0, gamma=0.0, omega=1.0,
            x0=1.0, v0=0.0, t_query=np.pi)
assert abs(_x - 1.0) < 1e-7, f"{NAME} self-test: got {_x:.7f}, expected 1.0"
del _x
