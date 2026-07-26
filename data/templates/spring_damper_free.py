"""Custom-eval template: free vibration of a mass-spring-damper.

Physics: a mass m on a linear spring with stiffness k, with a dashpot
providing viscous damping with coefficient c, undergoes free vibration:

    m·u''(t) + c·u'(t) + k·u(t) = 0,   u(0) = u_0,   u'(0) = v_0

Question asks for u(t) at a specified t. Damping ratio
ζ = c / (2·√(m·k)) is sampled from one of three bands (underdamped,
near-critical, overdamped) so the eval can be stratified by regime —
each band has different physics and different failure modes for a
fine-tuned model.

Pure prose: the model has to derive the ODE from "mass m on a spring
with stiffness k, dashpot with coefficient c," recognize Newton's
second law, and integrate.

Always SI (kg, m, N, s) — imperial would add unit-conversion noise
that's orthogonal to the modeling skill we want to measure.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import SolverError, answer_is_valid, emit_with_retry, format_answer  # noqa: E402

NAME = "spring_damper_free"
ODE_TYPE = "second_order_equation"

DAMPING_BANDS: dict[str, tuple[float, float]] = {
    "under": (0.05, 0.5),
    "near_critical": (0.85, 1.15),
    "over": (1.5, 3.0),
}


def _solve(m: float, c: float, k: float, u_0: float, v_0: float, t_query: float) -> float:
    """Integrate m·u'' + c·u' + k·u = 0 from t=0 to t_query. Return u(t_query)."""

    def rhs(_t, y):
        u, v = y
        return (v, -(c * v + k * u) / m)

    sol = solve_ivp(
        rhs, (0.0, t_query), [u_0, v_0],
        method="RK45", rtol=1e-10, atol=1e-12, max_step=t_query / 100.0,
    )
    if not sol.success:
        raise SolverError(f"solve_ivp: {sol.message}")
    return float(sol.y[0, -1])


def _render_question(m: float, c: float, k: float, u_0: float, v_0: float, t_query: float) -> str:
    return (
        f"A mass of {m:.4g} kg slides on a frictionless horizontal "
        f"surface and is attached to a fixed wall by a linear spring of "
        f"stiffness {k:.4g} N/m. A dashpot connecting the mass to the "
        f"wall provides a damping force opposite to the mass's velocity "
        f"with magnitude {c:.4g} N·s/m times the speed. At time t = 0 "
        f"the mass is at displacement {u_0:+.4g} m from its equilibrium "
        f"position and is moving with velocity {v_0:+.4g} m/s. There is "
        f"no external forcing. Find the displacement of the mass (in m) "
        f"at t = {t_query:g} s. Provide your final answer as a single "
        f"number."
    )


def _sample_and_render(rng: np.random.Generator) -> dict | None:
    seed = int(rng.integers(0, 2**31 - 1))
    sub = np.random.default_rng(seed)

    band_name = str(sub.choice(list(DAMPING_BANDS.keys())))
    zeta_lo, zeta_hi = DAMPING_BANDS[band_name]
    zeta = float(sub.uniform(zeta_lo, zeta_hi))

    m = float(sub.uniform(0.5, 5.0))
    k = float(sub.uniform(10.0, 200.0))
    c = 2.0 * zeta * np.sqrt(m * k)

    u_0 = float(sub.uniform(-1.0, 1.0))
    if abs(u_0) < 0.1:
        u_0 = 0.1 * np.sign(u_0 if u_0 != 0 else 1.0)
    v_0 = float(sub.uniform(-2.0, 2.0))

    omega_n = np.sqrt(k / m)
    period_n = 2.0 * np.pi / omega_n
    # Query at a t that's well into the dynamics: a few periods (under) or a
    # few decay-times (over). Decay time ~ 1/(zeta·omega_n).
    if band_name == "under":
        t_query = float(sub.uniform(0.5, 3.0)) * period_n
    elif band_name == "near_critical":
        t_query = float(sub.uniform(1.0, 3.0)) / omega_n
    else:  # over
        decay_time = 1.0 / (zeta * omega_n)
        t_query = float(sub.uniform(0.5, 2.0)) * decay_time

    u_at_t = _solve(m, c, k, u_0, v_0, t_query)

    # Reject if answer is in the noise floor (1% rel tolerance bites).
    initial_amplitude = np.sqrt(u_0 * u_0 + (v_0 / omega_n) ** 2)
    if abs(u_at_t) < 0.01 * initial_amplitude:
        return None
    if not answer_is_valid(u_at_t):
        return None

    return {
        "id": 0,
        "Question": _render_question(m, c, k, u_0, v_0, t_query),
        "Answer": format_answer(u_at_t, sig_figs=4),
        "Category": "ordinary_differential_equation",
        "Type": ODE_TYPE,
        "Source": f"templates:{NAME}:band={band_name}:seed={seed}",
    }


def generate(n: int = 30, seed: int = 42) -> list[dict]:
    return emit_with_retry(_sample_and_render, n=n, seed=seed)


# Self-test: a known canonical instance.
# m=1, c=0.4, k=4, u_0=1, v_0=0, t=2: zeta = 0.4/(2*2) = 0.1 (underdamped)
# omega_n = 2, omega_d = 2*sqrt(0.99) ≈ 1.9900
# u(t) = exp(-zeta*omega_n*t) * (cos(omega_d*t) + (zeta*omega_n/omega_d)*sin(omega_d*t))
_u = _solve(m=1.0, c=0.4, k=4.0, u_0=1.0, v_0=0.0, t_query=2.0)
_EXPECTED = -0.4983  # pre-recorded
assert abs(_u - _EXPECTED) < 0.001, f"{NAME} self-test: got {_u:.4f}, expected {_EXPECTED}"
del _u
