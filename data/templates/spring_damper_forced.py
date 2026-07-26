"""Custom-eval template: sinusoidally-forced mass-spring-damper.

Physics:

    m·u''(t) + c·u'(t) + k·u(t) = F_0 · cos(ω_d · t),
    u(0) = u_0,   u'(0) = v_0

Question asks for u(t) at a specified t. Stratification is by
ω_d / ω_n where ω_n = √(k/m): the model's failure modes differ
sharply between off-resonance ("forcing dominates after transient
decays") and near-resonance ("amplitude growth, transient/steady-state
beat patterns").

Pure prose: no equation given; the model has to derive Newton's
second law with three force terms (spring, damper, sinusoidal driver).

Always SI.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import SolverError, answer_is_valid, emit_with_retry, format_answer  # noqa: E402

NAME = "spring_damper_forced"
ODE_TYPE = "second_order_equation"

FREQ_BANDS: dict[str, tuple[float, float]] = {
    "below_resonance": (0.2, 0.6),     # ω_d/ω_n
    "near_resonance": (0.9, 1.1),
    "above_resonance": (1.5, 3.0),
}


def _solve(m: float, c: float, k: float, F_0: float, omega_d: float,
           u_0: float, v_0: float, t_query: float) -> float:
    def rhs(t, y):
        u, v = y
        return (v, (F_0 * np.cos(omega_d * t) - c * v - k * u) / m)

    sol = solve_ivp(
        rhs, (0.0, t_query), [u_0, v_0],
        method="RK45", rtol=1e-10, atol=1e-12, max_step=t_query / 200.0,
    )
    if not sol.success:
        raise SolverError(f"solve_ivp: {sol.message}")
    return float(sol.y[0, -1])


def _render_question(m: float, c: float, k: float, F_0: float, omega_d: float,
                     u_0: float, v_0: float, t_query: float) -> str:
    return (
        f"A mass of {m:.4g} kg slides on a frictionless horizontal "
        f"surface and is attached to a fixed wall by a linear spring "
        f"with stiffness {k:.4g} N/m. A dashpot between the mass and "
        f"the wall produces a damping force opposite to the mass's "
        f"velocity with magnitude {c:.4g} N·s/m times the speed. In "
        f"addition, an external horizontal force is applied to the "
        f"mass that varies sinusoidally with time as F(t) = "
        f"{F_0:.4g}·cos({omega_d:.4g}·t) N, with t in seconds. At "
        f"t = 0 the mass is at displacement {u_0:+.4g} m from "
        f"equilibrium with velocity {v_0:+.4g} m/s. Find the "
        f"displacement (in m) at t = {t_query:g} s. Provide your "
        f"final answer as a single number."
    )


def _sample_and_render(rng: np.random.Generator) -> dict | None:
    seed = int(rng.integers(0, 2**31 - 1))
    sub = np.random.default_rng(seed)

    band_name = str(sub.choice(list(FREQ_BANDS.keys())))
    ratio_lo, ratio_hi = FREQ_BANDS[band_name]
    ratio = float(sub.uniform(ratio_lo, ratio_hi))

    m = float(sub.uniform(0.5, 5.0))
    k = float(sub.uniform(20.0, 200.0))
    omega_n = np.sqrt(k / m)
    omega_d = ratio * omega_n
    # Modest damping so transient decays in ~5 periods at most.
    zeta = float(sub.uniform(0.05, 0.3))
    c = 2.0 * zeta * np.sqrt(m * k)
    F_0 = float(sub.uniform(0.5, 10.0))
    u_0 = float(sub.uniform(-0.5, 0.5))
    v_0 = float(sub.uniform(-1.0, 1.0))

    period_n = 2.0 * np.pi / omega_n
    # Query in the transient + early steady state region (1-3 driving periods).
    t_query = float(sub.uniform(1.0, 3.0)) * (2.0 * np.pi / omega_d)

    u_at_t = _solve(m, c, k, F_0, omega_d, u_0, v_0, t_query)

    # Reject near-zero answers (signal-to-tolerance check).
    static_amplitude = F_0 / k  # rough scale
    if abs(u_at_t) < 0.05 * max(static_amplitude, abs(u_0), 0.01):
        return None
    if not answer_is_valid(u_at_t):
        return None

    return {
        "id": 0,
        "Question": _render_question(m, c, k, F_0, omega_d, u_0, v_0, t_query),
        "Answer": format_answer(u_at_t, sig_figs=4),
        "Category": "ordinary_differential_equation",
        "Type": ODE_TYPE,
        "Source": f"templates:{NAME}:band={band_name}:seed={seed}",
    }


def generate(n: int = 30, seed: int = 42) -> list[dict]:
    return emit_with_retry(_sample_and_render, n=n, seed=seed)


_u = _solve(m=1.0, c=0.2, k=4.0, F_0=1.0, omega_d=2.0, u_0=0.0, v_0=0.0, t_query=3.0)
_EXPECTED = -0.1671  # pre-recorded
# Wide tol: this is at resonance, slightly numerically sensitive.
assert abs(_u - _EXPECTED) < 0.005, f"{NAME} self-test: got {_u:.4f}, expected {_EXPECTED}"
del _u
