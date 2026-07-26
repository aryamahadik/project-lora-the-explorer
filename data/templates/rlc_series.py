"""Custom-eval template: series RLC circuit transient response.

Physics: a series RLC circuit with inductance L (henries), resistance
R (ohms), and capacitance C (farads), driven by a constant voltage
source V_0. The charge q(t) on the capacitor satisfies:

    L·q'' + R·q' + q/C = V_0,
    q(0) = q_0,   q'(0) = i_0  (initial current)

Question asks for q(t) at a specified t. Stratification is by
quality factor Q = (1/R)·√(L/C):
- Q < 0.5 → overdamped
- Q ≈ 0.5 → near-critical
- Q > 0.5 → underdamped

Pure prose: model derives Kirchhoff's voltage law from "voltage drops
across each element sum to source voltage."

Always SI.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import SolverError, answer_is_valid, emit_with_retry, format_answer  # noqa: E402

NAME = "rlc_series"
ODE_TYPE = "second_order_equation"

Q_BANDS: dict[str, tuple[float, float]] = {
    "over": (0.15, 0.4),
    "near_critical": (0.45, 0.55),
    "under": (0.8, 5.0),
}


def _solve(L: float, R: float, C: float, V_0: float,
           q_0: float, i_0: float, t_query: float) -> float:
    def rhs(_t, y):
        q, i = y
        return (i, (V_0 - R * i - q / C) / L)

    sol = solve_ivp(
        rhs, (0.0, t_query), [q_0, i_0],
        method="RK45", rtol=1e-10, atol=1e-13, max_step=t_query / 200.0,
    )
    if not sol.success:
        raise SolverError(f"solve_ivp: {sol.message}")
    return float(sol.y[0, -1])


def _render_question(L: float, R: float, C: float, V_0: float,
                     q_0: float, i_0: float, t_query: float) -> str:
    return (
        f"A series RLC circuit consists of an inductor with inductance "
        f"L = {L:.4g} H, a resistor with resistance R = {R:.4g} Ω, and "
        f"a capacitor with capacitance C = {C:.4g} F, all connected in "
        f"series with a battery that maintains a constant voltage of "
        f"V = {V_0:.4g} V across the loop. At t = 0 s the charge on "
        f"the capacitor is q(0) = {q_0:.4g} C and the current flowing "
        f"in the loop is i(0) = {i_0:.4g} A (taken positive in the "
        f"direction that increases the capacitor charge). Find the "
        f"charge on the capacitor (in coulombs) at t = {t_query:g} s. "
        f"Provide your final answer as a single number."
    )


def _sample_and_render(rng: np.random.Generator) -> dict | None:
    seed = int(rng.integers(0, 2**31 - 1))
    sub = np.random.default_rng(seed)

    band_name = str(sub.choice(list(Q_BANDS.keys())))
    Q_lo, Q_hi = Q_BANDS[band_name]
    Q = float(sub.uniform(Q_lo, Q_hi))

    # Sample L, C in physical ranges; derive R from Q.
    L = float(10 ** sub.uniform(-2.0, 0.0))           # 0.01 .. 1 H
    C = float(10 ** sub.uniform(-5.0, -3.0))           # 1e-5 .. 1e-3 F
    R = (1.0 / Q) * np.sqrt(L / C)                     # ohms
    V_0 = float(sub.uniform(5.0, 25.0))                # volts
    # Steady-state charge: q_ss = C·V_0. Pick IC well away from steady.
    q_ss = C * V_0
    q_0 = float(sub.uniform(-2.0, 0.5)) * q_ss
    i_0 = 0.0  # start at rest current; many textbook IVPs do this
    omega_n = 1.0 / np.sqrt(L * C)
    period_n = 2.0 * np.pi / omega_n
    if band_name == "under":
        t_query = float(sub.uniform(0.5, 2.5)) * period_n
    elif band_name == "near_critical":
        t_query = float(sub.uniform(1.0, 3.0)) / omega_n
    else:
        decay_time = 2.0 * L / R
        t_query = float(sub.uniform(0.5, 2.0)) * decay_time

    q_at_t = _solve(L, R, C, V_0, q_0, i_0, t_query)

    if abs(q_at_t - q_ss) < 0.05 * abs(q_ss - q_0):
        return None
    if not answer_is_valid(q_at_t):
        return None

    return {
        "id": 0,
        "Question": _render_question(L, R, C, V_0, q_0, i_0, t_query),
        "Answer": format_answer(q_at_t, sig_figs=4),
        "Category": "ordinary_differential_equation",
        "Type": ODE_TYPE,
        "Source": f"templates:{NAME}:band={band_name}:seed={seed}",
    }


def generate(n: int = 30, seed: int = 42) -> list[dict]:
    return emit_with_retry(_sample_and_render, n=n, seed=seed)


_q = _solve(L=0.1, R=10.0, C=1e-3, V_0=10.0, q_0=0.0, i_0=0.0, t_query=0.05)
_EXPECTED = 0.010746  # pre-recorded
assert abs(_q - _EXPECTED) < 5e-5, f"{NAME} self-test: got {_q:.6f}, expected {_EXPECTED}"
del _q
