"""Custom-eval template: two-mass three-spring coupled oscillator.

Physics: two masses m_1, m_2 on a frictionless line, anchored to walls
on either side by springs of stiffness k_1 (left wall to m_1) and k_3
(m_2 to right wall), with a coupling spring of stiffness k_2 between
the two masses. Equilibrium positions: x_1 = 0, x_2 = 0. Equations:

    m_1·x_1'' = -k_1·x_1 + k_2·(x_2 - x_1)
    m_2·x_2'' = -k_2·(x_2 - x_1) - k_3·x_2

with initial conditions x_i(0), v_i(0). Question asks for x_1(t)
at a specified t.

Stratification by coupling strength η = k_2 / max(k_1, k_3):
- weak (η < 0.3): nearly-independent oscillators
- medium (0.3 ≤ η < 1.5): standard coupled motion (beats)
- strong (η ≥ 1.5): masses nearly rigidly linked

Pure prose: model has to derive both equations of motion (Newton's
second law per mass) plus the coupling-spring force (which depends on
the *relative* displacement).

Always SI.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import SolverError, answer_is_valid, emit_with_retry, format_answer  # noqa: E402

NAME = "coupled_oscillators"
ODE_TYPE = "second_order_equation"

COUPLING_BANDS: dict[str, tuple[float, float]] = {
    "weak": (0.05, 0.25),
    "medium": (0.5, 1.2),
    "strong": (1.8, 4.0),
}


def _solve(m1: float, m2: float, k1: float, k2: float, k3: float,
           x1_0: float, v1_0: float, x2_0: float, v2_0: float,
           t_query: float) -> float:
    def rhs(_t, y):
        x1, v1, x2, v2 = y
        a1 = (-k1 * x1 + k2 * (x2 - x1)) / m1
        a2 = (-k2 * (x2 - x1) - k3 * x2) / m2
        return (v1, a1, v2, a2)

    sol = solve_ivp(
        rhs, (0.0, t_query), [x1_0, v1_0, x2_0, v2_0],
        method="RK45", rtol=1e-10, atol=1e-12, max_step=t_query / 200.0,
    )
    if not sol.success:
        raise SolverError(f"solve_ivp: {sol.message}")
    return float(sol.y[0, -1])


def _render_question(m1: float, m2: float, k1: float, k2: float, k3: float,
                     x1_0: float, v1_0: float, x2_0: float, v2_0: float,
                     t_query: float) -> str:
    return (
        f"Two masses slide on a frictionless horizontal track between "
        f"two fixed walls. The mass closer to the left wall, m₁ = "
        f"{m1:.4g} kg, is connected to the left wall by a linear "
        f"spring of stiffness {k1:.4g} N/m. The mass closer to the "
        f"right wall, m₂ = {m2:.4g} kg, is connected to the right "
        f"wall by a linear spring of stiffness {k3:.4g} N/m. A third "
        f"linear spring of stiffness {k2:.4g} N/m connects the two "
        f"masses to each other; this spring is at its natural length "
        f"when both masses are at their equilibrium positions. Let "
        f"x₁(t) and x₂(t) be the displacements of m₁ and m₂ from "
        f"their respective equilibrium positions, with the positive "
        f"direction taken to be toward the right wall in both cases. "
        f"At t = 0, x₁(0) = {x1_0:+.4g} m, x₁'(0) = {v1_0:+.4g} m/s, "
        f"x₂(0) = {x2_0:+.4g} m, x₂'(0) = {v2_0:+.4g} m/s. Find x₁ "
        f"(in m) at t = {t_query:g} s. Provide your final answer as "
        f"a single number."
    )


def _sample_and_render(rng: np.random.Generator) -> dict | None:
    seed = int(rng.integers(0, 2**31 - 1))
    sub = np.random.default_rng(seed)

    band_name = str(sub.choice(list(COUPLING_BANDS.keys())))
    eta_lo, eta_hi = COUPLING_BANDS[band_name]
    eta = float(sub.uniform(eta_lo, eta_hi))

    m1 = float(sub.uniform(0.5, 3.0))
    m2 = float(sub.uniform(0.5, 3.0))
    k1 = float(sub.uniform(20.0, 100.0))
    k3 = float(sub.uniform(20.0, 100.0))
    k2 = eta * max(k1, k3)

    x1_0 = float(sub.uniform(-0.5, 0.5))
    x2_0 = float(sub.uniform(-0.5, 0.5))
    v1_0 = float(sub.uniform(-0.5, 0.5))
    v2_0 = float(sub.uniform(-0.5, 0.5))

    omega_n = np.sqrt(min(k1, k3) / max(m1, m2))
    period_n = 2.0 * np.pi / omega_n
    t_query = float(sub.uniform(0.5, 3.0)) * period_n

    x1_at_t = _solve(m1, m2, k1, k2, k3, x1_0, v1_0, x2_0, v2_0, t_query)

    initial_amp = max(abs(x1_0), abs(x2_0), abs(v1_0) / omega_n, abs(v2_0) / omega_n, 0.01)
    if abs(x1_at_t) < 0.05 * initial_amp:
        return None
    if not answer_is_valid(x1_at_t):
        return None

    return {
        "id": 0,
        "Question": _render_question(m1, m2, k1, k2, k3, x1_0, v1_0, x2_0, v2_0, t_query),
        "Answer": format_answer(x1_at_t, sig_figs=4),
        "Category": "ordinary_differential_equation",
        "Type": ODE_TYPE,
        "Source": f"templates:{NAME}:band={band_name}:seed={seed}",
    }


def generate(n: int = 30, seed: int = 42) -> list[dict]:
    return emit_with_retry(_sample_and_render, n=n, seed=seed)


# Symmetric system: m1=m2=1, k1=k3=4, k2=2, x1(0)=1, others=0.
# Normal mode 1 (in-phase): omega_a = 2, x1 = x2.
# Normal mode 2 (out-of-phase): omega_b = sqrt(8) ≈ 2.828, x1 = -x2.
# x1(0)=1 decomposes as 0.5 in each mode → x1(t) = 0.5·cos(2t) + 0.5·cos(2.828t).
_x = _solve(m1=1.0, m2=1.0, k1=4.0, k2=2.0, k3=4.0,
            x1_0=1.0, v1_0=0.0, x2_0=0.0, v2_0=0.0, t_query=2.0)
_EXPECTED = 0.5 * np.cos(2.0 * 2.0) + 0.5 * np.cos(np.sqrt(8.0) * 2.0)  # ≈ -0.4793
assert abs(_x - _EXPECTED) < 0.001, f"{NAME} self-test: got {_x:.4f}, expected {_EXPECTED:.4f}"
del _x
