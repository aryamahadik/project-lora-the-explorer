"""BVP template: convective fin steady-state temperature.

Physics: a thin fin of length L with convective heat loss along its
length satisfies the 1D steady heat equation

    T''(x) = m² · (T(x) - T_amb)   on x ∈ [0, L]
    T(0)   = T_base                (hot wall)
    T(L)   = T_amb                 (cooled tip)

This is a two-point boundary value problem — `solve_ivp` won't help.
The model has to recognize the fin/Helmholtz equation from the prose
and use `scipy.integrate.solve_bvp` (or derive the analytical sinh/cosh
solution).

Mamo has zero BVPs; every problem is an IVP.

Always SI — no natural imperial counterpart to "convective coefficient
per square meter."
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_bvp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import SolverError, answer_is_valid, emit_with_retry, format_answer  # noqa: E402

NAME = "bvp_heat_rod"
ODE_TYPE = "boundary_value_problem"


def _solve_fin_bvp(L: float, m_sq: float, T_base: float, T_amb: float, x_query: float) -> float:
    """Solve the convective fin BVP and return T(x_query)."""

    def fun(_x, T):
        # T is shape (2, n): row 0 = T(x), row 1 = T'(x)
        return np.vstack([T[1], m_sq * (T[0] - T_amb)])

    def bc(Ta, Tb):
        return np.array([Ta[0] - T_base, Tb[0] - T_amb])

    n_mesh = 21
    x_mesh = np.linspace(0.0, L, n_mesh)
    # Linear initial guess from T_base to T_amb.
    y0 = np.zeros((2, n_mesh))
    y0[0] = T_base + (T_amb - T_base) * (x_mesh / L)
    y0[1] = (T_amb - T_base) / L

    sol = solve_bvp(fun, bc, x_mesh, y0, tol=1e-8, max_nodes=2000)
    if not sol.success:
        raise SolverError(f"solve_bvp: {sol.message}")
    if sol.rms_residuals.max() > 1e-4:
        raise SolverError(f"residual too large: {sol.rms_residuals.max()}")

    return float(sol.sol(x_query)[0])


def _render_question(
    L: float, T_base: float, T_amb: float, x_query: float,
    d: float, k_metal: float, h: float,
) -> str:
    return (
        f"A circular cylindrical pin fin of length L = {L:g} m and "
        f"diameter d = {d:g} m extends from a hot wall into a cooler "
        f"ambient environment. The fin is made of a metal with thermal "
        f"conductivity k = {k_metal:g} W/(m·K). The wall (at x = 0) is "
        f"held at temperature T_base = {T_base:g} K, and the fin tip "
        f"(at x = L) is in contact with a cooling fluid that holds it "
        f"at the ambient temperature T_amb = {T_amb:g} K. Along the "
        f"lateral surface of the fin, heat is lost to the surrounding "
        f"fluid by convection with heat-transfer coefficient "
        f"h = {h:g} W/(m²·K), so that the local heat flux out of the "
        f"surface is h·(T(x) - T_amb). Assuming steady-state, that "
        f"radial temperature variation within the fin is negligible, "
        f"and that no heat is lost from the ends except through the "
        f"specified boundary temperatures, find the temperature T at "
        f"x = {x_query:g} m. Provide your final answer as a single "
        f"number in K."
    )


def _sample_and_render(rng: np.random.Generator) -> dict | None:
    seed = int(rng.integers(0, 2**31 - 1))
    sub = np.random.default_rng(seed)

    L = float(sub.choice([0.5, 1.0, 1.5, 2.0]))
    T_base = float(sub.uniform(400.0, 600.0))
    T_amb = float(sub.uniform(280.0, 320.0))
    # Physical fin parameters. Sample wide and reject if the resulting
    # m² = 4h/(k·d) puts m·L outside [1, 5] (linear profile / saturated).
    d = float(sub.uniform(0.01, 0.05))               # diameter, m
    k_metal = float(sub.uniform(50.0, 400.0))         # W/(m·K), steel..copper
    h = float(sub.uniform(10.0, 100.0))               # W/(m²·K), natural..forced
    # P/A for a circle: π d / (π d² / 4) = 4/d.
    m_sq = 4.0 * h / (k_metal * d)
    if not (1.0 <= np.sqrt(m_sq) * L <= 5.0):
        return None
    x_query = L / 2.0

    T_mid = _solve_fin_bvp(L, m_sq, T_base, T_amb, x_query)

    # Reject if signal at midpoint is too small relative to the base→amb
    # gradient (1% relative tolerance bites near T_amb).
    delta = T_base - T_amb
    excess = T_mid - T_amb
    if not (0.1 * delta < excess < delta):
        return None
    if not answer_is_valid(T_mid):
        return None

    return {
        "id": 0,
        "Question": _render_question(L, T_base, T_amb, x_query, d, k_metal, h),
        "Answer": format_answer(T_mid, sig_figs=4),
        "Category": "ordinary_differential_equation",
        "Type": ODE_TYPE,
        "Source": f"templates:{NAME}:{seed}",
    }


def generate(n: int = 20, seed: int = 42) -> list[dict]:
    return emit_with_retry(_sample_and_render, n=n, seed=seed)


# Self-test: known canonical instance for the convective fin.
# T(x) = T_amb + (T_base - T_amb) * sinh(m(L-x)) / sinh(m·L) is the analytical
# solution for these BCs. With L=1, m=2, T_base=500, T_amb=300, x=0.5:
# T(0.5) = 300 + 200 * sinh(1)/sinh(2) = 300 + 200 * 1.1752/3.6269 ≈ 364.81
_T_canonical = _solve_fin_bvp(L=1.0, m_sq=4.0, T_base=500.0, T_amb=300.0, x_query=0.5)
_EXPECTED_T = 364.81
assert abs(_T_canonical - _EXPECTED_T) / _EXPECTED_T < 0.005, (
    f"{NAME} self-test: got {_T_canonical:.4f}, expected ≈ {_EXPECTED_T}"
)
del _T_canonical
