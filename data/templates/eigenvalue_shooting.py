"""Eigenvalue-shooting template: critical buckling load of a non-uniform column.

Problem: a pinned-pinned column of length L with spatially varying
flexural rigidity EI(x) under axial compressive load P. The deflected-
shape moment balance is

    EI(x) · y''(x) + P · y(x) = 0,    y(0) = y(L) = 0,

equivalently y''(x) + λ · g(x) · y(x) = 0 with g(x) = 1/EI(x), λ = P.
The smallest positive P at which a non-trivial y exists is the
critical buckling load. For constant EI = 1 and L = 1, P = π² ≈ 9.870.
For EI(x) = 1 + c·x·(L-x) (concave-up in the middle, c > 0), the
critical load is larger than π²/L² and depends nonlinearly on c.

Gold pipeline:
  * shoot: integrate the IVP y(0)=0, y'(0)=1 with `solve_ivp(DOP853)`,
    return y(L).
  * sweep: scan a coarse grid of P, record the first sign change of
    y(L) past P=0.
  * polish: brentq on the bracket → P_critical to ~1e-9.

Naive forward IVP solvers don't apply (this is a BVP eigenvalue
problem); scipy's `solve_bvp` doesn't directly handle the unknown-
eigenvalue case. The model must compose shooting + root finding.

Two prose styles:
  * `explicit`: states the BVP eigenvalue problem in equation form.
  * `modeling`: Mamo-voice — engineer describing a non-uniform pinned-
    pinned column under axial load, asks for the smallest buckling
    force. The model must derive the Euler buckling equation.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import SolverError, answer_is_valid, emit_with_retry, format_answer  # noqa: E402

NAME = "eigenvalue_shooting"
ODE_TYPE = "boundary_eigenvalue_problem"

DIFFICULTY: dict[str, float] = {
    "weak_perturbation":     0.70,  # c ∈ [0.5, 2.0]
    "moderate_perturbation": 0.85,  # c ∈ [2.0, 6.0]
    "strong_perturbation":   0.90,  # c ∈ [6.0, 14.0]
}


def _shoot(lam: float, g_func: Callable[[float], float], L: float) -> float:
    """Integrate y'' + lam·g(x)·y = 0, y(0)=0, y'(0)=1 over [0, L]; return y(L)."""
    def rhs(x, y):
        u, du = y
        return (du, -lam * g_func(x) * u)

    sol = solve_ivp(
        rhs, (0.0, L), [0.0, 1.0],
        method="DOP853", rtol=1e-12, atol=1e-14,
        max_step=L / 1000.0,
    )
    if not sol.success:
        raise SolverError(f"shoot(λ={lam}): {sol.message}")
    return float(sol.y[0, -1])


def _smallest_eigenvalue(
    g_func: Callable[[float], float], L: float,
    lam_max: float = 200.0, n_grid: int = 250,
) -> float:
    """Smallest λ > 0 with y(L; λ) = 0. Uses coarse sweep then brentq.

    Robust to small numerical wiggles near λ = 0 by starting the sweep
    at a small positive λ.
    """
    grid = np.linspace(0.1, lam_max, n_grid)
    residuals = np.empty(n_grid)
    for i, lam in enumerate(grid):
        residuals[i] = _shoot(float(lam), g_func, L)

    for i in range(n_grid - 1):
        if residuals[i] * residuals[i + 1] < 0.0:
            try:
                return float(brentq(
                    lambda lam: _shoot(float(lam), g_func, L),
                    grid[i], grid[i + 1],
                    xtol=1e-10, rtol=1e-12, maxiter=200,
                ))
            except (ValueError, RuntimeError) as e:
                raise SolverError(f"brentq: {e}") from e
    raise SolverError(f"no eigenvalue in (0, {lam_max}]")


def _make_g(c: float, L: float) -> Callable[[float], float]:
    """g(x) = 1 / (1 + c·x·(L-x)), corresponding to EI(x) = 1 + c·x·(L-x)."""
    def g(x: float) -> float:
        return 1.0 / (1.0 + c * x * (L - x))
    return g


def _render_question(c: float, L: float, P_crit: float) -> str:
    return (
        f"Find the smallest positive value of λ for which the boundary-"
        f"value problem\n"
        f"    y''(x) + λ · g(x) · y(x) = 0,   y(0) = y({L:.6g}) = 0,\n"
        f"with g(x) = 1 / (1 + {c:.6g}·x·({L:.6g} − x)) on x ∈ [0, "
        f"{L:.6g}], admits a non-trivial solution. Provide your final "
        f"answer as a single number."
    )


def _render_modeling(c: float, L: float, P_crit: float) -> str:
    return (
        f"A slender column of length {L:.6g} m is mounted vertically and "
        f"pinned at both ends — meaning that each end is free to rotate "
        f"about a horizontal axis but cannot translate sideways. The "
        f"column's flexural rigidity (the product of elastic modulus and "
        f"second moment of area) varies along the length according to "
        f"EI(x) = 1.0 + {c:.6g} · x · ({L:.6g} − x), where x is the "
        f"distance from the bottom end in metres and EI is in N·m². A "
        f"vertical compressive force P is applied at the top end and "
        f"directed along the undeflected axis. As P is increased from "
        f"zero, the column initially remains straight; at a critical "
        f"value of P, however, a non-trivial laterally-deflected "
        f"equilibrium configuration becomes possible (with zero lateral "
        f"deflection at both pinned ends). Determine this critical "
        f"compressive force. Provide the answer in newtons, rounded to "
        f"four significant figures."
    )


def _sample_in_band(sub: np.random.Generator, band_name: str
                    ) -> tuple[float, float]:
    """Return (c, L)."""
    if band_name == "weak_perturbation":
        c = float(sub.uniform(0.5, 2.0))
    elif band_name == "moderate_perturbation":
        c = float(sub.uniform(2.0, 6.0))
    else:  # strong_perturbation
        c = float(sub.uniform(6.0, 14.0))
    L = float(sub.uniform(0.6, 1.4))
    return c, L


def _sample_and_render(
    rng: np.random.Generator, prose_style: str = "explicit",
) -> dict | None:
    seed = int(rng.integers(0, 2**31 - 1))
    sub = np.random.default_rng(seed)

    band_name = str(sub.choice(list(DIFFICULTY.keys())))
    c, L = _sample_in_band(sub, band_name)

    g = _make_g(c, L)
    # For c > 0, P_crit > π²/L²; pick a generous upper bracket.
    lam_max = 6.0 * (np.pi / L) ** 2 * (1.0 + c * L * L / 4.0)

    P_crit = _smallest_eigenvalue(g, L, lam_max=lam_max, n_grid=200)

    # Cross-check with finer grid + slightly looser bracket to confirm
    # no missed sign change near the smallest eigenvalue.
    P_crit_check = _smallest_eigenvalue(g, L, lam_max=lam_max, n_grid=400)
    if abs(P_crit - P_crit_check) > 1e-6 * P_crit:
        return None

    if not answer_is_valid(P_crit, magnitude_max=1e4):
        return None

    render = _render_modeling if prose_style == "modeling" else _render_question
    return {
        "id": 0,
        "Question": render(c, L, P_crit),
        "Answer": format_answer(P_crit, sig_figs=4),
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


# Self-test: c=0, L=1 reduces to y'' + λ·y = 0 with y(0)=y(1)=0,
# eigenvalues λ_n = (n·π)². Smallest = π² ≈ 9.8696.
_g0 = _make_g(c=0.0, L=1.0)
_lam = _smallest_eigenvalue(_g0, L=1.0, lam_max=50.0, n_grid=200)
_EXPECTED = np.pi * np.pi
assert abs(_lam - _EXPECTED) < 1e-5, (
    f"{NAME} self-test: got {_lam:.6f}, expected π² ≈ {_EXPECTED:.6f}"
)
del _g0, _lam
