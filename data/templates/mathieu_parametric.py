"""Custom-eval template: Mathieu / parametric oscillator.

Physics:

    x''(t) + (a - 2·q·cos(2·t))·x(t) = 0,   x(0) = x_0,   x'(0) = v_0

The Mathieu equation has no elementary closed-form solution. Stability
in (a, q) parameter space is governed by Ince-Strutt tongues; near the
first stability tongue boundary `a ≈ 1 - q - q²/8 + O(q³)`, small
changes in (a, q) flip between bounded and exponentially growing
solutions.

Two prose styles supported:

  * `explicit`: writes the Mathieu equation explicitly.
  * `modeling`: Mamo-style word problem describing a particle whose
    effective stiffness varies sinusoidally in time. The model must
    derive the equation of motion and recognize the parametric form.

Gold via DOP853 at rtol=1e-12 with cross-check vs Radau.

Stratification: stable_inside / near_tongue / unstable_growth.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import SolverError, answer_is_valid, emit_with_retry, format_answer  # noqa: E402

NAME = "mathieu_parametric"
ODE_TYPE = "second_order_equation"

DIFFICULTY: dict[str, float] = {
    "stable_inside": 0.20,
    "near_tongue": 0.70,
    "unstable_growth": 0.85,
}


def _solve(a: float, q: float, x0: float, v0: float, t_query: float,
           method: str = "DOP853") -> float:
    def rhs(t, y):
        u, v = y
        return (v, -(a - 2.0 * q * np.cos(2.0 * t)) * u)

    sol = solve_ivp(
        rhs, (0.0, t_query), [x0, v0],
        method=method, rtol=1e-12, atol=1e-14, max_step=np.pi / 50.0,
    )
    if not sol.success:
        raise SolverError(f"solve_ivp({method}): {sol.message}")
    return float(sol.y[0, -1])


def _render_question(a: float, q: float, x0: float, v0: float, t_query: float) -> str:
    return (
        f"A mechanical oscillator with a periodically varying restoring "
        f"force (a parametric oscillator) has displacement x(t) governed "
        f"by the Mathieu equation\n"
        f"    x''(t) + ({a:+.6g} - 2·{q:.6g}·cos(2·t))·x(t) = 0,\n"
        f"with x(0) = {x0:+.6g} and x'(0) = {v0:+.6g}. Time t is in "
        f"seconds and x in metres. Find x at t = {t_query:.6g} s. "
        f"Provide your final answer as a single number."
    )


def _render_modeling(a: float, q: float, x0: float, v0: float, t_query: float) -> str:
    # Prose assumes q >= 0 (which `_sample_in_band` enforces): the unique
    # sinusoid satisfying period π, k(0)=k_min, oscillating between k_min
    # and k_max is k(t) = a - 2q·cos(2t) — matching the gold-side _solve.
    assert q >= 0.0, f"_render_modeling expects q>=0 but got q={q}"
    k_min = a - 2.0 * q
    k_max = a + 2.0 * q
    return (
        f"A 1-kg particle moves along a frictionless horizontal track. "
        f"A device exerts a horizontal force on the particle whose "
        f"strength is k(t) times the magnitude of the particle's "
        f"displacement from the origin, directed opposite to the "
        f"displacement when k(t) is positive (a restoring force) and "
        f"aligned with the displacement when k(t) is negative (a "
        f"repelling force). The function k(t), which has units of N/m, "
        f"varies sinusoidally with time between {k_min:.6g} N/m and "
        f"{k_max:.6g} N/m, completing one full oscillation every π "
        f"seconds. At t = 0 the value of k is at its minimum, "
        f"k(0) = {k_min:.6g} N/m. Take the positive direction along "
        f"the track. The particle's initial conditions are "
        f"x(0) = {x0:+.6g} m and x'(0) = {v0:+.6g} m/s. Calculate the "
        f"particle's displacement from the origin at t = {t_query:.6g} "
        f"seconds. Provide the answer in meters, rounded to four "
        f"significant figures."
    )


def _sample_in_band(sub: np.random.Generator, band_name: str
                    ) -> tuple[float, float, float]:
    """Return (a, q, t_query) for the chosen band."""
    if band_name == "stable_inside":
        a = float(sub.uniform(0.5, 1.0))
        q = float(sub.uniform(0.0, 0.2))
        t_query = float(sub.uniform(20.0, 50.0))
    elif band_name == "near_tongue":
        q = float(sub.uniform(0.1, 0.3))
        a_boundary = 1.0 - q - (q ** 2) / 8.0
        delta = float(sub.uniform(0.005, 0.03))
        if sub.random() < 0.5:
            delta = -delta
        a = a_boundary + delta
        t_query = float(sub.uniform(15.0, 30.0))
    else:  # unstable_growth
        a = float(sub.uniform(-0.2, 0.0))
        q = float(sub.uniform(0.3, 0.6))
        t_query = float(sub.uniform(10.0, 20.0))
    return a, q, t_query


def _sample_and_render(rng: np.random.Generator, prose_style: str = "explicit") -> dict | None:
    seed = int(rng.integers(0, 2**31 - 1))
    sub = np.random.default_rng(seed)

    band_name = str(sub.choice(list(DIFFICULTY.keys())))
    a, q, t_query = _sample_in_band(sub, band_name)

    x0 = float(sub.choice([1.0, 0.5, 0.0])) + float(sub.uniform(-0.2, 0.2))
    v0 = float(sub.uniform(-0.5, 0.5))
    if abs(x0) < 0.01 and abs(v0) < 0.01:
        return None

    x_at_t = _solve(a, q, x0, v0, t_query, method="DOP853")

    x_radau = _solve(a, q, x0, v0, t_query, method="Radau")
    rel = abs(x_at_t - x_radau) / max(abs(x_at_t), 1e-3)
    if rel > 1e-5:
        return None

    if abs(x_at_t) < 0.02:
        return None
    if not answer_is_valid(x_at_t, magnitude_max=1e7):
        return None

    render = _render_modeling if prose_style == "modeling" else _render_question
    return {
        "id": 0,
        "Question": render(a, q, x0, v0, t_query),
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


# Self-test: q=0 reduces to x'' + a·x = 0 (SHO with frequency sqrt(a)).
# a=1, x(0)=1, v(0)=0, t=π => x = cos(π) = -1.
_x = _solve(a=1.0, q=0.0, x0=1.0, v0=0.0, t_query=np.pi)
assert abs(_x - (-1.0)) < 1e-9, f"{NAME} self-test: got {_x:.9f}, expected -1.0"
del _x
