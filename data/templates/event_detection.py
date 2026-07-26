"""Event-detection template: projectile under linear air drag.

Physics: vertical projectile launched upward with speed v_0 at height 0,
under gravity g and linear air drag F_drag = -k·v (proportional to
velocity). The system

    m · dv/dt = -m·g - k·v
    dh/dt    =  v
    v(0) = v_0,  h(0) = 0

has analytical solutions for v(t) and h(t):

    v(t) = (v_0 + m·g/k) · exp(-k·t/m) - m·g/k
    h(t) = (m/k)·(v_0 + m·g/k)·(1 - exp(-k·t/m)) - (m·g/k)·t

Question asks for the time t > 0 at which the projectile returns to
launch height — i.e., the first positive root of h(t) = 0. There's no
closed form (it's a Lambert-W problem), so a correct solution requires
numerical root-finding (or an ODE solver with an event hook).

Mamo has zero event-detection problems. SciBench's failure analysis
showed gpt-5.4 missing 5/12 problems on event-style tasks; this fills
the gap with an unambiguous spec (single sign change, no phase issues).

Unit-system parameter rotates among:
- SI:           v_0 in m/s,    m in kg,    g = 9.81 m/s²
- imperial:     v_0 in ft/s,   m in slug,  g = 32.174 ft/s²
- mixed_si_lb:  v_0 in m/s,    m in lb,    g = 9.81 m/s² (model converts lb→kg)
- mixed_mph_kg: v_0 in mph,    m in kg,    g = 9.81 m/s² (model converts mph→m/s)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import SolverError, answer_is_valid, emit_with_retry, format_answer  # noqa: E402

NAME = "event_detection"
ODE_TYPE = "event_detection"

UNIT_SYSTEMS = ("SI", "imperial", "mixed_si_lb", "mixed_mph_kg")

# Conversion constants
_FT_PER_M = 3.28084
_M_PER_FT = 1.0 / _FT_PER_M
_LB_PER_KG = 2.20462
_KG_PER_LB = 1.0 / _LB_PER_KG
_KG_PER_SLUG = 14.5939
_M_PER_S_PER_MPH = 0.44704

_G_SI = 9.81  # m/s² — use this consistently in references for stability.


def _to_si(v_0: float, m: float, k: float, unit_system: str) -> tuple[float, float, float]:
    """Convert (v_0, m, k) from the prose unit-system to SI (m/s, kg, kg/s).

    1 slug/s = 14.594 kg/s (mass per time conversion uses the slug→kg factor only —
    the velocity unit is shared on both sides of F = k·v).
    """
    if unit_system == "SI":
        return v_0, m, k
    if unit_system == "imperial":
        return v_0 * _M_PER_FT, m * _KG_PER_SLUG, k * _KG_PER_SLUG
    if unit_system == "mixed_si_lb":
        return v_0, m * _KG_PER_LB, k
    if unit_system == "mixed_mph_kg":
        return v_0 * _M_PER_S_PER_MPH, m, k
    raise ValueError(unit_system)


def _solve_return_time(v_0_si: float, m_si: float, k_si: float) -> float:
    """First t > 0 with h(t) = 0, all inputs in SI. Returns time in seconds."""
    if k_si <= 0 or m_si <= 0 or v_0_si <= 0:
        raise SolverError("non-positive parameters")

    g = _G_SI
    tau = m_si / k_si      # drag time constant
    v_term = m_si * g / k_si

    def h(t: float) -> float:
        return tau * (v_0_si + v_term) * (1.0 - np.exp(-t / tau)) - v_term * t

    # Vacuum return time = 2*v_0/g; with drag, return time is shorter on the
    # ascent and longer on descent. A safe upper bracket is several vacuum times.
    t_lo = 1e-6
    t_hi = max(8.0 * v_0_si / g, 1.0)
    # h starts at 0, peaks at t_peak = tau*ln(1 + v_0/v_term), comes back through 0.
    # h(t_hi) must be negative for brentq.
    if h(t_hi) >= 0:
        # Project further out; absurd ranges resampled by the driver.
        t_hi *= 4.0
        if h(t_hi) >= 0:
            raise SolverError(f"h(t_hi={t_hi}) = {h(t_hi)} not negative")

    # Skip the trivial t=0 root: bracket starts after the apex.
    t_peak = tau * np.log(1.0 + v_0_si / v_term)
    if not np.isfinite(t_peak) or t_peak <= 0:
        raise SolverError(f"unphysical apex t={t_peak}")

    try:
        return float(brentq(h, t_peak, t_hi, xtol=1e-9, rtol=1e-12, maxiter=200))
    except (ValueError, RuntimeError) as e:
        raise SolverError(f"brentq: {e}") from e


def _render_question(v_0: float, m: float, k: float, unit_system: str) -> str:
    if unit_system == "SI":
        v_unit, m_unit, k_unit = "m/s", "kg", "kg/s"
        g_clause = "Take g = 9.81 m/s²."
    elif unit_system == "imperial":
        v_unit, m_unit, k_unit = "ft/s", "slug", "slug/s"
        g_clause = "Take g = 32.174 ft/s²."
    elif unit_system == "mixed_si_lb":
        v_unit, m_unit, k_unit = "m/s", "lb", "kg/s"
        g_clause = "Take g = 9.81 m/s²."
    elif unit_system == "mixed_mph_kg":
        v_unit, m_unit, k_unit = "mph", "kg", "kg/s"
        g_clause = "Take g = 9.81 m/s²."
    else:
        raise ValueError(unit_system)
    return (
        f"A small projectile of mass {m:.4g} {m_unit} is launched straight up "
        f"from ground level with an initial speed of {v_0:.4g} {v_unit}. As it "
        f"travels through the air it experiences a drag force directed "
        f"opposite to its velocity, with magnitude proportional to its "
        f"instantaneous speed; the proportionality constant is "
        f"{k:.4g} {k_unit}. {g_clause} Find the time (in seconds) at which "
        f"the projectile first returns to ground level. Provide your final "
        f"answer as a single number in seconds."
    )


def _sample_and_render(rng: np.random.Generator) -> dict | None:
    seed = int(rng.integers(0, 2**31 - 1))
    sub = np.random.default_rng(seed)

    unit_system = str(sub.choice(UNIT_SYSTEMS))

    # Sample in the unit system, then convert to SI for solving.
    if unit_system == "SI":
        v_0 = float(sub.uniform(15.0, 50.0))
        m = float(sub.uniform(0.5, 5.0))
        k = float(sub.uniform(0.05, 0.5))
    elif unit_system == "imperial":
        v_0 = float(sub.uniform(50.0, 160.0))   # ft/s
        m = float(sub.uniform(0.05, 0.5))       # slug (1 slug ≈ 14.6 kg)
        k = float(sub.uniform(0.005, 0.05))     # slug/s
    elif unit_system == "mixed_si_lb":
        v_0 = float(sub.uniform(15.0, 50.0))
        m = float(sub.uniform(1.0, 10.0))       # lb
        k = float(sub.uniform(0.05, 0.5))       # kg/s
    else:  # mixed_mph_kg — the only remaining option in UNIT_SYSTEMS
        v_0 = float(sub.uniform(30.0, 110.0))   # mph
        m = float(sub.uniform(0.5, 5.0))        # kg
        k = float(sub.uniform(0.05, 0.5))       # kg/s

    v_0_si, m_si, k_si = _to_si(v_0, m, k, unit_system)
    t_return = _solve_return_time(v_0_si, m_si, k_si)

    if not answer_is_valid(t_return) or not (0.5 < t_return < 60.0):
        return None
    # Reject samples with too little drag (return time ~ vacuum time).
    vacuum_t = 2.0 * v_0_si / _G_SI
    if t_return > 0.99 * vacuum_t:
        return None

    return {
        "id": 0,
        "Question": _render_question(v_0, m, k, unit_system),
        "Answer": format_answer(t_return, sig_figs=4),
        "Category": "ordinary_differential_equation",
        "Type": ODE_TYPE,
        "Source": f"templates:{NAME}:{seed}",
    }


def generate(n: int = 20, seed: int = 42) -> list[dict]:
    return emit_with_retry(_sample_and_render, n=n, seed=seed)


# Self-test: hand-derived canonical instance.
# v_0 = 30 m/s, m = 1 kg, k = 0.2 kg/s. tau = 5 s, v_term = 49.05 m/s.
# Numerical answer pre-computed as ~5.124 s.
_t = _solve_return_time(v_0_si=30.0, m_si=1.0, k_si=0.2)
_EXPECTED_RETURN = 5.2230
assert abs(_t - _EXPECTED_RETURN) / _EXPECTED_RETURN < 0.001, (
    f"{NAME} self-test: got {_t:.4f}, expected ≈ {_EXPECTED_RETURN}"
)
del _t
