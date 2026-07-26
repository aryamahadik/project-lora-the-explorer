"""Custom-eval template: undamped forced oscillator near resonance.

Physics:

    m·x''(t) + k·x(t) = F_0·cos(ω·t),   x(0) = 0,   x'(0) = 0

with ω_0 = √(k/m) and detuning ε = (ω - ω_0)/ω_0 small. The exact
solution is

    x(t) = (F_0 / m) / (ω_0² - ω²) · (cos(ω·t) - cos(ω_0·t)).

Two prose styles:

  * `prose_style="explicit"` (default): gives mass, spring stiffness,
    natural frequency ω_0, and the explicit forcing function
    F(t) = F_0·cos(ω·t) with ω in rad/s.
  * `prose_style="modeling"`: gives mass and spring stiffness only
    (model must compute ω_0 = √(k/m)), and reports the forcing's
    **frequency in Hz** (not angular frequency in rad/s) — model must
    convert ω = 2π·f. Hardening per Codex review on modeling tier.

Gold is computed via the analytic formula and cross-checked against
solve_ivp(DOP853, rtol=1e-12).

SI. Mass varies in [0.4, 2.0] kg; for m=1 this reduces to the
prior dataset.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import SolverError, answer_is_valid, emit_with_retry, format_answer  # noqa: E402

NAME = "near_resonance_detuning"
ODE_TYPE = "second_order_equation"

EPS_BANDS: dict[str, tuple[float, float, str]] = {
    "small_detuning":    (0.002, 0.01,  "log"),
    "moderate_detuning": (0.01,  0.05,  "log"),
    "large_detuning":    (0.10,  0.30,  "uniform"),
}

DIFFICULTY: dict[str, float] = {
    "small_detuning": 0.85,
    "moderate_detuning": 0.55,
    "large_detuning": 0.20,
}

T_PERIODS: dict[str, tuple[float, float]] = {
    "small_detuning":    (10.0, 20.0),
    "moderate_detuning": (5.0, 10.0),
    "large_detuning":    (2.0, 5.0),
}


def _analytic(m: float, F_0: float, omega_0: float, omega: float, t: float) -> float:
    return ((F_0 / m) / (omega_0**2 - omega**2)) * (np.cos(omega * t) - np.cos(omega_0 * t))


def _solve_numeric(m: float, F_0: float, omega_0: float, omega: float,
                   t_query: float) -> float:
    inv_m = 1.0 / m

    def rhs(t, y):
        u, v = y
        return (v, inv_m * F_0 * np.cos(omega * t) - omega_0 * omega_0 * u)

    sol = solve_ivp(
        rhs, (0.0, t_query), [0.0, 0.0],
        method="DOP853", rtol=1e-12, atol=1e-14, max_step=t_query / 400.0,
    )
    if not sol.success:
        raise SolverError(f"solve_ivp: {sol.message}")
    return float(sol.y[0, -1])


def _render_question(m: float, k: float, omega_0: float, F_0: float, omega: float,
                     t_query: float) -> str:
    return (
        f"An undamped spring-mass system has mass m = {m:.4g} kg and "
        f"spring stiffness k = {k:.6g} N/m, giving a natural frequency "
        f"ω_0 = {omega_0:.6g} rad/s. The mass is initially at rest at "
        f"the equilibrium position (x(0) = 0, x'(0) = 0). For t ≥ 0 a "
        f"horizontal external force F(t) = {F_0:.6g}·cos({omega:.6g}·t) "
        f"N is applied along the spring axis (the equation of motion "
        f"is m·x'' + k·x = F(t)). Find the displacement x (in m) at "
        f"t = {t_query:.6g} s. Provide your final answer as a single "
        f"number."
    )


def _render_modeling(m: float, k: float, omega_0: float, F_0: float, omega: float,
                     t_query: float) -> str:
    f_hz = omega / (2.0 * np.pi)
    return (
        f"A {m:.4g}-kg block on a frictionless horizontal surface is "
        f"attached to a fixed wall by a spring with stiffness "
        f"{k:.6g} N/m. Air resistance is negligible. The block is "
        f"initially at rest at the equilibrium position. Beginning at "
        f"t = 0, a horizontal external force is applied to the block "
        f"along the spring axis; the force varies sinusoidally with "
        f"time, reaching peak magnitude {F_0:.6g} N in the positive "
        f"direction at t = 0 and oscillating with frequency "
        f"{f_hz:.6g} Hz. Calculate the displacement of the block "
        f"from the equilibrium position at t = {t_query:.6g} seconds, "
        f"taking the positive direction along the direction of spring "
        f"extension. Provide the answer in meters, rounded to four "
        f"significant figures."
    )


def _sample_and_render(rng: np.random.Generator, prose_style: str = "explicit") -> dict | None:
    seed = int(rng.integers(0, 2**31 - 1))
    sub = np.random.default_rng(seed)

    band_name = str(sub.choice(list(EPS_BANDS.keys())))
    eps_lo, eps_hi, mode = EPS_BANDS[band_name]
    if mode == "log":
        eps_mag = float(np.exp(sub.uniform(np.log(eps_lo), np.log(eps_hi))))
    else:
        eps_mag = float(sub.uniform(eps_lo, eps_hi))
    if sub.random() < 0.5:
        eps_mag = -eps_mag

    omega_0 = float(sub.uniform(2.0, 8.0))
    omega = omega_0 * (1.0 + eps_mag)
    F_0 = float(sub.uniform(0.5, 3.0))
    m = float(sub.uniform(0.4, 2.0))
    k = m * omega_0 * omega_0

    t_lo, t_hi = T_PERIODS[band_name]
    t_query = float(sub.uniform(t_lo, t_hi)) * (2.0 * np.pi / omega)

    beat_amp = (F_0 / m) / abs(omega_0**2 - omega**2)
    if beat_amp > 50.0:
        return None

    x_analytic = _analytic(m, F_0, omega_0, omega, t_query)

    if abs(x_analytic) < 0.05 * beat_amp or abs(x_analytic) < 0.01:
        return None
    if not answer_is_valid(x_analytic):
        return None

    x_numeric = _solve_numeric(m, F_0, omega_0, omega, t_query)
    if abs(x_analytic - x_numeric) > 1e-9 + 1e-5 * abs(x_analytic):
        return None

    render = _render_modeling if prose_style == "modeling" else _render_question
    return {
        "id": 0,
        "Question": render(m, k, omega_0, F_0, omega, t_query),
        "Answer": format_answer(x_analytic, sig_figs=4),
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


# Self-test: m=1, omega_0=1, omega=2 (eps=1), F_0=1, t=pi.
# x(t) = (1/1)·(1/(1-4))·(cos(2t)-cos(t)) = -1/3·(cos(2t)-cos(t))
# x(pi) = -1/3·(cos(2pi)-cos(pi)) = -1/3·(1-(-1)) = -2/3
_x = _analytic(m=1.0, F_0=1.0, omega_0=1.0, omega=2.0, t=np.pi)
_EXPECTED = -2.0 / 3.0
assert abs(_x - _EXPECTED) < 1e-9, f"{NAME} self-test: got {_x:.6f}, expected {_EXPECTED:.6f}"
# Cross-check: m=2 doubles k (with same ω_0); analytic divides amplitude by 2.
_x2 = _analytic(m=2.0, F_0=1.0, omega_0=1.0, omega=2.0, t=np.pi)
assert abs(_x2 - _EXPECTED / 2.0) < 1e-9, (
    f"{NAME} self-test (m=2): got {_x2:.6f}, expected {_EXPECTED/2.0:.6f}"
)
del _x, _x2
