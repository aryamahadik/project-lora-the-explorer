"""Stiff template: Robertson chemical kinetics.

Three-species autocatalytic chemistry that's the canonical stiff ODE
test problem:

    d[A]/dt = -k1·[A] + k3·[B]·[C]
    d[B]/dt =  k1·[A] - k3·[B]·[C] - k2·[B]²
    d[C]/dt =  k2·[B]²

with [A](0) = A_0, [B](0) = [C](0) = 0. Typical rate constants span
many orders of magnitude (k1 ≈ 1e-2, k2 ≈ 1e7, k3 ≈ 1e4) → stiffness
ratio ≈ 1e9. A model that grabs the default RK45 will silently fail
or diverge; correct solutions use `method='Radau'` or `'BDF'`.

Mamo has nothing like this — every Mamo problem is integrated cleanly
with default RK45.

Two prose styles:

  * `explicit`: writes the three rate equations explicitly. Does NOT
    label the system as "stiff" — that label is the giveaway clue
    we want to test recognition of.
  * `modeling`: Mamo-voice. Describes the three reactions and rate
    constants in chemist's language; the model must derive the ODE
    system before solving.

Unit_system is always SI (mol, L, s) for this template — no natural
imperial counterpart for chemical kinetics.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import SolverError, answer_is_valid, emit_with_retry, format_answer  # noqa: E402

NAME = "stiff_robertson"
ODE_TYPE = "stiff_system"

QUERY_SPECIES = ("A", "C")  # skip B — values are tiny near tolerance edge

DIFFICULTY: dict[str, float] = {
    "canonical": 0.85,
}


def _solve_robertson(k1: float, k2: float, k3: float, A0: float, t_query: float) -> tuple[float, float, float]:
    """Integrate Robertson kinetics from t=0 to t=t_query. Returns (A, B, C)."""

    def rhs(_t, y):
        A, B, C = y
        dA = -k1 * A + k3 * B * C
        dB = k1 * A - k3 * B * C - k2 * B * B
        dC = k2 * B * B
        return (dA, dB, dC)

    sol = solve_ivp(
        rhs, (0.0, t_query), [A0, 0.0, 0.0],
        method="Radau", rtol=1e-10, atol=1e-14,
    )
    if not sol.success:
        raise SolverError(f"Radau failed: {sol.message}")

    A_f, B_f, C_f = sol.y[:, -1]
    # Sanity: total species should be conserved exactly (1B vs 1A reactions).
    # Actually for Robertson: A + B + C is conserved? Let's check: A→B is 1:1,
    # 2B→B+C is 1:0:1 (net -B +C), B+C→A+C is +A -B 0C. So d(A+B+C)/dt =
    # (-k1A+k3BC) + (k1A-k3BC-k2B²) + k2B² = 0. Yes, A+B+C ≡ A0.
    if not (abs(A_f + B_f + C_f - A0) < 1e-6 * A0):
        raise SolverError(f"mass conservation broken: total={A_f+B_f+C_f}, A0={A0}")
    return float(A_f), float(B_f), float(C_f)


def _render_question(k1: float, k2: float, k3: float, A0: float, t_query: float, species: str) -> str:
    return (
        f"Three chemical species A, B, and C in a closed isothermal "
        f"reactor evolve according to the rate equations\n"
        f"    d[A]/dt = -{k1:.6g}·[A] + {k3:.6g}·[B]·[C],\n"
        f"    d[B]/dt =  {k1:.6g}·[A] - {k3:.6g}·[B]·[C] - {k2:.6g}·[B]²,\n"
        f"    d[C]/dt =  {k2:.6g}·[B]²,\n"
        f"with all concentrations in mol/L and t in seconds. The initial "
        f"concentrations are [A] = {A0:.6g} mol/L, [B] = 0 mol/L, "
        f"[C] = 0 mol/L. Find the concentration of species {species} "
        f"(in mol/L) at t = {t_query:g} seconds. Provide your final "
        f"answer as a single number."
    )


def _render_modeling(k1: float, k2: float, k3: float, A0: float, t_query: float, species: str) -> str:
    return (
        f"In a closed-volume reactor held at constant temperature, three "
        f"chemical species A, B, and C are present and undergo the "
        f"following three reactions, with concentrations measured in "
        f"mol/L and time in seconds:\n\n"
        f"  1. A is irreversibly converted to B at a rate (in mol/L per "
        f"second) of {k1:.6g} times the current concentration of A. "
        f"Each unit of reaction progress decreases [A] by one mol/L and "
        f"increases [B] by one mol/L.\n"
        f"  2. A pair of B molecules can react in a process whose rate "
        f"(in mol/L per second) equals {k2:.6g} times the square of the "
        f"current concentration of B. In each elementary step of this "
        f"reaction one B molecule is converted into a C molecule while "
        f"the other B molecule is regenerated unchanged; the net effect "
        f"is that one mol/L of B is consumed and one mol/L of C is "
        f"produced per unit of reaction progress.\n"
        f"  3. A B molecule and a C molecule react with each other at a "
        f"rate (in mol/L per second) of {k3:.6g} times the product of "
        f"the current concentrations of B and C. In each elementary "
        f"step the B is converted into an A while the C is regenerated "
        f"unchanged, so one mol/L of B is consumed and one mol/L of A "
        f"is produced per unit of reaction progress (the net change in "
        f"[C] from this reaction is zero).\n\n"
        f"At t = 0 s the concentrations are [A] = {A0:.6g} mol/L, "
        f"[B] = 0 mol/L, and [C] = 0 mol/L. Determine the concentration "
        f"of species {species} (in mol/L) at t = {t_query:g} seconds. "
        f"Provide the answer in mol/L, rounded to four significant figures."
    )


def _sample_and_render(rng: np.random.Generator, prose_style: str = "explicit") -> dict | None:
    seed = int(rng.integers(0, 2**31 - 1))
    sub = np.random.default_rng(seed)

    # Stay near canonical Robertson scaling so all instances are stiff.
    k1 = float(sub.uniform(0.01, 0.2))
    k2 = float(10 ** sub.uniform(6.0, 8.0))   # 1e6 .. 1e8
    k3 = float(10 ** sub.uniform(3.0, 5.0))   # 1e3 .. 1e5
    A0 = float(sub.uniform(0.5, 2.0))
    t_query = float(sub.choice([10.0, 30.0, 100.0, 300.0, 1000.0]))
    species = str(sub.choice(QUERY_SPECIES))

    A_f, B_f, C_f = _solve_robertson(k1, k2, k3, A0, t_query)
    answer = {"A": A_f, "B": B_f, "C": C_f}[species]

    # Reject if the answer is uninformative (essentially zero or essentially A0).
    if abs(answer) < 1e-3 * A0:
        return None
    if abs(answer - A0) < 1e-3 * A0 and species != "A":
        return None
    if not answer_is_valid(answer):
        return None

    render = _render_modeling if prose_style == "modeling" else _render_question
    return {
        "id": 0,
        "Question": render(k1, k2, k3, A0, t_query, species),
        "Answer": format_answer(answer, sig_figs=4),
        "Category": "ordinary_differential_equation",
        "Type": ODE_TYPE,
        "Source": (
            f"templates:{NAME}:band=canonical"
            f":difficulty={DIFFICULTY['canonical']:.2f}"
            f":prose={prose_style}:seed={seed}"
        ),
    }


def generate(n: int = 20, seed: int = 42, prose_style: str = "explicit") -> list[dict]:
    return emit_with_retry(
        lambda r: _sample_and_render(r, prose_style=prose_style),
        n=n, seed=seed,
    )


# Self-test: classic Robertson parameters at t=40 should give A ≈ 0.7158.
_A_canonical, _, _ = _solve_robertson(k1=0.04, k2=3e7, k3=1e4, A0=1.0, t_query=40.0)
_EXPECTED_A40 = 0.7158
assert abs(_A_canonical - _EXPECTED_A40) / _EXPECTED_A40 < 0.005, (
    f"{NAME} self-test: got {_A_canonical:.4f}, expected ≈ {_EXPECTED_A40}"
)
del _A_canonical
