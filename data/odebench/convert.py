"""Convert ODEBench (Strogatz nonlinear systems from ODEFormer) into the
5-field JSONL schema used by the Mamo harness/training pipelines.

Each ODEBench record carries 2 distinct initial conditions and a 512-step
reference trajectory per IC. We emit one Mamo-style record per (system, IC):

    {"id": int,
     "Question": "<physical setup> + <substituted ODE> + <ICs> + ask y_0(t_max)",
     "Answer":   "<y_0 at t_max from reference solver>",
     "Category": "ordinary_differential_equation",
     "Type":     "first_order_equation" if dim==1 else "system_equation",
     "Source":   "odebench:<id>:<ic>"}

Records flagged "(chaotic)" in their eq_description are excluded by default —
chaotic trajectories diverge under tiny solver-tolerance changes, so a
scalar y(t_max) comparison at 1% tolerance can't distinguish "the model got
the modeling right" from "the model picked a slightly different rtol".
Pass --include-chaotic to keep them anyway.

Usage:
    python data/odebench/convert.py --out data/odebench/odebench.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parse_var_description(s: str) -> list[str]:
    """Parse `var_description` (e.g. "x_0: position, x_1: velocity") -> ["position", "velocity"]."""
    out = []
    for piece in s.split(","):
        piece = piece.strip()
        if ":" in piece:
            _, name = piece.split(":", 1)
            out.append(name.strip())
        else:
            out.append(piece)
    return out


def split_equation(eq_string: str, dim: int) -> list[str]:
    """ODEBench packs multi-dim eqs as `expr_0 | expr_1 | ...`. Split safely."""
    parts = [p.strip() for p in eq_string.split("|")]
    if len(parts) != dim:
        raise ValueError(f"expected {dim} eq parts, got {len(parts)} from {eq_string!r}")
    return parts


def render_question(rec: dict, ic_idx: int, t_max: float) -> str:
    dim = rec["dim"]
    init = rec["init"][ic_idx]
    var_names = parse_var_description(rec["var_description"])
    if len(var_names) != dim:
        var_names = [f"x_{i}" for i in range(dim)]

    # Use the substituted form (constants already plugged in) — no need to
    # describe c_0, c_1, ... separately. `substituted[0]` is a list of length
    # `dim`, one expression per state variable.
    sub_eqs = rec["substituted"][0]
    if len(sub_eqs) != dim:
        # Fall back to splitting the raw eq if substituted form is missing.
        sub_eqs = split_equation(rec["eq"], dim)

    setup = f"Consider the system known as: {rec['eq_description']}."
    var_lines = ", ".join(
        f"$x_{i}$ ({var_names[i]})" for i in range(dim)
    )
    ode_lines = "\n".join(
        f"  d{f'x_{i}'}/dt = {sub_eqs[i]}" for i in range(dim)
    )
    ic_lines = ", ".join(f"$x_{i}(0) = {init[i]}$" for i in range(dim))

    target_var = f"x_0 ({var_names[0]})"
    question = (
        f"{setup} The state variables are {var_lines}, governed by\n"
        f"{ode_lines}\n"
        f"with initial conditions {ic_lines}. "
        f"Numerically integrate the system and find $x_0(t = {t_max:g})$. "
        f"Provide your final answer as a single number."
    )
    return question


def convert_record(rec: dict, ic_idx: int, new_id: int) -> dict | None:
    sols = rec["solutions"][0]
    if ic_idx >= len(sols):
        return None
    sol = sols[ic_idx]
    if not sol.get("success"):
        return None
    t_arr = sol["t"]
    y_arr = sol["y"]  # list[dim] of list[T]
    t_max = float(t_arr[-1])
    answer = float(y_arr[0][-1])

    return {
        "id": new_id,
        "Question": render_question(rec, ic_idx, t_max),
        "Answer": f"{answer:.6g}",
        "Category": "ordinary_differential_equation",
        "Type": "first_order_equation" if rec["dim"] == 1 else "system_equation",
        "Source": f"odebench:id_{rec['id']}:ic_{ic_idx}",
    }


CHAOTIC_RE = re.compile(r"\(chaotic\)", re.IGNORECASE)

# Records dropped because y(t_max) at 1% scalar tolerance can't separate
# modeling correctness from solver-tolerance choice on long-period orbits.
# Lorenz id=54/55 are "periodic regimes" but transient phase drift between
# default-tolerance and reference-tolerance integrations gives wildly
# different y_0(t=10) values even when both integrations are correct.
PHASE_SENSITIVE_IDS: set[int] = {54, 55}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src",
        type=Path,
        default=HERE / "strogatz_extended.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=HERE / "odebench.jsonl",
    )
    parser.add_argument(
        "--id-offset",
        type=int,
        default=20000,
        help="Starting id for converted records (avoid Mamo 1..346 and SciBench 10001..10055).",
    )
    parser.add_argument(
        "--include-chaotic",
        action="store_true",
        default=False,
        help="Keep records flagged '(chaotic)'. Default excludes them.",
    )
    parser.add_argument(
        "--include-phase-sensitive",
        action="store_true",
        default=False,
        help="Keep Lorenz periodic regimes (id 54, 55). Default excludes them.",
    )
    args = parser.parse_args()

    raw = json.loads(args.src.read_text(encoding="utf-8"))

    out_records: list[dict] = []
    skipped_chaotic = 0
    skipped_phase = 0
    skipped_other = 0
    next_id = args.id_offset + 1

    for rec in raw:
        if not args.include_chaotic and CHAOTIC_RE.search(rec.get("eq_description", "")):
            skipped_chaotic += len(rec.get("init", []))
            continue
        if not args.include_phase_sensitive and rec.get("id") in PHASE_SENSITIVE_IDS:
            skipped_phase += len(rec.get("init", []))
            continue
        n_ic = len(rec.get("init", []))
        for ic_idx in range(n_ic):
            try:
                out = convert_record(rec, ic_idx, next_id)
            except Exception as e:
                print(f"  warning: id={rec['id']} ic={ic_idx} skipped ({e})")
                skipped_other += 1
                continue
            if out is None:
                skipped_other += 1
                continue
            out_records.append(out)
            next_id += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in out_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_type: dict[str, int] = {}
    for r in out_records:
        by_type[r["Type"]] = by_type.get(r["Type"], 0) + 1

    print(f"wrote {len(out_records)} records to {args.out}")
    for t, n in sorted(by_type.items()):
        print(f"  {t}: {n}")
    print(
        f"skipped {skipped_chaotic} chaotic instances, "
        f"{skipped_phase} phase-sensitive (Lorenz periodic), "
        f"{skipped_other} other"
    )


if __name__ == "__main__":
    main()
