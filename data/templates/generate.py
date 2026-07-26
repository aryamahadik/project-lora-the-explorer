"""Generate synthesized ODE problems from registered templates.

Each template module exposes `NAME`, `ODE_TYPE`, and
`generate(n, seed) -> list[dict]`. This driver runs all of them, assigns
final IDs (per-template ID block), and emits one JSONL per template plus
a combined `all.jsonl`.

Adding a new template:
    1. Write `data/templates/<my_template>.py` following the existing pattern.
    2. Import it below and add a `(module, id_start)` tuple to TEMPLATES.
    3. Pick an unused 100-id block.

ID scheme (avoid collisions with Mamo 1..346, SciBench 10001+, ODEBench 20001+):
    30001..30099   event_detection
    30101..30199   stiff_robertson
    30201..30299   bvp_heat_rod
    30301..30399   spring_damper_free       (custom 2nd-order eval)
    30401..30499   spring_damper_forced
    30501..30599   rlc_series
    30601..30699   coupled_oscillators
    30701..30799   pendulum_small_angle
    30801..30899   pendulum_large_angle     (hard-ODE: fully nonlinear)
    30901..30999   near_resonance_detuning
    31001..31099   discontinuous_forcing
    31101..31199   van_der_pol_stiff
    31201..31299   mathieu_parametric
    31301..31399   duffing_oscillator
    31401..31499   inverse_parameter        (extreme tier: root-find on ODE)
    31501..31599   eigenvalue_shooting      (extreme tier: buckling BVP eigenvalue)
    31601..31699   painleve_ii              (extreme tier: Painlevé II transcendent)
    31701..31799   constrained_pendulum_dae (extreme tier: rigid-rod DAE)
    31801..        next template

Usage:
    .venv/bin/python data/templates/generate.py            # all templates, n=20, seed=42
    .venv/bin/python data/templates/generate.py --n 50
    .venv/bin/python data/templates/generate.py --template event_detection
    .venv/bin/python data/templates/generate.py --style modeling   # natural-language prose
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bvp_heat_rod  # noqa: E402
import constrained_pendulum_dae  # noqa: E402
import coupled_oscillators  # noqa: E402
import discontinuous_forcing  # noqa: E402
import duffing_oscillator  # noqa: E402
import eigenvalue_shooting  # noqa: E402
import event_detection  # noqa: E402
import inverse_parameter  # noqa: E402
import mathieu_parametric  # noqa: E402
import near_resonance_detuning  # noqa: E402
import painleve_ii  # noqa: E402
import pendulum_large_angle  # noqa: E402
import pendulum_small_angle  # noqa: E402
import rlc_series  # noqa: E402
import spring_damper_forced  # noqa: E402
import spring_damper_free  # noqa: E402
import stiff_robertson  # noqa: E402
import van_der_pol_stiff  # noqa: E402

# Structural-diversity templates (event detection, stiff, BVP — Mamo gap categories).
# Used as supplementary set; not part of the primary 2nd-order eval.
TEMPLATES = [
    (event_detection, 30001),
    (stiff_robertson, 30101),
    (bvp_heat_rod, 30201),
    # Primary custom 2nd-order eval — 5 canonical mechanics/circuits families.
    # All emit Type=second_order_equation; Source field stratifies by physical band.
    (spring_damper_free, 30301),
    (spring_damper_forced, 30401),
    (rlc_series, 30501),
    (coupled_oscillators, 30601),
    (pendulum_small_angle, 30701),
    # Hard-ODE eval — categories where frontier LLMs are expected to fail.
    # Source field includes a `difficulty=` token for sensitivity analysis.
    (pendulum_large_angle, 30801),
    (near_resonance_detuning, 30901),
    (discontinuous_forcing, 31001),
    (van_der_pol_stiff, 31101),
    (mathieu_parametric, 31201),
    (duffing_oscillator, 31301),
    # Extreme-tier — non-overlapping problem classes that defeat
    # forward-IVP shortcuts: root-find composition, BVP eigenvalue,
    # stiff method-selection, Painlevé II transcendent.
    (inverse_parameter, 31401),
    (eigenvalue_shooting, 31501),
    (painleve_ii, 31601),
    (constrained_pendulum_dae, 31701),
]


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Synthesize ODE problems from registered templates."
    )
    parser.add_argument("--n", type=int, default=20, help="instances per template")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=HERE)
    parser.add_argument(
        "--template",
        type=str,
        default=None,
        help="Run only this template by NAME (default: all).",
    )
    parser.add_argument(
        "--style",
        type=str,
        choices=["explicit", "modeling"],
        default="explicit",
        help=(
            "Prose style. `explicit` (default) uses the original prose with "
            "an equation embedded; `modeling` uses Mamo-style natural language "
            "with no equation, requiring the model to derive the ODE itself. "
            "Templates that don't support `modeling` are silently skipped when "
            "this flag is set."
        ),
    )
    args = parser.parse_args()

    suffix = "" if args.style == "explicit" else "_modeling"

    combined: list[dict] = []
    for module, id_start in TEMPLATES:
        if args.template and module.NAME != args.template:
            continue
        accepts_style = "prose_style" in inspect.signature(module.generate).parameters
        if args.style == "modeling" and not accepts_style:
            print(f"  {module.NAME:25s}  (skipped — no modeling-style support)")
            continue
        kwargs = {"n": args.n, "seed": args.seed}
        if accepts_style:
            kwargs["prose_style"] = args.style
        records = module.generate(**kwargs)
        if not records:
            raise SystemExit(
                f"template {module.NAME} produced 0 records — refusing to "
                f"write an empty JSONL. Check parameter ranges or rejection "
                f"thresholds in {module.NAME}.py."
            )
        for i, r in enumerate(records):
            r["id"] = id_start + i
        per_path = args.out_dir / module.NAME / f"instances{suffix}.jsonl"
        _write_jsonl(per_path, records)
        print(f"  {module.NAME:25s}  {len(records):3d} records -> {per_path.relative_to(args.out_dir.parent)}")
        combined.extend(records)

    if not args.template:
        all_path = args.out_dir / f"all{suffix}.jsonl"
        _write_jsonl(all_path, combined)
        print(f"\ntotal: {len(combined)} records -> {all_path.relative_to(args.out_dir.parent)}")


if __name__ == "__main__":
    main()
