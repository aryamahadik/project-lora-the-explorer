"""Combine ODE templates into per-tier eval datasets.

Reads each per-template `data/templates/<name>/instances{suffix}.jsonl`
and writes a combined `data/templates/hard_ode{tier_tag}{suffix}.jsonl`.
The suffix is empty for the explicit-equation prose (default) and
`_modeling` for the Mamo-style modeling-required prose.

Tiers:
  * `hard` (default): the 6 second-order family (large-angle pendulum,
    near-resonance, discontinuous forcing, van der Pol, Mathieu, Duffing).
    Output: `hard_ode{suffix}.jsonl`.
  * `extreme`: 5 templates targeting non-overlapping failure modes that
    forward IVP shortcuts can't solve: stiff_robertson, inverse_parameter,
    eigenvalue_shooting, painleve_ii, constrained_pendulum_dae.
    Output: `hard_ode_extreme{suffix}.jsonl`.

Usage:
    python eval/build_hard_ode_dataset.py
    python eval/build_hard_ode_dataset.py --style modeling
    python eval/build_hard_ode_dataset.py --tier extreme
    python eval/build_hard_ode_dataset.py --tier extreme --style modeling
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = ROOT / "data" / "templates"

TIERS: dict[str, list[str]] = {
    "hard": [
        "pendulum_large_angle",
        "near_resonance_detuning",
        "discontinuous_forcing",
        "van_der_pol_stiff",
        "mathieu_parametric",
        "duffing_oscillator",
    ],
    "extreme": [
        "stiff_robertson",
        "inverse_parameter",
        "eigenvalue_shooting",
        "painleve_ii",
        "constrained_pendulum_dae",
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tier",
        choices=list(TIERS.keys()),
        default="hard",
        help="Which template tier to assemble (default: hard).",
    )
    parser.add_argument(
        "--style",
        choices=["explicit", "modeling"],
        default="explicit",
        help="Prose style to assemble (default: explicit).",
    )
    args = parser.parse_args()
    suffix = "" if args.style == "explicit" else "_modeling"
    tier_tag = "" if args.tier == "hard" else f"_{args.tier}"
    out = TEMPLATES_DIR / f"hard_ode{tier_tag}{suffix}.jsonl"
    template_names = TIERS[args.tier]

    rows: list[dict] = []
    for name in template_names:
        path = TEMPLATES_DIR / name / f"instances{suffix}.jsonl"
        if not path.exists():
            raise SystemExit(
                f"missing {path}\n"
                f"  run: python data/templates/generate.py --style {args.style}"
            )
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                rows.append(json.loads(line))
        print(f"  {name:28s} {len(rows):4d} cumulative")

    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(rows)} records -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
