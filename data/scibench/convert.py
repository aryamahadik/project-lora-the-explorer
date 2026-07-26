"""Convert SciBench's Boyce/DiPrima ODE subset (`diff.json` + `diff_sol.json`)
into the 5-field JSONL schema the Mamo harness/training pipelines expect:

    {"id": int, "Question": str, "Answer": str, "Category": str, "Type": str}

Type is heuristic — keyword classification of the problem text — since
SciBench doesn't ship order/system labels. IDs are offset by `--id-offset`
(default 10000) so they don't collide with Mamo's 1..346.

Usage:
    python data/scibench/convert.py --out data/scibench/scibench_ode.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

SECOND_ORDER_KEYWORDS = (
    "spring",
    "oscillat",
    "harmonic",
    "pendulum",
    "damping",
    "damped",
    "vibrat",
    "natural frequency",
    "quasi period",
    "$u^{\\prime \\prime}",
    "u'' +",
    "u''+",
)

SYSTEM_KEYWORDS = (
    "two interconnected tank",
    "two tanks",
    "predator",
    "prey",
    "first species",
    "second species",
    "two compartment",
    "system of differential",
    "$Q_1",
    "Q_1(t)",
)


def classify_type(problem_text: str) -> str:
    t = problem_text.lower()
    if any(k.lower() in t for k in SYSTEM_KEYWORDS):
        return "system_equation"
    if any(k.lower() in t for k in SECOND_ORDER_KEYWORDS):
        return "second_order_equation"
    return "first_order_equation"


def normalize_answer(raw: str) -> str:
    """Make `answer_number` parseable as float.

    Strips thousands-separator commas and rewrites Unicode minus (U+2212) to
    ASCII '-'. Returns the cleaned string; raises if it still doesn't parse.
    """
    cleaned = raw.strip().replace(",", "").replace("−", "-")
    float(cleaned)  # validate
    return cleaned


def build_question(problem_text: str, unit: str) -> str:
    """Append a unit-aware "print a number" hint so the model emits a single scalar."""
    body = problem_text.strip()
    unit = unit.strip()
    if unit:
        return f"{body} Provide your final answer as a single number in {unit}."
    return f"{body} Provide your final answer as a single number."


def convert_one(rec: dict, new_id: int) -> dict | None:
    try:
        answer = normalize_answer(rec["answer_number"])
    except (ValueError, KeyError):
        return None
    return {
        "id": new_id,
        "Question": build_question(rec["problem_text"], rec.get("unit", "")),
        "Answer": answer,
        "Category": "ordinary_differential_equation",
        "Type": classify_type(rec["problem_text"]),
        "Source": f"scibench:diff:{rec.get('problemid', '').strip()}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diff",
        type=Path,
        default=HERE / "diff.json",
        help="Path to SciBench diff.json (Boyce/DiPrima problems).",
    )
    parser.add_argument(
        "--diff-sol",
        type=Path,
        default=HERE / "diff_sol.json",
        help="Path to SciBench diff_sol.json (5 extra problems with worked solutions).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=HERE / "scibench_ode.jsonl",
        help="Destination JSONL in Mamo schema.",
    )
    parser.add_argument(
        "--id-offset",
        type=int,
        default=10000,
        help="Starting id for converted records (avoid collision with Mamo 1..346).",
    )
    parser.add_argument(
        "--include-sol",
        action="store_true",
        default=True,
        help="Also include the 5 records from diff_sol.json.",
    )
    args = parser.parse_args()

    raw: list[dict] = json.loads(args.diff.read_text(encoding="utf-8"))
    if args.include_sol and args.diff_sol.exists():
        raw.extend(json.loads(args.diff_sol.read_text(encoding="utf-8")))

    out_records: list[dict] = []
    skipped: list[tuple[int, str]] = []
    for i, rec in enumerate(raw):
        converted = convert_one(rec, new_id=args.id_offset + 1 + i)
        if converted is None:
            skipped.append((i, rec.get("answer_number", "<missing>")))
            continue
        out_records.append(converted)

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
    if skipped:
        print(f"skipped {len(skipped)} unparseable answers:")
        for i, ans in skipped:
            print(f"  [{i}] answer_number={ans!r}")


if __name__ == "__main__":
    main()
