"""Apply Mamo gold-label corrections to the ODE dataset.

Reads `analysis/mamo_label_corrections.json`, rewrites the matching entries
in `Mamo/data/ode/mamo_ode.jsonl` with the corrected `Answer` values, and
preserves the original at `mamo_ode_original.jsonl`.

Idempotent: rerunning with the same corrections file is a no-op (already-
corrected entries match the target value and are left in place). New
corrections appended to the JSON will be applied on the next run.

Usage:
    python analysis/apply_mamo_corrections.py
    python analysis/apply_mamo_corrections.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAMO_PATH = ROOT / "Mamo" / "data" / "ode" / "mamo_ode.jsonl"
ORIGINAL_PATH = ROOT / "Mamo" / "data" / "ode" / "mamo_ode_original.jsonl"
CORRECTIONS_PATH = ROOT / "analysis" / "mamo_label_corrections.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would change without writing the file")
    args = parser.parse_args()

    if not ORIGINAL_PATH.exists():
        print(f"Backing up original dataset → {ORIGINAL_PATH.relative_to(ROOT)}")
        shutil.copy2(MAMO_PATH, ORIGINAL_PATH)
    else:
        print(f"Backup already exists at {ORIGINAL_PATH.relative_to(ROOT)} — leaving untouched")

    corrections = json.loads(CORRECTIONS_PATH.read_text())["corrections"]
    by_qid = {int(qid): entry for qid, entry in corrections.items()}
    print(f"Loaded {len(by_qid)} corrections from {CORRECTIONS_PATH.relative_to(ROOT)}")

    rows = []
    with ORIGINAL_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))

    changed = 0
    already_correct = 0
    not_found = 0

    for row in rows:
        qid = row["id"]
        if qid not in by_qid:
            continue
        target = by_qid[qid]["corrected_answer"]
        if str(row["Answer"]).strip() == str(target).strip():
            already_correct += 1
            continue
        print(f"  qid={qid:>3}  '{row['Answer']}' → '{target}'")
        row["Answer"] = target
        changed += 1

    seen_qids = {row["id"] for row in rows}
    for qid in by_qid:
        if qid not in seen_qids:
            print(f"  WARNING: correction qid={qid} has no matching row in dataset")
            not_found += 1

    print(f"\nSummary: {changed} corrections applied, "
          f"{already_correct} already correct, {not_found} not found in dataset")

    if args.dry_run:
        print("(dry-run — not writing file)")
        return

    if changed == 0:
        print("No changes to write.")
        return

    with MAMO_PATH.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {MAMO_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
