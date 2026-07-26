"""Re-grade existing Mamo eval results.jsonl files against the current gold.

After `apply_mamo_corrections.py` updates the Mamo dataset, the saved
`expected` field in every `results/ode_<slug>/results.jsonl` row is stale —
it was set at eval time. Models' outputs are deterministic given the prompt
(prompts didn't change), so we don't need to re-run inference. We just need
to re-check correctness using the corrected gold.

For each `results/ode_*/results.jsonl`:
  - For each row, look up the (now corrected) `Answer` from mamo_ode.jsonl
  - Recompute `correct = is_correct_numeric(output, new_answer)`
  - Update `expected` and `correct` fields
  - Rewrite the JSONL in place (preserving original at .pre_regrade backup)
  - Recompute and rewrite summary.json

Idempotent: running twice changes nothing the second time (the file already
matches the current gold). Only Mamo result dirs are touched (`ode_<slug>`);
the hard_ode / synthetic_2nd dirs use template-generated problems and are
unaffected.

Usage:
    python analysis/regrade_mamo_results.py
    python analysis/regrade_mamo_results.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
from common import is_correct_numeric  # noqa: E402

MAMO_PATH = ROOT / "Mamo" / "data" / "ode" / "mamo_ode.jsonl"
RESULTS = ROOT / "results"


def load_mamo_gold() -> dict[int, dict]:
    out = {}
    with MAMO_PATH.open() as f:
        for line in f:
            r = json.loads(line)
            out[r["id"]] = r
    return out


def regrade_one(path: Path, gold: dict[int, dict], dry_run: bool) -> dict:
    rows = []
    n_changed = 0
    n_correct_before = 0
    n_correct_after = 0
    by_change = defaultdict(int)

    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            qid = r["id"]
            if qid not in gold:
                rows.append(r)
                if r.get("correct"):
                    n_correct_before += 1
                    n_correct_after += 1
                continue
            new_answer = gold[qid]["Answer"]
            old_expected = r.get("expected")
            output = r.get("output") or ""
            was_correct = bool(r.get("correct"))
            now_correct = output.strip() and is_correct_numeric(output, new_answer)

            if was_correct:
                n_correct_before += 1
            if now_correct:
                n_correct_after += 1

            if str(old_expected) != str(new_answer) or was_correct != bool(now_correct):
                n_changed += 1
                key = f"{'✓' if was_correct else '✗'}→{'✓' if now_correct else '✗'}"
                by_change[key] += 1
                r["expected"] = new_answer
                r["correct"] = bool(now_correct)
            rows.append(r)

    if not dry_run and n_changed > 0:
        backup = path.with_suffix(path.suffix + ".pre_regrade")
        if not backup.exists():
            shutil.copy(path, backup)
        with path.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

        summary_path = path.parent / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            by_type = defaultdict(lambda: [0, 0])
            for r in rows:
                t = r.get("type") or "unknown"
                by_type[t][1] += 1
                if r.get("correct"):
                    by_type[t][0] += 1
            total = len(rows)
            correct = sum(1 for r in rows if r.get("correct"))
            summary["correct"] = correct
            summary["total"] = total
            summary["accuracy"] = correct / total if total else 0
            summary["by_type"] = {t: {"correct": c, "total": tot} for t, (c, tot) in by_type.items()}
            backup_s = summary_path.with_suffix(".json.pre_regrade")
            if not backup_s.exists():
                shutil.copy(summary_path, backup_s)
            summary_path.write_text(json.dumps(summary, indent=2))

    return {
        "n_rows": len(rows),
        "n_changed": n_changed,
        "n_correct_before": n_correct_before,
        "n_correct_after": n_correct_after,
        "by_change": dict(by_change),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="Don't write changes; just print what would happen.")
    args = parser.parse_args()

    gold = load_mamo_gold()
    print(f"Loaded {len(gold)} Mamo gold rows from {MAMO_PATH.relative_to(ROOT)}")
    print()

    targets = sorted([d for d in RESULTS.iterdir()
                      if d.is_dir() and d.name.startswith("ode_")
                      and (d / "results.jsonl").exists()])

    print(f"{'Run':50s}  before  after  Δ  changes")
    print("-" * 95)
    for d in targets:
        # Skip ODEbench / SciBench result dirs
        if "odebench" in d.name or "scibench" in d.name:
            continue
        rj = d / "results.jsonl"
        stats = regrade_one(rj, gold, args.dry_run)
        delta = stats["n_correct_after"] - stats["n_correct_before"]
        sign = f"+{delta}" if delta > 0 else (f"{delta}" if delta < 0 else "+0")
        change_summary = ", ".join(f"{k}:{v}" for k, v in stats["by_change"].items())
        print(f"{d.name:50s}  {stats['n_correct_before']:>5}/{stats['n_rows']:<3}  "
              f"{stats['n_correct_after']:>5}/{stats['n_rows']:<3}  {sign:>4}  {change_summary}")

    print()
    if args.dry_run:
        print("(dry-run — no files written)")
    else:
        print("Regraded. Per-row results.jsonl backups saved as *.pre_regrade.")


if __name__ == "__main__":
    main()
