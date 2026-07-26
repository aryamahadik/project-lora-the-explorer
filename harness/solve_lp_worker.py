"""Subprocess worker: read one .lp file, solve it, print objective to stdout.

Isolated so that CBC's C-level assertion aborts (e.g. malformed .lp files with
duplicate variables) only kill this worker, not the parent harness.

Usage:
    python harness/solve_lp_worker.py <path-to-lp-file> [max_seconds]

Output (stdout):
    On success:  a single line with the objective value, e.g. "10000.0"
    On failure:  nothing on stdout; error is on stderr and/or nonzero exit
"""

from __future__ import annotations

import sys


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: solve_lp_worker.py <lp-path> [max_seconds]", file=sys.stderr)
        return 2

    lp_path = sys.argv[1]
    max_seconds = int(sys.argv[2]) if len(sys.argv) > 2 else 30

    try:
        from mip import Model, OptimizationStatus
    except ImportError as e:
        print(f"mip not installed: {e}", file=sys.stderr)
        return 3

    model = Model(solver_name="CBC")
    model.verbose = 0
    model.read(lp_path)
    status = model.optimize(max_seconds=max_seconds)
    if status == OptimizationStatus.OPTIMAL:
        print(model.objective_value)
        return 0
    print(f"non-optimal status: {status.name}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
