#!/usr/bin/env bash
# Run a single model across all four (tier, style) cells of the hard-ODE
# staircase: hard×explicit, hard×modeling, extreme×explicit, extreme×modeling.
#
# Usage:
#   eval/run_hard_ode_all_cells.sh <provider> <model> <slug> [base_model] [renderer]
#
# Cells run sequentially; if a cell already has a non-empty results.jsonl
# we skip it (cheap idempotency for resuming).
set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "usage: $0 <provider> <model> <slug> [base_model] [renderer]"
    exit 2
fi

provider="$1"
model="$2"
slug="$3"
base_model="${4:-}"
renderer="${5:-}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

for cell in "hard explicit" "hard modeling" "extreme explicit" "extreme modeling"; do
    set -- $cell  # split into $1=tier $2=style
    tier=$1
    style=$2

    case "$tier" in
        hard)    tier_tag="" ;;
        extreme) tier_tag="_extreme" ;;
    esac
    case "$style" in
        explicit) style_tag="" ;;
        modeling) style_tag="_modeling" ;;
    esac

    out="$REPO/results/hard_ode${tier_tag}${style_tag}_${slug}"
    if [[ -s "$out/results.jsonl" ]]; then
        echo "[$slug] tier=$tier style=$style: results.jsonl already exists, skipping"
        continue
    fi

    "$REPO/eval/run_hard_ode_sweep.sh" "$provider" "$model" "$slug" "$tier" "$style" "$base_model" "$renderer"
done

echo "[$slug] all cells complete"
