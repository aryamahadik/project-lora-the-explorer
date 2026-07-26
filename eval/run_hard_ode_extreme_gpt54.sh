#!/usr/bin/env bash
# Run the extreme-tier hard-ODE benchmark (explicit prose) against gpt-5.4.
#
# Tier-3 problems test failure modes that level-1/2 templates don't reach:
# stiff method-selection (Robertson), root-find composition
# (inverse_parameter), BVP eigenvalue shooting (eigenvalue_shooting).
#
# Output lands in results/hard_ode_extreme_openai_gpt-5-4/ and does NOT
# touch the existing tier-2 runs.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="$REPO/data/templates/hard_ode_extreme.jsonl"
HARNESS="$REPO/harness/run_mamo_ode.py"
RESULTS="$REPO/results/hard_ode_extreme_openai_gpt-5-4"

if [[ ! -f "$DATA" ]]; then
    echo "Building extreme-tier hard-ODE dataset..."
    "$REPO/.venv/bin/python" "$REPO/eval/build_hard_ode_dataset.py" --tier extreme
fi

N=$(wc -l < "$DATA" | tr -d ' ')
echo "Running $N extreme-tier hard-ODE problems against gpt-5.4..."

"$REPO/.venv/bin/python" "$HARNESS" \
    --provider openai \
    --model gpt-5.4 \
    --data-path "$DATA" \
    --type all \
    --num "$N" \
    --results-dir "$RESULTS"

echo
echo "Summary at: $RESULTS/summary.json"
