#!/usr/bin/env bash
# Run the hard-ODE benchmark against gpt-5.4.
#
# Output lands in results/hard_ode_openai_gpt-5-4/ — does NOT touch the
# existing Mamo run at results/ode_openai_gpt-5-4/.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="$REPO/data/templates/hard_ode.jsonl"
HARNESS="$REPO/harness/run_mamo_ode.py"
RESULTS="$REPO/results/hard_ode_openai_gpt-5-4"

if [[ ! -f "$DATA" ]]; then
    echo "Building hard-ODE dataset..."
    "$REPO/.venv/bin/python" "$REPO/eval/build_hard_ode_dataset.py"
fi

N=$(wc -l < "$DATA" | tr -d ' ')
echo "Running $N hard-ODE problems against gpt-5.4..."

"$REPO/.venv/bin/python" "$HARNESS" \
    --provider openai \
    --model gpt-5.4 \
    --data-path "$DATA" \
    --type all \
    --num "$N" \
    --results-dir "$RESULTS"

echo
echo "Summary at: $RESULTS/summary.json"
