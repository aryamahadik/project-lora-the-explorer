#!/usr/bin/env bash
# Run the extreme-tier hard-ODE benchmark (modeling prose) against gpt-5.4.
#
# Same parameters and gold answers as the explicit run; only the prose
# changes (Mamo-voice physical scenarios with no embedded equations).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="$REPO/data/templates/hard_ode_extreme_modeling.jsonl"
HARNESS="$REPO/harness/run_mamo_ode.py"
RESULTS="$REPO/results/hard_ode_extreme_modeling_openai_gpt-5-4"

if [[ ! -f "$DATA" ]]; then
    echo "Building extreme-tier modeling-prose dataset..."
    "$REPO/.venv/bin/python" "$REPO/eval/build_hard_ode_dataset.py" \
        --tier extreme --style modeling
fi

N=$(wc -l < "$DATA" | tr -d ' ')
echo "Running $N extreme-tier modeling-prose problems against gpt-5.4..."

"$REPO/.venv/bin/python" "$HARNESS" \
    --provider openai \
    --model gpt-5.4 \
    --data-path "$DATA" \
    --type all \
    --num "$N" \
    --results-dir "$RESULTS"

echo
echo "Summary at: $RESULTS/summary.json"
