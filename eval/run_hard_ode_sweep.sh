#!/usr/bin/env bash
# Run a single (model, tier, style) cell of the hard-ODE staircase.
#
# Usage:
#   eval/run_hard_ode_sweep.sh <provider> <model> <slug> <tier> <style> [base_model] [renderer]
#
# `tier`  ∈ {hard, extreme}
# `style` ∈ {explicit, modeling}
#
# The dataset path is derived from <tier> + <style>; the output dir is
# `results/hard_ode[<tier_tag>][<style_tag>]_<slug>/`. Slug is the result
# directory name token (e.g. `anthropic_claude-opus-4-6` or
# `tinker_qwen3-8b-sft-rl-thinking-v1`) — used so different renderers
# (thinking vs no-thinking) can land in different dirs without hitting
# slugify collisions.
set -euo pipefail

if [[ $# -lt 5 ]]; then
    echo "usage: $0 <provider> <model> <slug> <tier> <style> [base_model] [renderer]"
    exit 2
fi

provider="$1"
model="$2"
slug="$3"
tier="$4"
style="$5"
base_model="${6:-}"
renderer="${7:-}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Build dataset path.
case "$tier" in
    hard)    tier_tag="" ;;
    extreme) tier_tag="_extreme" ;;
    *)       echo "unknown tier: $tier"; exit 2 ;;
esac
case "$style" in
    explicit) style_tag="" ;;
    modeling) style_tag="_modeling" ;;
    *)        echo "unknown style: $style"; exit 2 ;;
esac

data="$REPO/data/templates/hard_ode${tier_tag}${style_tag}.jsonl"
results="$REPO/results/hard_ode${tier_tag}${style_tag}_${slug}"

if [[ ! -f "$data" ]]; then
    echo "missing dataset: $data" >&2
    exit 1
fi

n=$(wc -l < "$data" | tr -d ' ')
echo "[$slug | tier=$tier style=$style] running $n problems → $results"

cmd=(
    "$REPO/.venv/bin/python" "$REPO/harness/run_mamo_ode.py"
    --provider "$provider"
    --model "$model"
    --data-path "$data"
    --type all
    --num "$n"
    --results-dir "$results"
)
[[ -n "$base_model" ]] && cmd+=(--base-model "$base_model")
[[ -n "$renderer" ]] && cmd+=(--renderer "$renderer")
# Optional: env override for max output tokens. Needed for thinking-mode
# renderers (qwen3) where 4096 truncates mid-trace and the saved Python
# is the natural-language reasoning, causing SyntaxError.
[[ -n "${MAX_TOKENS:-}" ]] && cmd+=(--max-tokens "$MAX_TOKENS")

"${cmd[@]}"
echo "[$slug | tier=$tier style=$style] done"
