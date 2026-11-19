#!/bin/bash
# Module 8: Steering experiments with extracted activation differences
# Steers base model with SFT and GRPO activation differences
# to test if they produce math-related outputs.

set -e

OUTDIR="analysis_results/module8"
MODEL="Qwen/Qwen2.5-1.5B-Instruct"
PROMPTS="prompts/module8_prompts.txt"
ALPHAS="0,1,2,4,8"

if [ ! -f "$PROMPTS" ]; then
    echo "Creating prompt file: $PROMPTS"
    mkdir -p prompts
    cat > "$PROMPTS" <<'EOF'
Once upon a time in a distant land
The future of technology depends on
In the heart of the ancient forest
Scientists recently discovered that
The most important lesson I learned
When I think about the universe
The key to understanding is
Long ago, people believed that
In my opinion, the best way to
If you want to succeed, you must
EOF
fi

echo "=== Module 8: Steering Experiments ==="
echo "Model: $MODEL"
echo "Prompts: $PROMPTS ($(wc -l < $PROMPTS) prompts)"
echo "Alphas: $ALPHAS"
echo ""

# Steer with all difference vectors
for diff_file in ${OUTDIR}/*_diff.pt; do
    if [ ! -f "$diff_file" ]; then
        continue
    fi

    basename=$(basename "$diff_file" .pt)
    output_file="${OUTDIR}/${basename}_steering.jsonl"

    echo "Steering with: $basename"
    python3 scripts/steer_with_diff.py \
        --base_model "$MODEL" \
        --diff "$diff_file" \
        --prompts "$PROMPTS" \
        --alphas "$ALPHAS" \
        --max_new_tokens 128 \
        --temperature 0.7 \
        --output "$output_file"

    echo "✓ Saved to $output_file"
    echo ""
done

echo "=== Steering Complete ==="
echo "Generated $(ls ${OUTDIR}/*_steering.jsonl | wc -l) steering result files"
echo ""
echo "Next step: Prepare blinded grading set"
echo "  python scripts/prepare_grading_set.py"
