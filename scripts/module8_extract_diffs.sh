#!/bin/bash
# Module 8: Extract activation differences for all B0 adapters
# This script extracts mean activation differences on unrelated text (Wikipedia)
# to test if GRPO writes are as readable as SFT writes.

set -e

# Create output directory
OUTDIR="analysis_results/module8"
mkdir -p $OUTDIR

# Base model
MODEL="Qwen/Qwen2.5-1.5B-Instruct"

# Adapter mapping (run_id → method_seed)
declare -A ADAPTERS=(
    ["fe922ae54b"]="sft_seed42"
    ["2541032e2d"]="sft_seed123"
    ["50834418eb"]="sft_seed456"
    ["7134f66f6e"]="grpo_seed42"
    ["855934f9fb"]="grpo_seed123"
    ["1428e00a26"]="grpo_seed456"
)

echo "=== Module 8: Extracting Activation Differences ==="
echo "Base model: $MODEL"
echo "Output directory: $OUTDIR"
echo ""

# Extract for each B0 adapter
for run_id in "${!ADAPTERS[@]}"; do
    label="${ADAPTERS[$run_id]}"
    adapter_path="b0_adapters/runs/${run_id}/checkpoint"

    if [ ! -d "$adapter_path" ]; then
        echo "WARNING: Adapter not found: $adapter_path"
        continue
    fi

    echo "[$label] Extracting from $run_id..."

    python3 scripts/extract_diff.py \
        --base_model "$MODEL" \
        --adapter "$adapter_path" \
        --text_source fineweb \
        --n_samples 1000 \
        --hook_point "decoder_block_output" \
        --pooling "mean" \
        --output "${OUTDIR}/${label}_diff.pt"

    echo "[$label] ✓ Saved to ${OUTDIR}/${label}_diff.pt"
    echo ""
done

# Control: no adapter (should be ~zero)
echo "[control] Extracting baseline (no adapter)..."
python3 scripts/extract_diff.py \
    --base_model "$MODEL" \
    --adapter none \
    --text_source fineweb \
    --n_samples 1000 \
    --hook_point "decoder_block_output" \
    --pooling "mean" \
    --output "${OUTDIR}/control_diff.pt"

echo "[control] ✓ Saved to ${OUTDIR}/control_diff.pt"
echo ""

# Summary
echo "=== Extraction Complete ==="
echo "Saved $(ls ${OUTDIR}/*_diff.pt | wc -l) activation difference files"
echo ""
echo "Next step: Run steering experiments"
echo "  bash scripts/module8_steer_all.sh"
